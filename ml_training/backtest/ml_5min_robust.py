#!/usr/bin/env python3
"""
Robust Regime L/S strategy backtest.

Tests a set of regime-aware filters on top of the Regime L/S + 3% TP
strategy, aiming to improve performance in choppy/transition markets
(2024-2025) while keeping the strong bull/bear years (2023, 2026).
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ml_5min_shortonly import (
    prepare_all_features,
    add_market_features,
    set_symbol_category,
    build_panel,
    run_walkforward,
    COMMISSION,
    SLIPPAGE,
)

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

OVERALL_START = "2023-09-10"
OVERALL_END = "2026-06-14"

PERIODS = [
    ("2023-09-10", "2023-12-31"),
    ("2024-01-01", "2024-12-31"),
    ("2025-01-01", "2025-12-31"),
    ("2026-01-01", "2026-06-14"),
]

LEVERAGES = [1.0, 1.36, 1.71]

# ---------------------------------------------------------------------------
# Intraday 5m bars for take-profit exits
# ---------------------------------------------------------------------------
def load_intraday_bars(pairs):
    bars = {}
    for pair in pairs:
        path = DATA_DIR / f"{pair.lower()}_5m.csv"
        df = pd.read_csv(path, parse_dates=["time"])
        df.columns = [c.lower() for c in df.columns]
        df = df.sort_values("time").reset_index(drop=True)
        df["date"] = df["time"].dt.date
        for date, sub in df.groupby("date"):
            if not sub.empty:
                bars[(pair, date)] = (sub["high"].values, sub["low"].values)
    return bars


# ---------------------------------------------------------------------------
# Trade execution with optional intraday take-profit
# ---------------------------------------------------------------------------
def exit_trade(direction, day_open, day_close, high_5m, low_5m, tp_pct):
    if direction == 1:
        entry = day_open * (1 + SLIPPAGE)
        close_exit = day_close * (1 - SLIPPAGE)
        if tp_pct is not None and high_5m is not None:
            tp_level = entry * (1 + tp_pct)
            if np.any(high_5m >= tp_level):
                exit_price = tp_level * (1 - SLIPPAGE)
                gross = exit_price / entry - 1
                return gross * (1 - COMMISSION) ** 2
        gross = close_exit / entry - 1
    else:
        entry = day_open * (1 - SLIPPAGE)
        close_exit = day_close * (1 + SLIPPAGE)
        if tp_pct is not None and low_5m is not None:
            tp_level = entry * (1 - tp_pct)
            if np.any(low_5m <= tp_level):
                exit_price = tp_level * (1 + SLIPPAGE)
                gross = 1 - exit_price / entry
                return gross * (1 - COMMISSION) ** 2
        gross = 1 - close_exit / entry
    return gross * (1 - COMMISSION) ** 2


# ---------------------------------------------------------------------------
# Strategy evaluator
# ---------------------------------------------------------------------------
def _empty_day(exec_date, regime):
    return {
        "date": exec_date,
        "return": 0.0,
        "trades": 0,
        "long_trades": 0,
        "short_trades": 0,
        "regime": regime,
        "gross_pnl": 0.0,
    }


def evaluate_strategy(pred_df, bars, k=3, leverage=1.0, tp_pct=0.03,
                      skip_transition=False, confidence_filter=False,
                      vol_filter=False, momentum_confirm=False):
    pred_df = pred_df.sort_values("date").copy()
    daily_rows = []
    trade_rows = []

    for date, group in pred_df.groupby("date"):
        exec_date = date + pd.Timedelta(days=1)
        regime = group["regime"].iloc[0]

        if skip_transition and regime == "transition":
            daily_rows.append(_empty_day(exec_date, regime))
            continue

        if vol_filter and not group["vol_ok"].iloc[0]:
            daily_rows.append(_empty_day(exec_date, regime))
            continue

        # Regime L/S base: bull = long only, bear = short only, transition = both.
        allow_long = regime in ("bull", "transition")
        allow_short = regime in ("bear", "transition")

        # Confidence gate: keep predictions whose magnitude is in the top 30%
        # of historical predictions up to the previous day.
        conf_thr = group["conf_threshold"].iloc[0] if confidence_filter else 0.0

        longs = pd.DataFrame()
        shorts = pd.DataFrame()
        if allow_long:
            longs = group[(group["pred_return"] > 0) & (group["abs_pred"] >= conf_thr)]
            if not longs.empty:
                longs = longs.nlargest(k, "pred_return")
        if allow_short:
            shorts = group[(group["pred_return"] < 0) & (group["abs_pred"] >= conf_thr)]
            if not shorts.empty:
                shorts = shorts.nsmallest(k, "pred_return")

        # Momentum confirmation using BTC 5-day return at the signal date.
        if momentum_confirm:
            btc_ret5 = group["btc_ret5"].iloc[0]
            if pd.isna(btc_ret5) or btc_ret5 <= 0:
                longs = pd.DataFrame()
            if pd.isna(btc_ret5) or btc_ret5 >= 0:
                shorts = pd.DataFrame()

        n_long = len(longs)
        n_short = len(shorts)
        if n_long == 0 and n_short == 0:
            daily_rows.append(_empty_day(exec_date, regime))
            continue

        # Capital allocation. In transition, split 50/50 per side (matching the
        # original Regime L/S evaluator). In bull/bear, allocate full leverage
        # to the single allowed side.
        if regime == "transition" and not skip_transition:
            long_weight_total = 0.5 * leverage if allow_long else 0.0
            short_weight_total = 0.5 * leverage if allow_short else 0.0
        else:
            long_weight_total = leverage if n_long > 0 else 0.0
            short_weight_total = leverage if n_short > 0 else 0.0

        # Resolve take-profit percentage.
        if isinstance(tp_pct, dict):
            tpp = tp_pct.get(regime, 0.03)
        else:
            tpp = tp_pct

        day_ret = 0.0
        for _, row in longs.iterrows():
            high_5m, low_5m = bars.get((row["pair"], exec_date.date()), (None, None))
            net = exit_trade(1, row["next_open"], row["next_close"],
                             high_5m, low_5m, tpp)
            weight = long_weight_total / n_long
            contrib = weight * net
            day_ret += contrib
            trade_rows.append({
                "date": exec_date,
                "pair": row["pair"],
                "direction": 1,
                "pred_return": row["pred_return"],
                "pnl": contrib,
                "net_ret": net,
            })

        for _, row in shorts.iterrows():
            high_5m, low_5m = bars.get((row["pair"], exec_date.date()), (None, None))
            net = exit_trade(-1, row["next_open"], row["next_close"],
                             high_5m, low_5m, tpp)
            weight = short_weight_total / n_short
            contrib = weight * net
            day_ret += contrib
            trade_rows.append({
                "date": exec_date,
                "pair": row["pair"],
                "direction": -1,
                "pred_return": row["pred_return"],
                "pnl": contrib,
                "net_ret": net,
            })

        daily_rows.append({
            "date": exec_date,
            "return": day_ret,
            "trades": n_long + n_short,
            "long_trades": n_long,
            "short_trades": n_short,
            "regime": regime,
            "gross_pnl": day_ret,
        })

    daily = pd.DataFrame(daily_rows).set_index("date").sort_index()
    # Normalise to one row per calendar execution day.
    all_exec_dates = pd.date_range(
        pred_df["date"].min() + pd.Timedelta(days=1),
        pred_df["date"].max() + pd.Timedelta(days=1),
        freq="D",
    )
    daily = daily.reindex(all_exec_dates, fill_value=0.0)
    daily["cum_return"] = (1 + daily["return"]).cumprod()
    daily["peak"] = daily["cum_return"].cummax()
    daily["drawdown"] = (daily["cum_return"] - daily["peak"]) / daily["peak"]

    trades = pd.DataFrame(trade_rows)
    return {"daily": daily, "trades": trades}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(result, leverage=1.0):
    daily = result["daily"].copy()
    trades = result.get("trades", pd.DataFrame())

    daily["return"] = daily["return"] * leverage
    daily["gross_pnl"] = daily["gross_pnl"] * leverage
    daily["cum_return"] = (1 + daily["return"]).cumprod()
    daily["peak"] = daily["cum_return"].cummax()
    daily["drawdown"] = (daily["cum_return"] - daily["peak"]) / daily["peak"]

    if daily.empty:
        return {}

    total_return = daily["cum_return"].iloc[-1] - 1.0
    monthly = daily["return"].resample("ME").apply(lambda x: (1 + x).prod() - 1)
    avg_monthly = monthly.mean()

    n_days = len(daily)
    total_trades = int(daily["trades"].sum())
    trades_per_day = total_trades / n_days if n_days else 0.0

    long_total = int(daily["long_trades"].sum())
    short_total = int(daily["short_trades"].sum())

    if not trades.empty:
        pnls = trades["pnl"] * leverage
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]
        win_rate = 100.0 * len(wins) / len(pnls) if len(pnls) else 0.0
        profit_factor = (
            wins.sum() / abs(losses.sum())
            if not losses.empty and losses.sum() != 0 else np.inf
        )
    else:
        win_rate = 0.0
        profit_factor = np.inf

    max_dd = 100.0 * daily["drawdown"].min()
    sharpe = (
        monthly.mean() / monthly.std() * np.sqrt(12)
        if monthly.std() > 0 and not np.isnan(monthly.std()) else 0.0
    )

    # Calmar ratio (annualised return / max drawdown).
    n_days = len(daily)
    ann_factor = 252.0 / n_days if n_days else 1.0
    ann_ret = (1 + total_return) ** ann_factor - 1.0
    abs_dd = abs(max_dd / 100.0)
    calmar = ann_ret / abs_dd if abs_dd > 1e-12 else 0.0

    return {
        "total_return_pct": total_return * 100,
        "avg_monthly_return_pct": avg_monthly * 100,
        "trades_per_day": trades_per_day,
        "long_trades": long_total,
        "short_trades": short_total,
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown_pct": max_dd,
        "sharpe_monthly": sharpe,
        "calmar": calmar,
    }


# ---------------------------------------------------------------------------
# Helpers for BTC filters and confidence threshold
# ---------------------------------------------------------------------------
def add_btc_and_confidence_info(pred_df, all_feats):
    pred_df = pred_df.copy()
    pred_df["abs_pred"] = pred_df["pred_return"].abs()

    # Confidence threshold: 70th percentile of historical abs predictions.
    sorted_dates = sorted(pred_df["date"].unique())
    thresholds = {}
    past_abs = []
    for d in sorted_dates:
        if len(past_abs) >= 30:
            thresholds[d] = np.percentile(past_abs, 70)
        else:
            thresholds[d] = 0.0
        past_abs.extend(pred_df.loc[pred_df["date"] == d, "abs_pred"].tolist())
    pred_df["conf_threshold"] = pred_df["date"].map(thresholds)

    # BTC 20d volatility vs 50d median, and BTC 5d return.
    btc = all_feats["btcusdt"]
    btc_close = btc["close"]
    log_ret = np.log(btc_close / btc_close.shift(1))
    vol20 = log_ret.rolling(window=20, min_periods=20).std()
    vol20_median50 = vol20.rolling(window=50, min_periods=50).median()
    btc_ret5 = btc_close.pct_change(5)

    vol_ok = (vol20 > vol20_median50).reindex(pred_df["date"]).fillna(False)
    pred_df["vol_ok"] = vol_ok.values
    pred_df["btc_ret5"] = btc_ret5.reindex(pred_df["date"]).values

    pred_df["trade_date"] = pred_df["date"] + pd.Timedelta(days=1)
    return pred_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 80)
    print("Robust Regime L/S strategy – multi-year, multi-leverage backtest")
    print("=" * 80)

    print("\nBuilding features...")
    all_feats = prepare_all_features()
    all_feats = add_market_features(all_feats, btc_col="btcusdt")
    all_feats = set_symbol_category(all_feats)
    pairs = sorted(all_feats.keys())
    print(f"Total pairs: {len(pairs)}")

    print("\nAssembling modelling panel...")
    panel = build_panel(all_feats)
    print(f"Panel shape: {panel.shape}")

    print(f"\nRunning walk-forward predictions ({OVERALL_START} to {OVERALL_END})...")
    pred_df, imp_series = run_walkforward(panel, start_date=OVERALL_START, end_date=OVERALL_END)
    print(f"Generated predictions for {pred_df['date'].nunique()} days / {len(pred_df)} pair-days")

    print("\nLoading intraday 5m bars...")
    bars = load_intraday_bars(pairs)
    print(f"Loaded {len(bars)} pair-day bar sets")

    pred_df = add_btc_and_confidence_info(pred_df, all_feats)

    strategy_configs = [
        {
            "name": "Regime TP",
            "k": 3,
            "tp_pct": {"bull": 0.05, "bear": 0.03, "transition": 0.02},
            "skip_transition": False,
            "confidence_filter": False,
            "vol_filter": False,
            "momentum_confirm": False,
        },
        {
            "name": "Skip Transition",
            "k": 3,
            "tp_pct": 0.03,
            "skip_transition": True,
            "confidence_filter": False,
            "vol_filter": False,
            "momentum_confirm": False,
        },
        {
            "name": "Confidence Filter",
            "k": 3,
            "tp_pct": 0.03,
            "skip_transition": False,
            "confidence_filter": True,
            "vol_filter": False,
            "momentum_confirm": False,
        },
        {
            "name": "Vol Filter",
            "k": 3,
            "tp_pct": 0.03,
            "skip_transition": False,
            "confidence_filter": False,
            "vol_filter": True,
            "momentum_confirm": False,
        },
        {
            "name": "Combined",
            "k": 2,
            "tp_pct": {"bull": 0.05, "bear": 0.03, "transition": 0.02},
            "skip_transition": True,
            "confidence_filter": False,
            "vol_filter": False,
            "momentum_confirm": False,
        },
        {
            "name": "Momentum Confirm",
            "k": 3,
            "tp_pct": 0.03,
            "skip_transition": False,
            "confidence_filter": False,
            "vol_filter": False,
            "momentum_confirm": True,
        },
    ]

    summary_rows = []
    aggregated = {}  # (strategy, leverage) -> list of per-period metric dicts

    for start, end in PERIODS:
        period_label = f"{start} to {end}"
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        pred_period = pred_df[
            (pred_df["trade_date"] >= start_ts) & (pred_df["trade_date"] <= end_ts)
        ].copy()

        if pred_period.empty:
            print(f"\nNo predictions for period {period_label}, skipping.")
            continue

        print(f"\n{'#'*80}")
        print(f"# Period: {period_label} ({len(pred_period)} pair-days)")
        print(f"{'#'*80}")

        for cfg in strategy_configs:
            # Evaluate once at 1x leverage; metrics for higher leverages scale linearly.
            result = evaluate_strategy(
                pred_period,
                bars,
                k=cfg["k"],
                leverage=1.0,
                tp_pct=cfg["tp_pct"],
                skip_transition=cfg["skip_transition"],
                confidence_filter=cfg["confidence_filter"],
                vol_filter=cfg["vol_filter"],
                momentum_confirm=cfg["momentum_confirm"],
            )

            for lev in LEVERAGES:
                m = compute_metrics(result, leverage=lev)
                if not m:
                    continue

                row = {
                    "strategy": cfg["name"],
                    "period": period_label,
                    "lev": lev,
                    "ret": m["total_return_pct"],
                    "mo": m["avg_monthly_return_pct"],
                    "maxdd": m["max_drawdown_pct"],
                    "trades_day": m["trades_per_day"],
                    "long": m["long_trades"],
                    "short": m["short_trades"],
                    "wr": m["win_rate_pct"],
                    "pf": m["profit_factor"],
                    "sharpe": m["sharpe_monthly"],
                    "calmar": m["calmar"],
                }
                summary_rows.append(row)

                key = (cfg["name"], lev)
                aggregated.setdefault(key, []).append({
                    "ret": m["total_return_pct"],
                    "calmar": m["calmar"],
                    "period": period_label,
                })

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------
    print("\n" + "=" * 120)
    print("SUMMARY TABLE")
    print("=" * 120)
    header = (
        f"{'Strategy':<18} {'Period':<24} {'Lev':>5} {'Ret%':>8} {'Mo%':>7} "
        f"{'MaxDD':>8} {'Trades/D':>9} {'Long/Short':>12} {'WR%':>7} {'PF':>7} {'Sharpe':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        pf_str = f"{r['pf']:.2f}" if np.isfinite(r["pf"]) else "inf"
        print(
            f"{r['strategy']:<18} {r['period']:<24} {r['lev']:>5.2f} "
            f"{r['ret']:>+8.2f} {r['mo']:>+7.2f} {r['maxdd']:>8.2f} "
            f"{r['trades_day']:>9.2f} {r['long']}/{r['short']:<10} "
            f"{r['wr']:>7.1f} {pf_str:>7} {r['sharpe']:>7.2f}"
        )
    print("=" * 120)

    # -----------------------------------------------------------------------
    # Best overall (highest average return across years)
    # -----------------------------------------------------------------------
    best_overall = None
    best_avg_ret = -np.inf
    for key, per_period in aggregated.items():
        avg_ret = np.mean([p["ret"] for p in per_period])
        if avg_ret > best_avg_ret:
            best_avg_ret = avg_ret
            best_overall = (key, per_period)

    # -----------------------------------------------------------------------
    # Best risk-adjusted (highest average Calmar across years)
    # -----------------------------------------------------------------------
    best_risk = None
    best_avg_calmar = -np.inf
    for key, per_period in aggregated.items():
        avg_calmar = np.mean([p["calmar"] for p in per_period])
        if avg_calmar > best_avg_calmar:
            best_avg_calmar = avg_calmar
            best_risk = (key, per_period)

    print("\n" + "=" * 80)
    print("1. BEST OVERALL STRATEGY (highest average return across all years)")
    print("=" * 80)
    name, lev = best_overall[0]
    print(f"Strategy: {name} | Leverage: {lev:.2f}x | Avg return: {best_avg_ret:+.2f}%")
    for p in best_overall[1]:
        print(f"  {p['period']}: Ret={p['ret']:+.2f}%  Calmar={p['calmar']:.2f}")

    print("\n" + "=" * 80)
    print("2. BEST RISK-ADJUSTED STRATEGY (highest average Calmar across years)")
    print("=" * 80)
    name, lev = best_risk[0]
    print(f"Strategy: {name} | Leverage: {lev:.2f}x | Avg Calmar: {best_avg_calmar:.2f}")
    for p in best_risk[1]:
        print(f"  {p['period']}: Ret={p['ret']:+.2f}%  Calmar={p['calmar']:.2f}")

    # -----------------------------------------------------------------------
    # Recommended config for live trading
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("3. RECOMMENDED CONFIG FOR LIVE TRADING")
    print("=" * 80)
    # Prefer the best risk-adjusted config, but require a positive average return.
    rec_key, rec_periods = best_risk
    rec_name, rec_lev = rec_key
    rec_avg_ret = np.mean([p["ret"] for p in rec_periods])
    if rec_avg_ret <= 0 and best_overall:
        rec_key, rec_periods = best_overall
        rec_name, rec_lev = rec_key
        rec_avg_ret = np.mean([p["ret"] for p in rec_periods])

    print(f"Recommended strategy : {rec_name}")
    print(f"Recommended leverage : {rec_lev:.2f}x")
    print(f"Average return       : {rec_avg_ret:+.2f}% per period")
    print(f"Average Calmar       : {np.mean([p['calmar'] for p in rec_periods]):.2f}")
    print("Rationale: selected for the highest average Calmar ratio while keeping a positive "
          "average return; this balances profit and drawdown risk across bull, bear and "
          "choppy/transition years.")

    if imp_series is not None:
        print("\n" + "=" * 80)
        print("Average feature importances (top 20)")
        print("=" * 80)
        total = imp_series.sum()
        imp_norm = imp_series / total if total > 0 else imp_series
        for feat, val in imp_norm.head(20).items():
            print(f"  {feat:35s} {val*100:6.2f}%")


if __name__ == "__main__":
    main()
