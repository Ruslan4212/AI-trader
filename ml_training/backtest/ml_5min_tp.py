#!/usr/bin/env python3
"""
Intraday 5-minute take-profit test for the best ML crypto strategies.

Reuses the walk-forward predictions from ml_5min_shortonly.py and adds
intraday TP exits using 5-minute bars.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Imports from existing pipeline
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
import sys
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ml_5min_shortonly import (
    prepare_all_features,
    add_market_features,
    set_symbol_category,
    build_panel,
    run_walkforward,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

COMMISSION = 0.001
SLIPPAGE = 0.001

STRATEGIES = {
    "Regime L/S": {"type": "regime", "k": 3, "leverage": 1.71},
    "Short-only": {"type": "short", "k": 3, "leverage": 1.30},
}

TP_CONFIGS = [
    {"name": "none", "mode": "hold"},
    {"name": "2.0%", "mode": "tp", "tp": 0.020},
    {"name": "2.5%", "mode": "tp", "tp": 0.025},
    {"name": "3.0%", "mode": "tp", "tp": 0.030},
    {"name": "partial", "mode": "partial", "tp1": 0.020, "tp2": 0.025},
    {"name": "2.0%+trail", "mode": "trailing", "activation": 0.020, "atr_mult": 1.5},
    {"name": "2.5% shorts", "mode": "tp", "tp": 0.025, "shorts_only": True},
]


# ---------------------------------------------------------------------------
# Intraday 5m bars
# ---------------------------------------------------------------------------
def load_intraday_bars(pairs):
    """Return {(pair, date): (high_arr, low_arr)} for every calendar day."""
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


def get_day_bars(pair, trade_date, bars):
    """Fetch 5m high/low arrays for the given calendar trade day."""
    return bars.get((pair, trade_date.date()), (None, None))


# ---------------------------------------------------------------------------
# Trade-level exit logic
# ---------------------------------------------------------------------------
def _net(gross):
    return gross * (1 - COMMISSION) ** 2


def exit_long(day_open, day_close, high_5m, low_5m, cfg, atr=None):
    entry = day_open * (1 + SLIPPAGE)
    close_exit = day_close * (1 - SLIPPAGE)

    mode = cfg["mode"]
    if mode == "hold":
        gross = close_exit / entry - 1
        return _net(gross), False

    if mode == "tp":
        tp = cfg["tp"]
        tp_level = entry * (1 + tp)
        if high_5m is not None and np.any(high_5m >= tp_level):
            exit_price = tp_level * (1 - SLIPPAGE)
            gross = exit_price / entry - 1
            return _net(gross), True
        gross = close_exit / entry - 1
        return _net(gross), False

    if mode == "partial":
        tp1 = entry * (1 + cfg["tp1"])
        tp2 = entry * (1 + cfg["tp2"])
        hit1 = high_5m is not None and np.any(high_5m >= tp1)
        if not hit1:
            gross = close_exit / entry - 1
            return _net(gross), False
        exit1 = tp1 * (1 - SLIPPAGE)
        gross1 = exit1 / entry - 1
        hit2 = high_5m is not None and np.any(high_5m >= tp2)
        if hit2:
            exit2 = tp2 * (1 - SLIPPAGE)
            gross2 = exit2 / entry - 1
        else:
            gross2 = close_exit / entry - 1
        gross = 0.5 * gross1 + 0.5 * gross2
        return _net(gross), True

    if mode == "trailing":
        activation = entry * (1 + cfg["activation"])
        if high_5m is None or not np.any(high_5m >= activation):
            gross = close_exit / entry - 1
            return _net(gross), False
        if atr is None or np.isnan(atr):
            gross = close_exit / entry - 1
            return _net(gross), True
        peak = entry
        for h, l in zip(high_5m, low_5m):
            if h > peak:
                peak = h
            stop = peak - cfg["atr_mult"] * atr
            if l <= stop:
                exit_price = stop * (1 - SLIPPAGE)
                gross = exit_price / entry - 1
                return _net(gross), True
        gross = close_exit / entry - 1
        return _net(gross), True

    raise ValueError(f"Unknown mode: {mode}")


def exit_short(day_open, day_close, high_5m, low_5m, cfg, atr=None):
    entry = day_open * (1 - SLIPPAGE)
    close_exit = day_close * (1 + SLIPPAGE)

    mode = cfg["mode"]
    if mode == "hold":
        gross = 1 - close_exit / entry
        return _net(gross), False

    if mode == "tp":
        tp = cfg["tp"]
        tp_level = entry * (1 - tp)
        if low_5m is not None and np.any(low_5m <= tp_level):
            exit_price = tp_level * (1 + SLIPPAGE)
            gross = 1 - exit_price / entry
            return _net(gross), True
        gross = 1 - close_exit / entry
        return _net(gross), False

    if mode == "partial":
        tp1 = entry * (1 - cfg["tp1"])
        tp2 = entry * (1 - cfg["tp2"])
        hit1 = low_5m is not None and np.any(low_5m <= tp1)
        if not hit1:
            gross = 1 - close_exit / entry
            return _net(gross), False
        exit1 = tp1 * (1 + SLIPPAGE)
        gross1 = 1 - exit1 / entry
        hit2 = low_5m is not None and np.any(low_5m <= tp2)
        if hit2:
            exit2 = tp2 * (1 + SLIPPAGE)
            gross2 = 1 - exit2 / entry
        else:
            gross2 = 1 - close_exit / entry
        gross = 0.5 * gross1 + 0.5 * gross2
        return _net(gross), True

    if mode == "trailing":
        activation = entry * (1 - cfg["activation"])
        if low_5m is None or not np.any(low_5m <= activation):
            gross = 1 - close_exit / entry
            return _net(gross), False
        if atr is None or np.isnan(atr):
            gross = 1 - close_exit / entry
            return _net(gross), True
        trough = entry
        for h, l in zip(high_5m, low_5m):
            if l < trough:
                trough = l
            stop = trough + cfg["atr_mult"] * atr
            if h >= stop:
                exit_price = stop * (1 + SLIPPAGE)
                gross = 1 - exit_price / entry
                return _net(gross), True
        gross = 1 - close_exit / entry
        return _net(gross), True

    raise ValueError(f"Unknown mode: {mode}")


def trade_pnl(direction, day_open, day_close, high_5m, low_5m, cfg, atr=None):
    if direction == 1:
        return exit_long(day_open, day_close, high_5m, low_5m, cfg, atr)
    return exit_short(day_open, day_close, high_5m, low_5m, cfg, atr)


# ---------------------------------------------------------------------------
# Strategy evaluators
# ---------------------------------------------------------------------------
def _empty_day(date, regime="transition"):
    return {
        "date": date,
        "return": 0.0,
        "trades": 0,
        "long_trades": 0,
        "short_trades": 0,
        "gross_pnl": 0.0,
        "regime": regime,
    }


def evaluate_regime(pred_df, bars, all_feats, k=3, leverage=1.0, cfg=None):
    cfg = cfg or {"mode": "hold"}
    daily_rows = []
    trade_rows = []

    for date, group in pred_df.groupby("date"):
        regime = group["regime"].iloc[0]
        trade_date = date + pd.Timedelta(days=1)

        longs = pd.DataFrame()
        shorts = pd.DataFrame()

        if regime == "bull":
            pos = group[group["pred_return"] > 0]
            if not pos.empty:
                longs = pos.nlargest(k, "pred_return")
        elif regime == "bear":
            neg = group[group["pred_return"] < 0]
            if not neg.empty:
                shorts = neg.nsmallest(k, "pred_return")
        else:
            pos = group[group["pred_return"] > 0]
            neg = group[group["pred_return"] < 0]
            if not pos.empty:
                longs = pos.nlargest(k, "pred_return")
            if not neg.empty:
                shorts = neg.nsmallest(k, "pred_return")

        if longs.empty and shorts.empty:
            daily_rows.append(_empty_day(date, regime))
            continue

        day_ret = 0.0
        n_long = len(longs)
        n_short = len(shorts)

        for _, row in longs.iterrows():
            weight = leverage / n_long if regime != "transition" else 0.5 * leverage / n_long
            atr = _get_atr(all_feats, row["pair"], date)
            high_5m, low_5m = get_day_bars(row["pair"], trade_date, bars)
            cfg_use = cfg
            if cfg.get("shorts_only"):
                cfg_use = {"mode": "hold"}
            net, hit = trade_pnl(1, row["next_open"], row["next_close"], high_5m, low_5m, cfg_use, atr)
            contrib = weight * net
            day_ret += contrib
            trade_rows.append({
                "date": date,
                "pair": row["pair"],
                "direction": 1,
                "pred_return": row["pred_return"],
                "pnl": contrib,
                "net_ret": net,
                "hit_tp": hit,
            })

        for _, row in shorts.iterrows():
            weight = leverage / n_short if regime != "transition" else 0.5 * leverage / n_short
            atr = _get_atr(all_feats, row["pair"], date)
            high_5m, low_5m = get_day_bars(row["pair"], trade_date, bars)
            net, hit = trade_pnl(-1, row["next_open"], row["next_close"], high_5m, low_5m, cfg, atr)
            contrib = weight * net
            day_ret += contrib
            trade_rows.append({
                "date": date,
                "pair": row["pair"],
                "direction": -1,
                "pred_return": row["pred_return"],
                "pnl": contrib,
                "net_ret": net,
                "hit_tp": hit,
            })

        daily_rows.append({
            "date": date,
            "return": day_ret,
            "trades": n_long + n_short,
            "long_trades": n_long,
            "short_trades": n_short,
            "gross_pnl": day_ret,
            "regime": regime,
        })

    return _build_result(daily_rows, trade_rows)


def evaluate_short_only(pred_df, bars, all_feats, k=3, leverage=1.0, cfg=None):
    cfg = cfg or {"mode": "hold"}
    daily_rows = []
    trade_rows = []

    for date, group in pred_df.groupby("date"):
        regime = group["regime"].iloc[0]
        trade_date = date + pd.Timedelta(days=1)
        candidates = group[group["pred_return"] < 0]
        if candidates.empty:
            daily_rows.append(_empty_day(date, regime))
            continue

        selected = candidates.nsmallest(k, "pred_return")
        n = len(selected)
        day_ret = 0.0

        for _, row in selected.iterrows():
            weight = leverage / n
            atr = _get_atr(all_feats, row["pair"], date)
            high_5m, low_5m = get_day_bars(row["pair"], trade_date, bars)
            net, hit = trade_pnl(-1, row["next_open"], row["next_close"], high_5m, low_5m, cfg, atr)
            contrib = weight * net
            day_ret += contrib
            trade_rows.append({
                "date": date,
                "pair": row["pair"],
                "direction": -1,
                "pred_return": row["pred_return"],
                "pnl": contrib,
                "net_ret": net,
                "hit_tp": hit,
            })

        daily_rows.append({
            "date": date,
            "return": day_ret,
            "trades": n,
            "long_trades": 0,
            "short_trades": n,
            "gross_pnl": day_ret,
            "regime": regime,
        })

    return _build_result(daily_rows, trade_rows)


def _get_atr(all_feats, pair, signal_date):
    df = all_feats.get(pair)
    if df is None:
        return None
    if "atr_14" not in df.columns:
        return None
    try:
        val = df.loc[df.index == signal_date, "atr_14"]
        if not val.empty:
            return float(val.iloc[0])
    except Exception:
        pass
    return None


def _build_result(daily_rows, trade_rows):
    daily = pd.DataFrame(daily_rows).set_index("date").sort_index()
    daily["cum_return"] = (1 + daily["return"]).cumprod()
    daily["peak"] = daily["cum_return"].cummax()
    daily["drawdown"] = (daily["cum_return"] - daily["peak"]) / daily["peak"]
    trades = pd.DataFrame(trade_rows)
    return {"daily": daily, "trades": trades}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(result):
    daily = result["daily"]
    trades = result.get("trades", pd.DataFrame())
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
        net_rets = trades["net_ret"]
        wins = net_rets[net_rets > 0]
        losses = net_rets[net_rets < 0]
        win_rate = 100.0 * len(wins) / len(trades) if len(trades) else 0.0
        profit_factor = (
            wins.sum() / abs(losses.sum())
            if not losses.empty and losses.sum() != 0 else np.inf
        )
        avg_win = wins.mean() * 100 if not wins.empty else 0.0
        avg_loss = losses.mean() * 100 if not losses.empty else 0.0
        hit_tp_pct = 100.0 * trades["hit_tp"].sum() / len(trades) if len(trades) else 0.0
    else:
        win_rate = 0.0
        profit_factor = np.inf
        avg_win = 0.0
        avg_loss = 0.0
        hit_tp_pct = 0.0

    max_dd = 100.0 * daily["drawdown"].min()
    sharpe = (
        monthly.mean() / monthly.std() * np.sqrt(12)
        if monthly.std() > 0 and not np.isnan(monthly.std()) else 0.0
    )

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
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "hit_tp_pct": hit_tp_pct,
        "monthly": monthly,
    }


def print_result(strategy, tp_name, leverage, result):
    m = compute_metrics(result)
    if not m:
        print(f"\n{strategy} | TP={tp_name}: NO TRADES")
        return

    print(f"\n{'='*70}")
    print(f"Strategy: {strategy} | TP: {tp_name} | Leverage: {leverage:.2f}x")
    print(f"{'='*70}")
    print(f"Total return 2026:        {m['total_return_pct']:+.2f}%")
    print(f"Average monthly return:   {m['avg_monthly_return_pct']:+.2f}%/mo")
    print(f"Trades/day:               {m['trades_per_day']:.2f}")
    print(f"Win rate:                 {m['win_rate_pct']:.1f}%")
    print(f"Profit factor:            {m['profit_factor']:.2f}")
    print(f"Max drawdown:             {m['max_drawdown_pct']:.2f}%")
    print(f"Sharpe ratio (monthly):   {m['sharpe_monthly']:.2f}")
    print(f"Average winning trade:    {m['avg_win_pct']:+.2f}%")
    print(f"Average losing trade:     {m['avg_loss_pct']:+.2f}%")
    print(f"% of trades hit TP:       {m['hit_tp_pct']:.1f}%")
    print(f"Long trades / Short trades: {m['long_trades']} / {m['short_trades']}")

    print("\nMonthly breakdown:")
    for date, ret in m["monthly"].items():
        print(f"  {date.strftime('%Y-%m')}: {ret*100:8.2f}%")


def print_summary_table(rows):
    print(f"\n{'='*100}")
    print("SUMMARY TABLE")
    print(f"{'='*100}")
    header = f"{'Strategy':<16} {'TP':<12} {'Lev':>5} {'Ret%':>8} {'Mo%':>7} {'Trades/D':>9} {'WR%':>7} {'PF':>6} {'MaxDD':>8} {'HitTP%':>8}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['strategy']:<16} {r['tp']:<12} {r['lev']:>5.2f} "
            f"{r['ret']:>+8.2f} {r['mo']:>+7.2f} {r['trades_day']:>9.2f} "
            f"{r['wr']:>7.1f} {r['pf']:>6.2f} {r['maxdd']:>8.2f} {r['hittp']:>8.1f}"
        )
    print(f"{'='*100}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("ML 5-minute intraday TP test")
    print("=" * 70)

    print("\nBuilding features...")
    all_feats = prepare_all_features()
    all_feats = add_market_features(all_feats, btc_col="btcusdt")
    all_feats = set_symbol_category(all_feats)
    pairs = sorted(all_feats.keys())
    print(f"Total pairs: {len(pairs)}")

    print("\nAssembling modelling panel...")
    panel = build_panel(all_feats)
    print(f"Panel shape: {panel.shape}")

    print("\nRunning daily-retrained walk-forward predictions...")
    pred_df, imp_series = run_walkforward(panel)
    print(f"Generated predictions for {pred_df['date'].nunique()} days / {len(pred_df)} pair-days")

    print("\nLoading intraday 5m bars...")
    bars = load_intraday_bars(pairs)
    print(f"Loaded {len(bars)} pair-day bar sets")

    summary_rows = []

    for strat_name, strat in STRATEGIES.items():
        leverage = strat["leverage"]
        print(f"\n{'#'*70}")
        print(f"# Testing strategy: {strat_name} (leverage {leverage:.2f}x)")
        print(f"{'#'*70}")

        for tp_cfg in TP_CONFIGS:
            if strat["type"] == "regime":
                result = evaluate_regime(
                    pred_df, bars, all_feats,
                    k=strat["k"], leverage=leverage, cfg=tp_cfg
                )
            else:
                result = evaluate_short_only(
                    pred_df, bars, all_feats,
                    k=strat["k"], leverage=leverage, cfg=tp_cfg
                )

            print_result(strat_name, tp_cfg["name"], leverage, result)
            m = compute_metrics(result)
            if m:
                summary_rows.append({
                    "strategy": strat_name,
                    "tp": tp_cfg["name"],
                    "lev": leverage,
                    "ret": m["total_return_pct"],
                    "mo": m["avg_monthly_return_pct"],
                    "trades_day": m["trades_per_day"],
                    "wr": m["win_rate_pct"],
                    "pf": m["profit_factor"],
                    "maxdd": m["max_drawdown_pct"],
                    "hittp": m["hit_tp_pct"],
                })

    print_summary_table(summary_rows)

    if imp_series is not None:
        print(f"\n{'='*70}")
        print("Average feature importances (top 20)")
        print(f"{'='*70}")
        total = imp_series.sum()
        imp_norm = imp_series / total if total > 0 else imp_series
        for feat, val in imp_norm.head(20).items():
            print(f"  {feat:35s} {val*100:6.2f}%")


if __name__ == "__main__":
    main()
