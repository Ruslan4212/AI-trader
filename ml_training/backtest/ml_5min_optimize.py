#!/usr/bin/env python3
"""
Final optimization script for ML short-only and regime-filtered strategies.

Goal: find the configuration that achieves +10%/month with the lowest possible
max drawdown, using the ML short-only and regime-filtered strategies that
worked in 2026.

Strategies evaluated:
  1. Short-only bottom-3 with leverage sweep
  2. Regime-filtered top-3/bottom-3 with leverage sweep
  3. Volatility-targeted position sizing for short-only bottom-3
  4. Kelly-style position sizing for short-only bottom-3

Output includes a summary table, detailed breakdowns for configs that hit the
+10%/month goal, Calmar ratio analysis, and recommended leverage for exactly
+10%/month.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

warnings = __import__("warnings")
warnings.filterwarnings("ignore")

# Ensure we can import helpers from the same backtest directory.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ml_5min_daily_v2 import (
    prepare_all_features,
    add_market_features,
    set_symbol_category,
    feature_columns,
    trade_return,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

COMMISSION = 0.001
SLIPPAGE = 0.001

START_DATE = "2026-01-01"
END_DATE = "2026-12-31"
LOOKBACK_DAYS = 252
MIN_TRAIN_SAMPLES = 1000

TARGET_VOL = 0.02  # 2% daily volatility target for vol-targeted sizing
VOL_WINDOW = 20
MAX_LEV_PER_PAIR = 3.0

LGBM_PARAMS = {
    "objective": "regression",
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 5,
    "num_leaves": 32,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": 4,
    "reg_alpha": 0.3,
    "reg_lambda": 1.0,
    "verbose": -1,
}


def get_model():
    import lightgbm as lgb

    return lgb.LGBMRegressor(**LGBM_PARAMS)


# ---------------------------------------------------------------------------
# Build a panel DataFrame ready for walk-forward training
# ---------------------------------------------------------------------------
def build_panel(all_feats):
    """Turn per-pair feature frames into a single panel with targets and execution prices."""
    rows = []
    for pair, df in all_feats.items():
        f = df.copy()
        # Target: close-to-close return for the day after the signal day.
        f["target"] = f["close"].shift(-1) / f["close"] - 1.0
        # Execution prices for the day after the signal day (open-to-close).
        f["next_open"] = f["open"].shift(-1)
        f["next_close"] = f["close"].shift(-1)
        f["next_high"] = f["high"].shift(-1)
        f["next_low"] = f["low"].shift(-1)
        f["signal_close"] = f["close"]
        f["pair"] = pair
        rows.append(f)

    panel = pd.concat(rows)
    panel = panel.dropna(
        subset=["target", "next_open", "next_close", "next_high", "next_low"]
    )
    return panel.sort_index()


# ---------------------------------------------------------------------------
# Walk-forward backtest: one model per trading day
# ---------------------------------------------------------------------------
def run_walkforward(panel, start_date=START_DATE, end_date=END_DATE):
    cols = feature_columns(panel)
    numeric_cols = [c for c in cols if c != "symbol"]

    all_dates = sorted(panel.index.unique())
    start_ts = pd.Timestamp(start_date)
    last_available = all_dates[-1]
    effective_start = max(start_ts, all_dates[0] + pd.Timedelta(days=LOOKBACK_DAYS))
    effective_end = min(pd.Timestamp(end_date), last_available - pd.Timedelta(days=1))

    signal_dates = [d for d in all_dates if effective_start <= d <= effective_end]
    print(f"Running walk-forward from {signal_dates[0].date()} to {signal_dates[-1].date()} "
          f"({len(signal_dates)} trading days)")

    predictions = []
    feature_importance = None
    model_uses = 0

    lgbm_available = True
    try:
        import lightgbm as lgb  # noqa: F401
    except Exception:
        lgbm_available = False
        print("WARNING: LightGBM not available, using fallback model.")

    for i, signal_date in enumerate(signal_dates):
        train_end = signal_date - pd.Timedelta(days=1)
        train_start = signal_date - pd.Timedelta(days=LOOKBACK_DAYS)

        train = panel.loc[
            (panel.index >= train_start) & (panel.index <= train_end)
        ].dropna(subset=cols + ["target"])

        if len(train) < MIN_TRAIN_SAMPLES:
            continue

        X_train = train[cols].copy()
        X_train[numeric_cols] = X_train[numeric_cols].fillna(0)
        y_train = train["target"].astype(float).values

        if np.std(y_train) < 1e-12:
            continue

        if i == 0 or (i + 1) % 30 == 0:
            print(f"  [{i+1}/{len(signal_dates)}] Training for {signal_date.date()} "
                  f"on {len(train):,} samples...")

        model = get_model()
        fit_kwargs = {}
        if "symbol" in X_train.columns and lgbm_available:
            fit_kwargs["categorical_feature"] = ["symbol"]
        elif "symbol" in X_train.columns:
            X_train["symbol"] = X_train["symbol"].cat.codes

        model.fit(X_train, y_train, **fit_kwargs)

        try:
            imp = model.feature_importances_
            if feature_importance is None:
                feature_importance = np.zeros(len(cols))
            feature_importance += imp
            model_uses += 1
        except Exception:
            pass

        predict_today = panel.loc[panel.index == signal_date].dropna(
            subset=cols + ["next_open", "next_close"]
        )
        if predict_today.empty:
            continue

        X_pred = predict_today[cols].copy()
        X_pred[numeric_cols] = X_pred[numeric_cols].fillna(0)
        if not lgbm_available and "symbol" in X_pred.columns:
            X_pred["symbol"] = X_pred["symbol"].cat.codes

        pred_returns = model.predict(X_pred)

        for idx, (_, row) in enumerate(predict_today.iterrows()):
            predictions.append({
                "date": signal_date,
                "pair": row["pair"],
                "pred_return": pred_returns[idx],
                "next_open": row["next_open"],
                "next_close": row["next_close"],
                "next_high": row["next_high"],
                "next_low": row["next_low"],
                "regime": row.get("regime", "transition"),
            })

    pred_df = pd.DataFrame(predictions)
    if not pred_df.empty:
        pred_df = pred_df.sort_values(["date", "pair"]).reset_index(drop=True)

    if feature_importance is not None and model_uses > 0:
        feature_importance = feature_importance / model_uses
        imp_series = pd.Series(feature_importance, index=cols).sort_values(ascending=False)
    else:
        imp_series = None

    return pred_df, imp_series


# ---------------------------------------------------------------------------
# Per-pair volatility lookup (shared by vol-targeted and Kelly sizing)
# ---------------------------------------------------------------------------
def compute_pair_vols(all_feats, window=VOL_WINDOW):
    """Compute rolling daily realized volatility for each pair."""
    pair_vols = {}
    for pair, df in all_feats.items():
        log_ret = np.log(df["close"] / df["close"].shift(1))
        vol = log_ret.rolling(window=window, min_periods=window).std()
        pair_vols[pair] = vol
    return pair_vols


def get_vol(pair_vols, pair, date):
    """Return the 20-day realized volatility for a pair as of `date`."""
    try:
        return pair_vols[pair].loc[date]
    except Exception:
        return np.nan


# ---------------------------------------------------------------------------
# Strategy evaluators
# ---------------------------------------------------------------------------
def _record_trade(records, date, pair, direction, pred, contrib):
    records.append({
        "date": date,
        "pair": pair,
        "direction": direction,
        "pred_return": pred,
        "pnl": contrib,
    })


def _empty_day(date):
    return {
        "date": date,
        "return": 0.0,
        "trades": 0,
        "long_trades": 0,
        "short_trades": 0,
        "regime": "transition",
    }


def _build_day(date, selected, day_ret, direction):
    n = len(selected)
    return {
        "date": date,
        "return": day_ret,
        "trades": n,
        "long_trades": n if direction == 1 else 0,
        "short_trades": n if direction == -1 else 0,
        "regime": selected["regime"].iloc[0] if not selected.empty else "transition",
    }


def _build_result(daily_rows, trade_rows):
    daily = pd.DataFrame(daily_rows).set_index("date").sort_index()
    daily["cum_return"] = (1.0 + daily["return"]).cumprod()
    daily["peak"] = daily["cum_return"].cummax()
    daily["drawdown"] = (daily["cum_return"] - daily["peak"]) / daily["peak"]
    trades = pd.DataFrame(trade_rows)
    return {"daily": daily, "trades": trades}


def evaluate_short_only(pred_df, pair_vols=None, k=3, leverage=1.0):
    """Short the bottom-K (most negative) predictions each day."""
    daily_results = []
    trades = []

    for date, group in pred_df.groupby("date"):
        candidates = group[group["pred_return"] < 0].copy()
        if candidates.empty:
            daily_results.append(_empty_day(date))
            continue

        selected = candidates.nsmallest(k, "pred_return").copy()
        selected["weight"] = leverage / len(selected)

        day_ret = 0.0
        for _, row in selected.iterrows():
            net = trade_return(
                -1, row["next_open"], row["next_close"],
                high=row["next_high"], low=row["next_low"],
                commission=COMMISSION, slippage=SLIPPAGE,
            )
            contrib = row["weight"] * net
            _record_trade(trades, date, row["pair"], -1, row["pred_return"], contrib)
            day_ret += contrib

        daily_results.append(_build_day(date, selected, day_ret, -1))

    return _build_result(daily_results, trades)


def evaluate_regime_filtered(pred_df, k=3, leverage=1.0):
    """Bull -> long top-K positives; bear -> short bottom-K negatives;
       transition -> both sides with half capital each."""
    daily_results = []
    trades = []

    for date, group in pred_df.groupby("date"):
        regime = group["regime"].iloc[0]
        longs = pd.DataFrame()
        shorts = pd.DataFrame()

        if regime == "bull":
            pos = group[group["pred_return"] > 0]
            if not pos.empty:
                longs = pos.nlargest(k, "pred_return").copy()
                longs["weight"] = leverage / len(longs)
        elif regime == "bear":
            neg = group[group["pred_return"] < 0]
            if not neg.empty:
                shorts = neg.nsmallest(k, "pred_return").copy()
                shorts["weight"] = leverage / len(shorts)
        else:  # transition
            pos = group[group["pred_return"] > 0]
            neg = group[group["pred_return"] < 0]
            if not pos.empty:
                longs = pos.nlargest(k, "pred_return").copy()
                longs["weight"] = leverage * 0.5 / len(longs)
            if not neg.empty:
                shorts = neg.nsmallest(k, "pred_return").copy()
                shorts["weight"] = leverage * 0.5 / len(shorts)

        day_ret = 0.0
        selected = []
        for _, row in longs.iterrows():
            net = trade_return(
                1, row["next_open"], row["next_close"],
                high=row["next_high"], low=row["next_low"],
                commission=COMMISSION, slippage=SLIPPAGE,
            )
            contrib = row["weight"] * net
            _record_trade(trades, date, row["pair"], 1, row["pred_return"], contrib)
            day_ret += contrib
            selected.append((row["pair"], "LONG"))

        for _, row in shorts.iterrows():
            net = trade_return(
                -1, row["next_open"], row["next_close"],
                high=row["next_high"], low=row["next_low"],
                commission=COMMISSION, slippage=SLIPPAGE,
            )
            contrib = row["weight"] * net
            _record_trade(trades, date, row["pair"], -1, row["pred_return"], contrib)
            day_ret += contrib
            selected.append((row["pair"], "SHORT"))

        n_trades = len(longs) + len(shorts)
        daily_results.append({
            "date": date,
            "return": day_ret,
            "trades": n_trades,
            "long_trades": len(longs),
            "short_trades": len(shorts),
            "regime": regime,
        })

    return _build_result(daily_results, trades)


def evaluate_vol_targeted(pred_df, pair_vols, k=3, target_vol=TARGET_VOL,
                          max_lev=MAX_LEV_PER_PAIR, portfolio_lev=1.0):
    """Short bottom-K with volatility-targeted position sizing."""
    daily_results = []
    trades = []

    for date, group in pred_df.groupby("date"):
        candidates = group[group["pred_return"] < 0].copy()
        if candidates.empty:
            daily_results.append(_empty_day(date))
            continue

        selected = candidates.nsmallest(k, "pred_return").copy()
        selected["vol_20d"] = selected["pair"].apply(lambda p: get_vol(pair_vols, p, date))

        # Drop pairs without a volatility estimate.
        selected = selected[selected["vol_20d"].notna() & (selected["vol_20d"] > 0)]
        if selected.empty:
            daily_results.append(_empty_day(date))
            continue

        # Raw position size = target vol / pair vol, capped at max_lev.
        selected["raw_weight"] = selected["vol_20d"].apply(
            lambda v: min(target_vol / v, max_lev)
        )

        raw_sum = selected["raw_weight"].sum()
        if raw_sum <= 0 or np.isnan(raw_sum):
            daily_results.append(_empty_day(date))
            continue

        selected["weight"] = selected["raw_weight"] / raw_sum * portfolio_lev

        day_ret = 0.0
        for _, row in selected.iterrows():
            net = trade_return(
                -1, row["next_open"], row["next_close"],
                high=row["next_high"], low=row["next_low"],
                commission=COMMISSION, slippage=SLIPPAGE,
            )
            contrib = row["weight"] * net
            _record_trade(trades, date, row["pair"], -1, row["pred_return"], contrib)
            day_ret += contrib

        daily_results.append(_build_day(date, selected, day_ret, -1))

    return _build_result(daily_results, trades)


def evaluate_kelly(pred_df, pair_vols, k=3, portfolio_lev=1.0):
    """Short bottom-K with Kelly-style sizing: |edge| / variance."""
    daily_results = []
    trades = []

    for date, group in pred_df.groupby("date"):
        candidates = group[group["pred_return"] < 0].copy()
        if candidates.empty:
            daily_results.append(_empty_day(date))
            continue

        selected = candidates.nsmallest(k, "pred_return").copy()
        selected["vol_20d"] = selected["pair"].apply(lambda p: get_vol(pair_vols, p, date))

        selected = selected[selected["vol_20d"].notna() & (selected["vol_20d"] > 0)]
        if selected.empty:
            daily_results.append(_empty_day(date))
            continue

        # For short-only the expected edge is -pred_return; variance proxy is vol^2.
        selected["variance"] = selected["vol_20d"] ** 2
        selected["raw_weight"] = -selected["pred_return"] / selected["variance"]
        selected["raw_weight"] = selected["raw_weight"].clip(lower=0)

        raw_sum = selected["raw_weight"].sum()
        if raw_sum <= 0 or np.isnan(raw_sum):
            daily_results.append(_empty_day(date))
            continue

        selected["weight"] = selected["raw_weight"] / raw_sum * portfolio_lev

        day_ret = 0.0
        for _, row in selected.iterrows():
            net = trade_return(
                -1, row["next_open"], row["next_close"],
                high=row["next_high"], low=row["next_low"],
                commission=COMMISSION, slippage=SLIPPAGE,
            )
            contrib = row["weight"] * net
            _record_trade(trades, date, row["pair"], -1, row["pred_return"], contrib)
            day_ret += contrib

        daily_results.append(_build_day(date, selected, day_ret, -1))

    return _build_result(daily_results, trades)


# ---------------------------------------------------------------------------
# Metrics and reporting
# ---------------------------------------------------------------------------
def compute_metrics(result):
    if result is None:
        return {}
    daily = result["daily"]
    trades = result.get("trades", pd.DataFrame())
    if daily.empty:
        return {}

    total_return = daily["cum_return"].iloc[-1] - 1.0
    monthly = daily["return"].resample("ME").apply(lambda x: (1 + x).prod() - 1)
    avg_monthly = monthly.mean()
    avg_trades = daily["trades"].mean()

    long_total = int(daily["long_trades"].sum())
    short_total = int(daily["short_trades"].sum())
    n_trades = long_total + short_total

    if not trades.empty:
        wins = trades[trades["pnl"] > 0]
        losses = trades[trades["pnl"] < 0]
        win_rate = 100.0 * len(wins) / len(trades) if len(trades) else 0.0
        profit_factor = (
            wins["pnl"].sum() / abs(losses["pnl"].sum())
            if not losses.empty and losses["pnl"].sum() != 0 else np.inf
        )
        long_pnl_pct = trades.loc[trades["direction"] == 1, "pnl"].sum() * 100
        short_pnl_pct = trades.loc[trades["direction"] == -1, "pnl"].sum() * 100
    else:
        win_rate = 0.0
        profit_factor = np.inf
        long_pnl_pct = 0.0
        short_pnl_pct = 0.0

    max_dd = 100.0 * daily["drawdown"].min()
    sharpe = (
        monthly.mean() / monthly.std() * np.sqrt(12)
        if monthly.std() > 0 and not np.isnan(monthly.std()) else 0.0
    )

    # Calmar ratio = annualized return / max drawdown (both positive numbers).
    calmar = (
        (avg_monthly * 12) / abs(max_dd / 100)
        if max_dd != 0 else np.inf
    )

    return {
        "total_return_pct": total_return * 100,
        "avg_monthly_return_pct": avg_monthly * 100,
        "avg_trades_per_day": avg_trades,
        "long_trades": long_total,
        "short_trades": short_total,
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown_pct": max_dd,
        "sharpe_monthly": sharpe,
        "calmar": calmar,
        "monthly": monthly,
        "long_pnl_pct": long_pnl_pct,
        "short_pnl_pct": short_pnl_pct,
    }


def compute_pair_breakdown(trades_df):
    if trades_df.empty:
        return pd.DataFrame()
    rows = []
    for pair, sub in trades_df.groupby("pair"):
        long_mask = sub["direction"] == 1
        short_mask = sub["direction"] == -1
        rows.append({
            "pair": pair,
            "trades": len(sub),
            "total_pnl_pct": sub["pnl"].sum() * 100,
            "avg_pnl_pct": sub["pnl"].mean() * 100,
            "win_rate_pct": 100 * (sub["pnl"] > 0).mean(),
            "long_trades": long_mask.sum(),
            "short_trades": short_mask.sum(),
            "long_pnl_pct": sub.loc[long_mask, "pnl"].sum() * 100,
            "short_pnl_pct": sub.loc[short_mask, "pnl"].sum() * 100,
        })
    return pd.DataFrame(rows).sort_values("total_pnl_pct", ascending=False)


def compute_drawdown_details(daily_df):
    """Return the deepest drawdown and its start/recovery dates."""
    dd = daily_df["drawdown"]
    min_idx = dd.idxmin()
    peak_before = daily_df.loc[:min_idx, "peak"].idxmax()
    recovery = daily_df.loc[min_idx:, "peak"]
    recovery_idx = recovery[recovery > daily_df.loc[min_idx, "peak"]].index
    recovery_date = recovery_idx[0] if len(recovery_idx) > 0 else None
    return {
        "max_dd_pct": 100 * dd.min(),
        "peak_date": peak_before.date(),
        "trough_date": min_idx.date(),
        "recovery_date": recovery_date.date() if recovery_date else None,
        "duration_days": (min_idx - peak_before).days,
    }


def compute_recommended_leverage(metrics, current_leverage):
    """Return leverage required for exactly +10%/mo and the scaled max DD."""
    current_monthly = metrics["avg_monthly_return_pct"]
    if current_monthly <= 0:
        return np.nan, np.nan
    rec_lev = current_leverage * 10.0 / current_monthly
    rec_dd = metrics["max_drawdown_pct"] * rec_lev / current_leverage
    return rec_lev, rec_dd


def print_strategy_details(name, leverage, result):
    metrics = compute_metrics(result)
    if not metrics:
        print(f"\n{name}: NO TRADES")
        return

    daily = result["daily"]
    trades = result.get("trades", pd.DataFrame())

    print(f"\n{'='*70}")
    print(f"{name} | leverage={leverage:.2f}x")
    print(f"{'='*70}")
    print(f"Total return 2026:        {metrics['total_return_pct']:+.2f}%")
    print(f"Average monthly return:   {metrics['avg_monthly_return_pct']:+.2f}%/mo")
    print(f"Average trades per day:   {metrics['avg_trades_per_day']:.2f}")
    print(f"Long trades / Short trades: {metrics['long_trades']} / {metrics['short_trades']}")
    print(f"Win rate:                 {metrics['win_rate_pct']:.1f}%")
    print(f"Profit factor:            {metrics['profit_factor']:.2f}")
    print(f"Max drawdown:             {metrics['max_drawdown_pct']:.2f}%")
    print(f"Sharpe ratio (monthly):   {metrics['sharpe_monthly']:.2f}")
    print(f"Calmar ratio:             {metrics['calmar']:.2f}")

    rec_lev, rec_dd = compute_recommended_leverage(metrics, leverage)
    if not np.isnan(rec_lev):
        print(f"Recommended leverage for +10%/mo: {rec_lev:.2f}x (estimated MaxDD: {rec_dd:.2f}%)")

    dd_details = compute_drawdown_details(daily)
    print("\nMax drawdown details:")
    print(f"  Peak date:    {dd_details['peak_date']}")
    print(f"  Trough date:  {dd_details['trough_date']}")
    print(f"  Recovery:     {dd_details['recovery_date'] or 'not recovered by end'}")
    print(f"  Depth:        {dd_details['max_dd_pct']:.2f}%")
    print(f"  Duration:     {dd_details['duration_days']} days")

    print("\nMonthly breakdown:")
    for date, ret in metrics["monthly"].items():
        print(f"  {date.strftime('%Y-%m')}: {ret*100:8.2f}%")

    pair_breakdown = compute_pair_breakdown(trades)
    if not pair_breakdown.empty:
        print("\nPer-pair P&L breakdown:")
        print(pair_breakdown.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))


def format_table_row(strategy_name, leverage, metrics, goal_met):
    return {
        "Strategy": strategy_name,
        "Lev": f"{leverage:.1f}",
        "Ret%": f"{metrics['total_return_pct']:+.1f}",
        "Mo%": f"{metrics['avg_monthly_return_pct']:+.1f}",
        "Trades/Day": f"{metrics['avg_trades_per_day']:.1f}",
        "WR%": f"{metrics['win_rate_pct']:.1f}",
        "PF": f"{metrics['profit_factor']:.2f}",
        "MaxDD%": f"{metrics['max_drawdown_pct']:.1f}",
        "Sharpe": f"{metrics['sharpe_monthly']:.2f}",
        "Goal": "✅" if goal_met else "",
    }


def compute_baselines(all_feats, start_date, end_date):
    """Buy-and-hold returns over the same backtest window."""
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    pairs = sorted(all_feats.keys())

    btc_ret = np.nan
    if "btcusdt" in all_feats:
        btc = all_feats["btcusdt"]
        s = btc.loc[btc.index >= start_ts, "close"]
        e = btc.loc[btc.index <= end_ts, "close"]
        if not s.empty and not e.empty:
            btc_ret = e.iloc[-1] / s.iloc[0] - 1.0

    rets = []
    for pair in pairs:
        df = all_feats[pair]
        s = df.loc[df.index >= start_ts, "close"]
        e = df.loc[df.index <= end_ts, "close"]
        if not s.empty and not e.empty:
            rets.append(e.iloc[-1] / s.iloc[0] - 1.0)
    eq_ret = np.mean(rets) if rets else np.nan

    return btc_ret * 100, eq_ret * 100


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("ML 5-minute FINAL OPTIMIZATION")
    print("Short-only / regime-filtered / vol-targeted / Kelly sizing")
    print(f"Daily retraining | LightGBM trees: {LGBM_PARAMS['n_estimators']}")
    print("=" * 70)

    print("\nBuilding features (reusing ml_5min_daily_v2 engineering)...")
    all_feats = prepare_all_features()
    all_feats = add_market_features(all_feats, btc_col="btcusdt")
    all_feats = set_symbol_category(all_feats)
    print(f"Total pairs after market feature merge: {len(all_feats)}")

    print("\nAssembling modelling panel...")
    panel = build_panel(all_feats)
    print(f"Panel shape: {panel.shape}")

    print("\nRunning daily-retrained walk-forward predictions...")
    pred_df, imp_series = run_walkforward(panel)
    print(f"Generated predictions for {pred_df['date'].nunique()} days / {len(pred_df)} pair-days")

    print("\nComputing 20-day realized volatility per pair...")
    pair_vols = compute_pair_vols(all_feats)

    # -----------------------------------------------------------------------
    # Run all configurations
    # -----------------------------------------------------------------------
    configs = []
    results = {}

    # 1. Short-only bottom-3 leverage sweep
    for lev in [1.0, 1.2, 1.3, 1.5, 1.7, 2.0, 2.5]:
        name = f"Short-only bottom-3 ({lev:.1f}x)"
        res = evaluate_short_only(pred_df, pair_vols=pair_vols, k=3, leverage=lev)
        configs.append((name, lev, res))
        results[name] = res

    # 2. Regime-filtered top-3/bottom-3 leverage sweep
    for lev in [1.0, 1.5, 1.7, 2.0, 2.5, 3.0]:
        name = f"Regime-filtered top-3/bottom-3 ({lev:.1f}x)"
        res = evaluate_regime_filtered(pred_df, k=3, leverage=lev)
        configs.append((name, lev, res))
        results[name] = res

    # 3. Volatility-targeted short-only bottom-3 (base portfolio leverage 1.0)
    for lev in [1.0, 1.5, 2.0]:
        name = f"Vol-targeted short-only bottom-3 ({lev:.1f}x)"
        res = evaluate_vol_targeted(
            pred_df, pair_vols, k=3,
            target_vol=TARGET_VOL, max_lev=MAX_LEV_PER_PAIR, portfolio_lev=lev
        )
        configs.append((name, lev, res))
        results[name] = res

    # 4. Kelly-style short-only bottom-3 (base portfolio leverage 1.0)
    for lev in [1.0, 1.5, 2.0]:
        name = f"Kelly short-only bottom-3 ({lev:.1f}x)"
        res = evaluate_kelly(pred_df, pair_vols, k=3, portfolio_lev=lev)
        configs.append((name, lev, res))
        results[name] = res

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------
    table_rows = []
    goal_hitters = []
    for name, lev, res in configs:
        metrics = compute_metrics(res)
        if not metrics:
            continue
        goal_met = round(metrics["avg_monthly_return_pct"], 1) >= 10.0
        table_rows.append(format_table_row(name, lev, metrics, goal_met))
        if goal_met:
            goal_hitters.append((name, lev, res, metrics))

    summary_df = pd.DataFrame(table_rows)
    print("\n" + "=" * 110)
    print("SUMMARY TABLE")
    print("=" * 110)
    print(summary_df.to_string(index=False))

    # -----------------------------------------------------------------------
    # Detailed breakdowns for configs that hit +10%/mo
    # -----------------------------------------------------------------------
    if goal_hitters:
        print("\n" + "=" * 110)
        print("DETAILED BREAKDOWNS FOR CONFIGURATIONS THAT HIT +10%/MO")
        print("=" * 110)
        for name, lev, res, _ in goal_hitters:
            print_strategy_details(name, lev, res)

    # -----------------------------------------------------------------------
    # Calmar analysis
    # -----------------------------------------------------------------------
    print("\n" + "=" * 110)
    print("CALMAR RATIO ANALYSIS")
    print("=" * 110)

    all_rows = []
    for name, lev, res in configs:
        metrics = compute_metrics(res)
        if not metrics:
            continue
        all_rows.append({
            "name": name,
            "leverage": lev,
            "avg_monthly": metrics["avg_monthly_return_pct"],
            "max_dd": metrics["max_drawdown_pct"],
            "calmar": metrics["calmar"],
            "goal_met": round(metrics["avg_monthly_return_pct"], 1) >= 10.0,
            "metrics": metrics,
            "result": res,
        })

    goal_rows = [r for r in all_rows if r["goal_met"]]
    if goal_rows:
        best = max(goal_rows, key=lambda x: x["calmar"])
        print(f"\nHighest Calmar among +10%/mo configs:")
        print(f"  Strategy: {best['name']}")
        print(f"  Leverage: {best['leverage']:.2f}x")
        print(f"  Avg monthly return: {best['avg_monthly']:+.2f}%/mo")
        print(f"  Max drawdown:       {best['max_dd']:.2f}%")
        print(f"  Calmar ratio:       {best['calmar']:.2f}")

        # Show recommended leverage for exactly +10%/mo for every goal hitter.
        print("\nRecommended leverage for exactly +10%/mo (and resulting MaxDD):")
        for row in sorted(goal_rows, key=lambda x: x["calmar"], reverse=True):
            rec_lev, rec_dd = compute_recommended_leverage(row["metrics"], row["leverage"])
            print(f"  {row['name']:50s}  lev={rec_lev:5.2f}x  est.MaxDD={rec_dd:6.2f}%  Calmar={row['calmar']:.2f}")
    else:
        print("\nNo configuration achieved +10%/mo in this optimization run.")
        print("\nRecommended leverage for exactly +10%/mo (extrapolated from actual performance):")
        for row in sorted(all_rows, key=lambda x: x["calmar"], reverse=True):
            if row["avg_monthly"] <= 0:
                continue
            rec_lev, rec_dd = compute_recommended_leverage(row["metrics"], row["leverage"])
            print(f"  {row['name']:50s}  lev={rec_lev:5.2f}x  est.MaxDD={rec_dd:6.2f}%  Calmar={row['calmar']:.2f}")

    # -----------------------------------------------------------------------
    # Lowest-MaxDD goal hitter
    # -----------------------------------------------------------------------
    if goal_rows:
        lowest_dd = min(goal_rows, key=lambda x: abs(x["max_dd"]))
        print("\nConfig with lowest MaxDD that achieves +10%/mo:")
        print(f"  Strategy: {lowest_dd['name']}")
        print(f"  Leverage: {lowest_dd['leverage']:.2f}x")
        print(f"  Avg monthly return: {lowest_dd['avg_monthly']:+.2f}%/mo")
        print(f"  Max drawdown:       {lowest_dd['max_dd']:.2f}%")
        print(f"  Calmar ratio:       {lowest_dd['calmar']:.2f}")

    # -----------------------------------------------------------------------
    # Baselines and feature importances
    # -----------------------------------------------------------------------
    actual_start = pred_df["date"].min()
    actual_end = pred_df["date"].max() + pd.Timedelta(days=1)
    btc_pct, eq_pct = compute_baselines(all_feats, actual_start, actual_end)

    print(f"\n{'='*70}")
    print("Baseline comparisons (buy-and-hold over the backtest window)")
    print(f"Backtest window: {actual_start.date()} -> {actual_end.date()}")
    print(f"{'='*70}")
    print(f"Buy-and-hold BTC:              {btc_pct:+.2f}%")
    print(f"Buy-and-hold equal-weight:     {eq_pct:+.2f}%")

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
