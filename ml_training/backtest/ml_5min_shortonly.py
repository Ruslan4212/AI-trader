#!/usr/bin/env python3
"""
Short-only and regime-filtered ML pipeline for 5-minute crypto data.

Reuses the feature engineering from ml_5min_daily_v2.py and tests the
configurations requested for exploiting the profitability of short signals
in the 2026 bear market.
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
    # Keep only numeric features + symbol for modelling.
    return panel.sort_index()


# ---------------------------------------------------------------------------
# Walk-forward backtest: one model per trading day
# ---------------------------------------------------------------------------
def run_walkforward(panel, start_date=START_DATE, end_date=END_DATE):
    cols = feature_columns(panel)
    numeric_cols = [c for c in cols if c != "symbol"]

    all_dates = sorted(panel.index.unique())
    start_ts = pd.Timestamp(start_date)
    # We need at least LOOKBACK_DAYS history before the first signal date and
    # one extra day for execution prices after the last signal date.
    first_available = all_dates[0]
    last_available = all_dates[-1]
    effective_start = max(start_ts, first_available + pd.Timedelta(days=LOOKBACK_DAYS))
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


def evaluate_short_only(pred_df, k=3, leverage=1.0, confidence_weighted=False):
    """Short the bottom-K (most negative) predictions each day."""
    daily_results = []
    trades = []

    for date, group in pred_df.groupby("date"):
        candidates = group[group["pred_return"] < 0].copy()
        if candidates.empty:
            daily_results.append(_empty_day(date))
            continue

        selected = candidates.nsmallest(k, "pred_return").copy()
        selected["abs_pred"] = -selected["pred_return"]

        if confidence_weighted:
            total = selected["abs_pred"].sum()
            if total <= 0:
                daily_results.append(_empty_day(date))
                continue
            selected["weight"] = leverage * selected["abs_pred"] / total
        else:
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


def evaluate_regime_filtered(pred_df, k=3):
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
                longs["weight"] = 1.0 / len(longs)
        elif regime == "bear":
            neg = group[group["pred_return"] < 0]
            if not neg.empty:
                shorts = neg.nsmallest(k, "pred_return").copy()
                shorts["weight"] = 1.0 / len(shorts)
        else:  # transition
            pos = group[group["pred_return"] > 0]
            neg = group[group["pred_return"] < 0]
            if not pos.empty:
                longs = pos.nlargest(k, "pred_return").copy()
                longs["weight"] = 0.5 / len(longs)
            if not neg.empty:
                shorts = neg.nsmallest(k, "pred_return").copy()
                shorts["weight"] = 0.5 / len(shorts)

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


def evaluate_long_short_topk(pred_df, k=3):
    """Regular v2 behaviour: top-K by absolute prediction, direction by sign."""
    daily_results = []
    trades = []

    for date, group in pred_df.groupby("date"):
        group = group.copy()
        group["abs_pred"] = group["pred_return"].abs()
        selected = group.nlargest(k, "abs_pred").copy()
        selected["weight"] = 1.0 / len(selected)

        if selected.empty:
            daily_results.append(_empty_day(date))
            continue

        day_ret = 0.0
        longs = 0
        shorts = 0
        for _, row in selected.iterrows():
            direction = 1 if row["pred_return"] > 0 else -1
            net = trade_return(
                direction, row["next_open"], row["next_close"],
                high=row["next_high"], low=row["next_low"],
                commission=COMMISSION, slippage=SLIPPAGE,
            )
            contrib = row["weight"] * net
            _record_trade(trades, date, row["pair"], direction, row["pred_return"], contrib)
            day_ret += contrib
            if direction == 1:
                longs += 1
            else:
                shorts += 1

        daily_results.append({
            "date": date,
            "return": day_ret,
            "trades": len(selected),
            "long_trades": longs,
            "short_trades": shorts,
            "regime": row.get("regime", "transition"),
        })

    return _build_result(daily_results, trades)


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


def compute_regime_performance(daily_df):
    rows = []
    for regime, sub in daily_df.groupby("regime"):
        if sub.empty:
            continue
        rows.append({
            "regime": regime,
            "days": len(sub),
            "trades": int(sub["trades"].sum()),
            "total_return_pct": ((1 + sub["return"]).prod() - 1) * 100,
            "avg_daily_return_pct": sub["return"].mean() * 100,
            "win_rate_pct": 100 * (sub["return"] > 0).mean(),
            "max_drawdown_pct": 100 * sub["drawdown"].min(),
        })
    return pd.DataFrame(rows)


def print_result(name, result):
    metrics = compute_metrics(result)
    if not metrics:
        print(f"\n{name}: NO TRADES")
        return

    daily = result["daily"]
    trades = result.get("trades", pd.DataFrame())

    print(f"\n{'='*70}")
    print(name)
    print(f"{'='*70}")
    print(f"Total return 2026:        {metrics['total_return_pct']:+.2f}%")
    print(f"Average monthly return:   {metrics['avg_monthly_return_pct']:+.2f}%/mo")
    print(f"Average trades per day:   {metrics['avg_trades_per_day']:.2f}")
    print(f"Long trades / Short trades: {metrics['long_trades']} / {metrics['short_trades']}")
    print(f"Win rate:                 {metrics['win_rate_pct']:.1f}%")
    print(f"Profit factor:            {metrics['profit_factor']:.2f}")
    print(f"Max drawdown:             {metrics['max_drawdown_pct']:.2f}%")
    print(f"Sharpe ratio (monthly):   {metrics['sharpe_monthly']:.2f}")
    print(f"Long P&L:                 {metrics['long_pnl_pct']:+.2f}%")
    print(f"Short P&L:                {metrics['short_pnl_pct']:+.2f}%")

    print("\nMonthly breakdown:")
    for date, ret in metrics["monthly"].items():
        print(f"  {date.strftime('%Y-%m')}: {ret*100:8.2f}%")

    pair_breakdown = compute_pair_breakdown(trades)
    if not pair_breakdown.empty:
        print("\nPer-pair P&L breakdown:")
        print(pair_breakdown.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))

    regime_perf = compute_regime_performance(daily)
    if not regime_perf.empty:
        print("\nRegime-dependent performance:")
        print(regime_perf.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))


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
    print("ML 5-minute SHORT-ONLY / REGIME-FILTERED daily crypto pipeline")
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

    configs = [
        ("1. Short-only bottom-3", lambda: evaluate_short_only(pred_df, k=3)),
        ("2. Short-only bottom-3 with 2x leverage", lambda: evaluate_short_only(pred_df, k=3, leverage=2.0)),
        ("3. Short-only bottom-5 (aggressive)", lambda: evaluate_short_only(pred_df, k=5)),
        ("4. Regime-filtered top-3/bottom-3", lambda: evaluate_regime_filtered(pred_df, k=3)),
        ("5. Confidence-weighted short-only bottom-3", lambda: evaluate_short_only(pred_df, k=3, confidence_weighted=True)),
        ("6. Regular long/short top-3", lambda: evaluate_long_short_topk(pred_df, k=3)),
    ]

    results = {}
    for name, fn in configs:
        print(f"\n{'#'*70}")
        print(f"Configuration: {name}")
        print(f"{'#'*70}")
        result = fn()
        results[name] = result
        print_result(name, result)

    # Align baseline window with the actual trading period (first signal close
    # to last execution close).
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
