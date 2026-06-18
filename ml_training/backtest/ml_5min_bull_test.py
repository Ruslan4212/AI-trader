#!/usr/bin/env python3
"""
Regime L/S strategy test on bull market years 2023-2024 with 3.0% intraday TP.

Reuses the walk-forward predictions and intraday take-profit logic from
ml_5min_tp.py / ml_5min_tp_lev.py and runs the Regime L/S strategy across
several calendar periods and leverage levels.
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

import ml_5min_shortonly as so
from ml_5min_shortonly import (
    prepare_all_features,
    add_market_features,
    set_symbol_category,
    build_panel,
    run_walkforward,
)
from ml_5min_tp import (
    load_intraday_bars,
    evaluate_regime,
    compute_metrics,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

PERIODS = [
    ("2023", "2023-01-01", "2023-12-31"),
    ("2024", "2024-01-01", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("2026 YTD", "2026-01-01", "2026-06-14"),
]

LEVERAGES = [1.0, 1.36, 1.71, 2.0]
TP_CFG = {"name": "3.0%", "mode": "tp", "tp": 0.030}
LOOKBACK_DAYS = 252


# ---------------------------------------------------------------------------
# Walk-forward wrapper with configurable period
# ---------------------------------------------------------------------------
def run_walkforward_period(panel, start_date, end_date, lookback_days=LOOKBACK_DAYS):
    """Run ml_5min_shortonly.run_walkforward with a custom period/lookback.

    Temporarily overrides the module-level constants so the default 2026 window
    is not enforced.
    """
    orig_start = so.START_DATE
    orig_end = so.END_DATE
    orig_lookback = so.LOOKBACK_DAYS

    so.START_DATE = start_date
    so.END_DATE = end_date
    so.LOOKBACK_DAYS = lookback_days

    try:
        pred_df, imp_series = run_walkforward(
            panel,
            start_date=start_date,
            end_date=end_date,
        )
    finally:
        so.START_DATE = orig_start
        so.END_DATE = orig_end
        so.LOOKBACK_DAYS = orig_lookback

    return pred_df, imp_series


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def regime_days(daily_df):
    """Return dict of days spent in each regime."""
    if daily_df.empty or "regime" not in daily_df.columns:
        return {"bull": 0, "bear": 0, "transition": 0}
    counts = daily_df["regime"].value_counts().to_dict()
    for r in ("bull", "bear", "transition"):
        counts.setdefault(r, 0)
    return counts


def evaluate_leverage(pred_df, all_feats, bars, leverage):
    """Evaluate Regime L/S + 3% TP for a fixed set of predictions."""
    if pred_df is None or pred_df.empty:
        return None

    result = evaluate_regime(
        pred_df,
        bars,
        all_feats,
        k=3,
        leverage=leverage,
        cfg=TP_CFG,
    )

    m = compute_metrics(result)
    if not m:
        return None

    regimes = regime_days(result["daily"])

    return {
        "total_return_pct": m["total_return_pct"],
        "monthly_return_pct": m["avg_monthly_return_pct"],
        "max_drawdown_pct": m["max_drawdown_pct"],
        "long_trades": m["long_trades"],
        "short_trades": m["short_trades"],
        "win_rate_pct": m["win_rate_pct"],
        "profit_factor": m["profit_factor"],
        "sharpe_monthly": m["sharpe_monthly"],
        "bull_days": regimes["bull"],
        "bear_days": regimes["bear"],
        "transition_days": regimes["transition"],
        "trading_days": len(result["daily"]),
        "daily": result["daily"],
    }


def run_period(all_feats, panel, bars, start_date, end_date):
    """Generate predictions once for a period, then evaluate all leverages."""
    pred_df, _ = run_walkforward_period(panel, start_date, end_date)
    results = []
    for lev in LEVERAGES:
        res = evaluate_leverage(pred_df, all_feats, bars, lev)
        if res is not None:
            results.append((lev, res))
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_period_header(period_name, start, end):
    print(f"\n{'='*80}")
    print(f"Period: {period_name}  ({start} -> {end})")
    print(f"{'='*80}")


def print_period_table(rows):
    header = (
        f"{'Lev':>6}  {'TotalRet%':>10}  {'MoRet%':>9}  {'MaxDD%':>8}  "
        f"{'Long':>6}  {'Short':>6}  {'WinRate%':>9}  {'PF':>6}  {'Sharpe':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        pf = f"{r['profit_factor']:.2f}" if np.isfinite(r["profit_factor"]) else "inf"
        print(
            f"{r['leverage']:>6.2f}  "
            f"{r['total_return_pct']:>+10.2f}  "
            f"{r['monthly_return_pct']:>+9.2f}  "
            f"{r['max_drawdown_pct']:>8.2f}  "
            f"{r['long_trades']:>6}  "
            f"{r['short_trades']:>6}  "
            f"{r['win_rate_pct']:>9.1f}  "
            f"{pf:>6}  "
            f"{r['sharpe_monthly']:>7.2f}"
        )


def print_regime_summary(rows):
    header = (
        f"{'Lev':>6}  {'Days':>6}  {'Bull':>6}  {'Bear':>6}  {'Trans':>6}"
    )
    print("\nRegime days:")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['leverage']:>6.2f}  "
            f"{r['trading_days']:>6}  "
            f"{r['bull_days']:>6}  "
            f"{r['bear_days']:>6}  "
            f"{r['transition_days']:>6}"
        )


def print_monthly_breakdown(daily_df, period_name):
    if daily_df.empty:
        return
    monthly = daily_df["return"].resample("ME").apply(lambda x: (1 + x).prod() - 1)
    print(f"\nMonthly breakdown for {period_name}:")
    for date, ret in monthly.items():
        print(f"  {date.strftime('%Y-%m')}: {ret*100:8.2f}%")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 80)
    print("Regime L/S strategy test | 3.0% intraday take-profit")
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

    print("\nLoading intraday 5m bars...")
    bars = load_intraday_bars(pairs)
    print(f"Loaded {len(bars)} pair-day bar sets")

    all_results = []

    for period_name, start_date, end_date in PERIODS:
        print_period_header(period_name, start_date, end_date)

        period_results = run_period(all_feats, panel, bars, start_date, end_date)

        if not period_results:
            print("No results for this period.")
            continue

        period_rows = []
        best_sharpe = None
        for lev, res in period_results:
            row = {
                "leverage": lev,
                "total_return_pct": res["total_return_pct"],
                "monthly_return_pct": res["monthly_return_pct"],
                "max_drawdown_pct": res["max_drawdown_pct"],
                "long_trades": res["long_trades"],
                "short_trades": res["short_trades"],
                "win_rate_pct": res["win_rate_pct"],
                "profit_factor": res["profit_factor"],
                "sharpe_monthly": res["sharpe_monthly"],
                "bull_days": res["bull_days"],
                "bear_days": res["bear_days"],
                "transition_days": res["transition_days"],
                "trading_days": res["trading_days"],
                "daily": res["daily"],
            }
            period_rows.append(row)
            all_results.append({"period": period_name, **row})

            if best_sharpe is None or res["sharpe_monthly"] > best_sharpe["sharpe_monthly"]:
                best_sharpe = row

        print_period_table(period_rows)
        print_regime_summary(period_rows)

        if best_sharpe is not None:
            print_monthly_breakdown(best_sharpe["daily"], f"{period_name} (best Sharpe, {best_sharpe['leverage']:.2f}x)")

    # Cross-period summary table
    print(f"\n{'='*100}")
    print("CROSS-PERIOD SUMMARY (Regime L/S, 3.0% TP)")
    print(f"{'='*100}")
    header = (
        f"{'Period':>10}  {'Lev':>6}  {'TotalRet%':>10}  {'MoRet%':>9}  {'MaxDD%':>8}  "
        f"{'Long':>6}  {'Short':>6}  {'WinRate%':>9}  {'PF':>6}  {'Sharpe':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in all_results:
        pf = f"{r['profit_factor']:.2f}" if np.isfinite(r["profit_factor"]) else "inf"
        print(
            f"{r['period']:>10}  "
            f"{r['leverage']:>6.2f}  "
            f"{r['total_return_pct']:>+10.2f}  "
            f"{r['monthly_return_pct']:>+9.2f}  "
            f"{r['max_drawdown_pct']:>8.2f}  "
            f"{r['long_trades']:>6}  "
            f"{r['short_trades']:>6}  "
            f"{r['win_rate_pct']:>9.1f}  "
            f"{pf:>6}  "
            f"{r['sharpe_monthly']:>7.2f}"
        )
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
