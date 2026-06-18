#!/usr/bin/env python3
"""
Leverage optimizer for Regime L/S with 3.0% intraday take-profit.

Reuses the walk-forward predictions and intraday TP logic from ml_5min_tp.py
and scans a fixed list of leverage values, reporting return, drawdown, Sharpe
and Calmar for each.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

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
from ml_5min_tp import (
    load_intraday_bars,
    evaluate_regime,
    compute_metrics,
)


DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

LEVERAGES = [1.0, 1.2, 1.3, 1.36, 1.4, 1.5, 1.6, 1.71, 2.0]
TP_CFG = {"name": "3.0%", "mode": "tp", "tp": 0.030}
TARGET_MO = 10.0


def add_calmar(metrics):
    """Add Calmar ratio to a metrics dict produced by ml_5min_tp.compute_metrics."""
    if not metrics:
        return metrics
    mo = metrics["avg_monthly_return_pct"]
    dd = metrics["max_drawdown_pct"]
    metrics["calmar"] = (mo * 12.0) / abs(dd) if dd != 0 else np.inf
    return metrics


def print_table(rows):
    header = (
        f"{'Leverage':>8}  {'Ret%':>7}  {'Mo%':>7}  {'Trades/D':>9}  "
        f"{'WR%':>6}  {'PF':>6}  {'MaxDD%':>8}  {'Sharpe':>7}  {'Calmar':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['leverage']:>8.2f}  {r['ret']:>+7.2f}  {r['mo']:>+7.2f}  "
            f"{r['trades_day']:>9.2f}  {r['wr']:>6.1f}  {r['pf']:>6.2f}  "
            f"{r['maxdd']:>+8.2f}  {r['sharpe']:>7.2f}  {r['calmar']:>7.2f}"
        )


def print_monthly(daily_df):
    monthly = daily_df["return"].resample("ME").apply(lambda x: (1 + x).prod() - 1)
    print(f"\n{'='*60}")
    print("Monthly breakdown")
    print(f"{'='*60}")
    for date, ret in monthly.items():
        print(f"  {date.strftime('%Y-%m')}: {ret*100:8.2f}%")


def main():
    print("=" * 70)
    print("Regime L/S leverage optimization | 3.0% intraday TP")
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

    results = {}
    rows = []

    print(f"\nTesting Regime L/S with TP={TP_CFG['name']} across leverages...")
    for lev in LEVERAGES:
        result = evaluate_regime(
            pred_df, bars, all_feats,
            k=3, leverage=lev, cfg=TP_CFG
        )
        results[lev] = result
        m = add_calmar(compute_metrics(result))
        rows.append({
            "leverage": lev,
            "ret": m["total_return_pct"],
            "mo": m["avg_monthly_return_pct"],
            "trades_day": m["trades_per_day"],
            "wr": m["win_rate_pct"],
            "pf": m["profit_factor"],
            "maxdd": m["max_drawdown_pct"],
            "sharpe": m["sharpe_monthly"],
            "calmar": m["calmar"],
            "metrics": m,
        })

    print("\n" + "=" * 80)
    print("Leverage scan results")
    print("=" * 80)
    print_table(rows)

    # --- Highlights ---
    best_return = max(rows, key=lambda r: r["ret"])
    best_calmar = max(rows, key=lambda r: r["calmar"])

    # Closest to +10%/mo, ties broken by lowest MaxDD
    best_10 = min(
        rows,
        key=lambda r: (abs(r["mo"] - TARGET_MO), abs(r["maxdd"]))
    )

    print("\n" + "=" * 80)
    print("HIGHLIGHTS")
    print("=" * 80)
    print(
        f"1. Closest to +{TARGET_MO:.0f}%/mo with lowest MaxDD: "
        f"leverage = {best_10['leverage']:.2f}x  "
        f"(Mo={best_10['mo']:+.2f}%, MaxDD={best_10['maxdd']:.2f}%, Calmar={best_10['calmar']:.2f})"
    )
    print(
        f"2. Highest Calmar ratio:                     "
        f"leverage = {best_calmar['leverage']:.2f}x  "
        f"(Calmar={best_calmar['calmar']:.2f}, Mo={best_calmar['mo']:+.2f}%, MaxDD={best_calmar['maxdd']:.2f}%)"
    )
    print(
        f"3. Highest return:                           "
        f"leverage = {best_return['leverage']:.2f}x  "
        f"(Ret={best_return['ret']:+.2f}%, Mo={best_return['mo']:+.2f}%, MaxDD={best_return['maxdd']:.2f}%)"
    )

    # Monthly breakdown for the best ~+10%/mo configuration
    print(f"\n{'='*80}")
    print(f"Best +{TARGET_MO:.0f}%/mo configuration: leverage = {best_10['leverage']:.2f}x")
    print(f"{'='*80}")
    print_monthly(results[best_10["leverage"]]["daily"])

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
