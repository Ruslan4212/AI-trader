#!/usr/bin/env python3
import sys
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

SCRIPT_DIR = Path("/home/rus/AIprojectFree/ml_training/backtest")
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ml_5min_shortonly import (
    prepare_all_features, add_market_features, set_symbol_category,
    build_panel, run_walkforward,
)
from ml_5min_tp import load_intraday_bars, evaluate_regime, compute_metrics
import pandas as pd

all_feats = prepare_all_features()
all_feats = add_market_features(all_feats, btc_col="btcusdt")
all_feats = set_symbol_category(all_feats)
pairs = sorted(all_feats.keys())
panel = build_panel(all_feats)

pred_df, imp = run_walkforward(panel, start_date="2026-01-01", end_date="2026-12-31")
bars = load_intraday_bars(pairs)

# Original Regime L/S + 3% TP at 1x
TP_CFG = {"name": "3.0%", "mode": "tp", "tp": 0.030}
res_orig = evaluate_regime(pred_df, bars, all_feats, k=3, leverage=1.0, cfg=TP_CFG)
m_orig = compute_metrics(res_orig)
print("Original evaluate_regime 2026 1x:")
for k in ["total_return_pct","avg_monthly_return_pct","max_drawdown_pct","trades_per_day","win_rate_pct","profit_factor","sharpe_monthly"]:
    print(f"  {k}: {m_orig[k]}")

# Our version
import ml_5min_robust as robust
pred_df2 = robust.add_btc_and_confidence_info(pred_df, all_feats)
pred_period = pred_df2[(pred_df2["trade_date"] >= "2026-01-01") & (pred_df2["trade_date"] <= "2026-06-14")].copy()
res_our = robust.evaluate_strategy(pred_period, bars, k=3, leverage=1.0, tp_pct=0.03,
                                   skip_transition=False, confidence_filter=False,
                                   vol_filter=False, momentum_confirm=False)
m_our = robust.compute_metrics(res_our, leverage=1.0)
print("\nOur evaluate_strategy 2026 1x (tp=3%):")
for k in ["total_return_pct","avg_monthly_return_pct","max_drawdown_pct","trades_per_day","win_rate_pct","profit_factor","sharpe_monthly"]:
    print(f"  {k}: {m_our[k]}")

print("\nRegime counts original:")
print(res_orig["daily"]["regime"].value_counts())
print("\nRegime counts ours:")
print(res_our["daily"]["regime"].value_counts())

# Print first few predictions and selections
print("\nPredictions for 2026-01-01:")
print(pred_df[pred_df["date"]=="2026-01-01"][["pair","pred_return","regime"]].sort_values("pred_return").to_string())

print("\nOriginal first day trade rows (if any):")
if not res_orig["trades"].empty:
    print(res_orig["trades"].head(6).to_string())
print("\nOur first exec day trade rows:")
if not res_our["trades"].empty:
    print(res_our["trades"][res_our["trades"]["date"]=="2026-01-02"].to_string())

print("\nFirst 10 daily returns original:")
print(res_orig["daily"]["return"].head(10).to_string())
print("\nFirst 10 daily returns ours:")
print(res_our["daily"]["return"].head(10).to_string())
