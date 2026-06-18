#!/usr/bin/env python3
import os, sys, numpy as np, pandas as pd
import warnings, json, lightgbm as lgb
from collections import defaultdict
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from data.features import compute_technical_indicators, prepare_features, get_feature_columns
from backtest.backtest_engine_v2 import BacktestEngineV2

with open("configs/train_config.yaml") as f:
    config = yaml.safe_load(f)

os.makedirs("results", exist_ok=True)

print("=" * 80)
print("  10-MIN ML BACKTEST — 2026")
print("=" * 80)

# ======================== 1. LOAD DATA & MODEL ========================
test_df = pd.read_parquet("data/raw/moex_10min_2026.parquet")
print(f"\nTest data: {len(test_df):,} rows")

test_features = prepare_features(test_df.copy())
feature_cols = get_feature_columns()
test_features = test_features.dropna(subset=feature_cols).reset_index(drop=True)
print(f"After dropna: {len(test_features):,} rows")

model = lgb.Booster(model_file="models/saved/lgbm_10min_model.txt")
features = test_features[feature_cols].values
predictions = model.predict(features)
test_features["ml_pred"] = predictions

print(f"\nPrediction stats: min={predictions.min():.4f}, max={predictions.max():.4f}, "
      f"mean={predictions.mean():.4f}, std={predictions.std():.4f}")
for p in [10, 20, 30, 40, 50, 60, 70, 80, 90]:
    print(f"  {p}th percentile: {np.percentile(predictions, p):.4f}")

BUY_TH = np.percentile(predictions, 70)
SELL_TH = np.percentile(predictions, 30)
print(f"\nThresholds: BUY > {BUY_TH:.4f}, SELL < {SELL_TH:.4f}")

# ======================== 2. PREPARE SYMBOL DATA ========================
symbols = sorted(test_features["symbol"].unique())
symbol_data = {}
for sym in symbols:
    sdf = test_features[test_features["symbol"] == sym].sort_values("time").reset_index(drop=True)
    symbol_data[sym] = {
        "df": sdf,
        "time_idx": {t: i for i, t in enumerate(sdf["time"])},
        "time_list": sdf["time"].tolist(),
        "close_list": sdf["close"].tolist(),
        "pred_list": sdf["ml_pred"].tolist(),
        "ema50_list": sdf["ema_50"].tolist(),
    }

all_times = sorted(test_features["time"].unique())
time_to_symbols = defaultdict(list)
for sym, sd in symbol_data.items():
    for t in sd["time_list"]:
        time_to_symbols[t].append(sym)

print(f"\nUnique timestamps: {len(all_times):,}")
print(f"Symbols: {symbols}")

# ======================== 3. CUSTOM ENGINE ========================
class TenMinBacktestEngine(BacktestEngineV2):
    def __init__(self, config, risk_pct=0.02, max_pos_pct=0.25, sl_pct=0.015, tp_pct=0.04):
        super().__init__(config)
        self.risk_pct = risk_pct
        self.max_pos_pct = max_pos_pct
        self.sl_pct = sl_pct
        self.tp_pct = tp_pct

    def calculate_position_size(self, symbol, price, side="buy"):
        max_pos_value = self.equity * self.max_pos_pct
        risk_amount = self.equity * self.risk_pct
        stop_distance = price * self.sl_pct
        risk_based_qty = max(1, int(risk_amount / max(stop_distance, 1)))
        max_qty = int(max_pos_value / price)
        return min(risk_based_qty, max_qty)

# ======================== 4. OPTIMIZED BACKTEST RUNNER ========================
def run_backtest(config, engine_params, signal_func, warmup=200):
    engine = TenMinBacktestEngine(config, **engine_params)
    counts = {sym: 0 for sym in symbols}

    for ts in all_times:
        syms_here = time_to_symbols.get(ts, [])
        if not syms_here:
            continue

        mp = {sym: symbol_data[sym]["close_list"][symbol_data[sym]["time_idx"][ts]]
              for sym in syms_here}
        engine.update_positions(mp)

        for sym in syms_here:
            sd = symbol_data[sym]
            idx = sd["time_idx"][ts]
            counts[sym] += 1
            if counts[sym] <= warmup:
                continue

            price = sd["close_list"][idx]
            pred = sd["pred_list"][idx]
            signal = signal_func(sym, price, pred, sd, idx)
            if signal is None or signal == "neutral":
                continue

            in_pos = sym in engine.positions
            pos_type = engine.positions[sym].type if in_pos else None

            if signal == "buy":
                if in_pos and pos_type == "short":
                    engine.execute_trade(sym, "buy", engine.positions[sym].quantity, price, timestamp=ts)
                    in_pos = sym in engine.positions
                    pos_type = engine.positions[sym].type if in_pos else None
                if not in_pos or pos_type != "long":
                    qty = engine.calculate_position_size(sym, price, "buy")
                    if qty > 0:
                        engine.execute_trade(sym, "buy", qty, price, timestamp=ts)
                        if sym in engine.positions:
                            engine.positions[sym].stop_loss = price * (1 - engine.sl_pct)
                            engine.positions[sym].take_profit = price * (1 + engine.tp_pct)

            elif signal == "sell":
                if in_pos and pos_type == "long":
                    engine.execute_trade(sym, "sell", engine.positions[sym].quantity, price, timestamp=ts)
                    in_pos = sym in engine.positions
                    pos_type = engine.positions[sym].type if in_pos else None
                if not in_pos or pos_type != "short":
                    qty = engine.calculate_position_size(sym, price, "sell")
                    if qty > 0:
                        engine.execute_trade(sym, "sell", qty, price, timestamp=ts)
                        if sym in engine.positions:
                            engine.positions[sym].stop_loss = price * (1 + engine.sl_pct)
                            engine.positions[sym].take_profit = price * (1 - engine.tp_pct)

        engine.equity_curve.append({
            "time": str(ts),
            "equity": round(engine.equity, 2),
            "cash": round(engine.cash, 2),
        })

    return engine

# ======================== 5. SIGNAL FUNCTIONS ========================
WARMUP = 200

def signal_pure_ml(sym, price, pred, sd, idx):
    if pred > BUY_TH:
        return "buy"
    if pred < SELL_TH:
        return "sell"
    return "neutral"

def signal_ml_ema50(sym, price, pred, sd, idx):
    ema50 = sd["ema50_list"][idx]
    if pred > BUY_TH and price > ema50:
        return "buy"
    if pred < SELL_TH and price < ema50:
        return "sell"
    return "neutral"

def signal_ema50_binary(sym, price, pred, sd, idx):
    ema50 = sd["ema50_list"][idx]
    if price > ema50 * 1.02:
        return "buy"
    if price < ema50 * 0.98:
        return "sell"
    return "neutral"

# ======================== 6. METRICS HELPERS ========================
def get_metrics(engine):
    if len(engine.equity_curve) < 2:
        return {"total_return_pct": 0, "sharpe_ratio": 0, "max_drawdown_pct": 0,
                "win_rate_pct": 0, "profit_factor": 0, "total_trades": 0,
                "final_equity": float(engine.initial_capital)}
    return engine._compute_metrics(engine.equity_curve)

def print_monthly(engine, name):
    ec = engine.equity_curve
    if len(ec) < 2:
        return
    df = pd.DataFrame(ec)
    df["time"] = pd.to_datetime(df["time"])
    df["month"] = df["time"].dt.to_period("M")
    monthly = df.groupby("month").agg({"equity": "last"}).reset_index()
    monthly["return_pct"] = monthly["equity"].pct_change() * 100
    monthly.loc[0, "return_pct"] = (monthly.loc[0, "equity"] / engine.initial_capital - 1) * 100
    print(f"\n  {name} — Monthly Breakdown:")
    print(f"  {'Month':<12} {'Equity':>10} {'Return%':>10}")
    print(f"  {'-'*34}")
    for _, r in monthly.iterrows():
        print(f"  {str(r['month']):<12} {r['equity']:>10.2f} {r['return_pct']:>+9.2f}%")

def fmt(m):
    return (m["total_return_pct"], m["sharpe_ratio"], m["max_drawdown_pct"],
            m.get("win_rate_pct", 0), m.get("profit_factor", 0),
            m.get("total_trades", 0), m.get("final_equity", 0))

# ======================== 7. RUN BACKTESTS ========================
print("\n" + "-" * 60)
print("BACKTEST A: Pure ML")
print("-" * 60)
eng_a = run_backtest(config,
    {"risk_pct": 0.02, "max_pos_pct": 0.25, "sl_pct": 0.015, "tp_pct": 0.04},
    signal_pure_ml, warmup=WARMUP)
ma = get_metrics(eng_a)
print(f"  Return: {ma['total_return_pct']:+.2f}% | Sharpe: {ma['sharpe_ratio']:.3f} | "
      f"MaxDD: {ma['max_drawdown_pct']:.2f}% | WinRate: {ma['win_rate_pct']:.1f}% | "
      f"ProfitF: {ma['profit_factor']:.2f} | Trades: {ma['total_trades']} | "
      f"FinalEq: {ma['final_equity']:.2f}")
print_monthly(eng_a, "Pure ML")

print("\n" + "-" * 60)
print("BACKTEST B: ML + EMA50 Filter")
print("-" * 60)
eng_b = run_backtest(config,
    {"risk_pct": 0.02, "max_pos_pct": 0.25, "sl_pct": 0.015, "tp_pct": 0.04},
    signal_ml_ema50, warmup=WARMUP)
mb = get_metrics(eng_b)
print(f"  Return: {mb['total_return_pct']:+.2f}% | Sharpe: {mb['sharpe_ratio']:.3f} | "
      f"MaxDD: {mb['max_drawdown_pct']:.2f}% | WinRate: {mb['win_rate_pct']:.1f}% | "
      f"ProfitF: {mb['profit_factor']:.2f} | Trades: {mb['total_trades']} | "
      f"FinalEq: {mb['final_equity']:.2f}")
print_monthly(eng_b, "ML+EMA50")

print("\n" + "-" * 60)
print("BACKTEST C: EMA50 Binary")
print("-" * 60)
eng_c = run_backtest(config,
    {"risk_pct": 0.04, "max_pos_pct": 1.0, "sl_pct": 0.03, "tp_pct": 0.12},
    signal_ema50_binary, warmup=WARMUP)
mc = get_metrics(eng_c)
print(f"  Return: {mc['total_return_pct']:+.2f}% | Sharpe: {mc['sharpe_ratio']:.3f} | "
      f"MaxDD: {mc['max_drawdown_pct']:.2f}% | WinRate: {mc['win_rate_pct']:.1f}% | "
      f"ProfitF: {mc['profit_factor']:.2f} | Trades: {mc['total_trades']} | "
      f"FinalEq: {mc['final_equity']:.2f}")
print_monthly(eng_c, "EMA50 Binary")

# ======================== 8. COMPARISON TABLE ========================
print()
print("=" * 80)
print("  SUMMARY TABLE — 10-MIN ML BACKTEST 2026")
print("=" * 80)
print(f"  {'Strategy':<20} {'Return%':>10} {'Sharpe':>8} {'MaxDD%':>8} "
      f"{'WinRate%':>9} {'ProfitF':>8} {'Trades':>7} {'FinalEq':>10}")
print("  " + "-" * 80)

rows = [("Pure ML", ma), ("ML+EMA50", mb), ("EMA50 Binary", mc)]
for name, m in rows:
    r, s, dd, wr, pf, t, fe = fmt(m)
    print(f"  {name:<20} {r:>+9.2f}% {s:>8.3f} {dd:>7.2f}% {wr:>8.1f}% "
          f"{pf:>8.2f} {t:>7d} {fe:>10.2f}")

print("  " + "-" * 80)
print("=" * 80)

# ======================== 9. SAVE RESULTS ========================
results_data = {}
for name, m in [("pure_ml", ma), ("ml_ema50", mb), ("ema50_binary", mc)]:
    results_data[f"backtest_{name}"] = {k: v for k, v in m.items() if k != "equity_curve"}

with open("results/backtest_10min_results.json", "w") as f:
    json.dump(results_data, f, indent=2)

print(f"\nResults saved to results/backtest_10min_results.json")
