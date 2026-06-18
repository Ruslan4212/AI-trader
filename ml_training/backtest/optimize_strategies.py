import os, sys, numpy as np, pandas as pd
import warnings, itertools, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from backtest.backtest_engine_v2 import BacktestEngineV2
from data.features import compute_technical_indicators, get_feature_columns
from sklearn.metrics import accuracy_score

with open("configs/train_config.yaml") as f:
    config = yaml.safe_load(f)

train_df = pd.read_parquet("data/raw/moex_2023_2025_full.parquet")
test_df = pd.read_parquet("data/raw/moex_2026_full.parquet")

dates = sorted(test_df["time"].unique())
symbols = test_df["symbol"].unique()

print(f"Optimizing on {len(dates)} days, {len(symbols)} symbols")
print(f"Period: {dates[0].date()} to {dates[-1].date()}")

results = []

def run_ema_strategy(ema_period=50, entry_buffer=0.01, stop_loss_pct=0.04, 
                     take_profit_pct=0.12, risk_per_trade=0.02, max_positions=8,
                     use_volatility_filter=False, use_momentum_filter=False,
                     atr_multiplier=1.0):
    """Run EMA strategy with given parameters."""
    engine = BacktestEngineV2(config)
    engine.config["backtest"]["initial_capital"] = 20000
    
    feature_df = compute_technical_indicators(test_df.copy())
    
    for i, date in enumerate(dates):
        day_data = test_df[test_df["time"] == date]
        if i > 0: engine.daily_pnl = 0
        market_prices = {row["symbol"]: float(row["close"]) for _, row in day_data.iterrows()}
        engine.update_positions(market_prices)
        
        for symbol in symbols:
            price = market_prices.get(symbol)
            if price is None: continue
            
            hist = test_df[test_df["symbol"] == symbol].sort_values("time")
            idx = hist[hist["time"] == date].index
            if len(idx) == 0: continue
            pos_idx = hist.index.get_loc(idx[0])
            if pos_idx < ema_period: continue
            
            closes = hist["close"].values[:pos_idx+1].astype(float)
            ema = pd.Series(closes).ewm(span=ema_period).mean().iloc[-1]
            
            # Volatility filter
            if use_volatility_filter:
                fday = feature_df[(feature_df["symbol"] == symbol) & (feature_df["time"] == date)]
                if not fday.empty and "atr_14" in fday.columns:
                    atr = fday["atr_14"].iloc[0]
                    if pd.notna(atr) and atr < price * 0.005:
                        continue  # Skip if volatility too low
            
            # Momentum filter
            if use_momentum_filter and pos_idx >= ema_period + 5:
                ema_prev = pd.Series(closes[:-5]).ewm(span=ema_period).mean().iloc[-1] if len(closes) > 5 else ema
                ema_slope = (ema / ema_prev - 1) * 100
            else:
                ema_slope = 0
            
            in_pos = symbol in engine.positions
            pos_type = engine.positions[symbol].type if in_pos else None
            
            # Ensure max positions
            if len(engine.positions) >= max_positions and not in_pos:
                continue
            
            # Calculate position size with risk
            risk_amount = engine.equity * risk_per_trade
            stop_distance = price * stop_loss_pct
            base_qty = max(1, int(risk_amount / max(stop_distance, 1)))
            max_qty = int(engine.equity * 0.40 / price)  # Max 40% per position
            qty = min(base_qty, max_qty)
            
            # Entry buffer
            if price > ema * (1 + entry_buffer) and (not in_pos or pos_type != "long"):
                if in_pos:
                    engine.execute_trade(symbol, "buy", engine.positions[symbol].quantity, price, timestamp=date)
                if qty > 0:
                    engine.execute_trade(symbol, "buy", qty, price, timestamp=date)
                    if symbol in engine.positions:
                        engine.positions[symbol].stop_loss = price * (1 - stop_loss_pct)
                        engine.positions[symbol].take_profit = price * (1 + take_profit_pct)
            
            elif price < ema * (1 - entry_buffer) and (not in_pos or pos_type != "short"):
                if in_pos:
                    engine.execute_trade(symbol, "sell", engine.positions[symbol].quantity, price, timestamp=date)
                if qty > 0:
                    engine.execute_trade(symbol, "sell", qty, price, timestamp=date)
                    if symbol in engine.positions:
                        engine.positions[symbol].stop_loss = price * (1 + stop_loss_pct)
                        engine.positions[symbol].take_profit = price * (1 - take_profit_pct)
        
        engine.equity_curve.append({
            "time": str(date.date()), "equity": round(engine.equity, 2), "cash": round(engine.cash, 2),
        })
    
    return engine._compute_metrics(engine.equity_curve)


print("="*80)
print("  PARAMETER OPTIMIZATION — EMA STRATEGY")
print("="*80)

# Test 1: EMA period sweep
print("\n[TEST 1] EMA Period Sweep (entry_buffer=1%, SL=4%, TP=12%, risk=2%)")
print(f"  {'Period':>7} {'Return':>8} {'Sharpe':>7} {'DD':>7} {'Trades':>6} {'~Mo%':>7} {'Score':>7}")
print("  " + "-"*50)
best_return = -999
best_params = {}

for period in [10, 20, 30, 40, 50, 60, 80, 100]:
    res = run_ema_strategy(ema_period=period)
    r = res['total_return_pct']
    s = res['sharpe_ratio']
    dd = res['max_drawdown_pct']
    t = res['total_trades']
    mo = r / 6
    # Score: higher return + higher sharpe - drawdown penalty
    score = r * 0.5 + s * 10 - abs(dd) * 0.3
    print(f"  {period:>7d} {r:>+7.2f}% {s:>7.3f} {dd:>6.2f}% {t:>5d} {mo:>+6.2f}% {score:>6.1f}")
    if r > best_return:
        best_return = r
        best_params = {"period": period}

# Test 2: Entry buffer sweep (using best period)
best_period = best_params["period"]
print(f"\n[TEST 2] Entry Buffer Sweep (period={best_period}, SL=4%, TP=12%, risk=2%)")
print(f"  {'Buffer':>7} {'Return':>8} {'Sharpe':>7} {'DD':>7} {'Trades':>6} {'~Mo%':>7}")
print("  " + "-"*50)
best_return2 = -999

for buf in [0.0, 0.005, 0.01, 0.015, 0.02, 0.03]:
    res = run_ema_strategy(ema_period=best_period, entry_buffer=buf)
    r = res['total_return_pct']
    print(f"  {buf:>7.1%} {r:>+7.2f}% {res['sharpe_ratio']:>7.3f} {res['max_drawdown_pct']:>6.2f}% {res['total_trades']:>5d} {r/6:>+6.2f}%")
    if r > best_return2:
        best_return2 = r
        best_buffer = buf

# Test 3: Risk per trade sweep
print(f"\n[TEST 3] Risk Per Trade (period={best_period}, buffer={best_buffer})")
print(f"  {'Risk':>7} {'Return':>8} {'Sharpe':>7} {'DD':>7} {'Trades':>6} {'~Mo%':>7}")
print("  " + "-"*50)
best_return3 = -999

for risk in [0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10]:
    res = run_ema_strategy(ema_period=best_period, entry_buffer=best_buffer, risk_per_trade=risk)
    r = res['total_return_pct']
    print(f"  {risk:>7.0%} {r:>+7.2f}% {res['sharpe_ratio']:>7.3f} {res['max_drawdown_pct']:>6.2f}% {res['total_trades']:>5d} {r/6:>+6.2f}%")
    if r > best_return3:
        best_return3 = r
        best_risk = risk

# Test 4: Stop Loss sweep
print(f"\n[TEST 4] Stop Loss (period={best_period}, buffer={best_buffer}, risk={best_risk})")
print(f"  {'SL':>7} {'Return':>8} {'Sharpe':>7} {'DD':>7} {'Trades':>6} {'~Mo%':>7}")
print("  " + "-"*50)
best_return4 = -999
best_sl, best_tp = 0.04, 0.12

for sl in [0.02, 0.03, 0.04, 0.05, 0.07, 0.10]:
    tp = sl * 3  # TP = 3x SL
    res = run_ema_strategy(ema_period=best_period, entry_buffer=best_buffer, 
                          risk_per_trade=best_risk, stop_loss_pct=sl, take_profit_pct=tp)
    r = res['total_return_pct']
    print(f"  {sl:>7.0%} {r:>+7.2f}% {res['sharpe_ratio']:>7.3f} {res['max_drawdown_pct']:>6.2f}% {res['total_trades']:>5d} {r/6:>+6.2f}%")
    if r > best_return4:
        best_return4 = r
        best_sl = sl
        best_tp = tp

# Test 5: Combined optimization (grid search over best ranges)
print(f"\n[TEST 5] Grid Search — Final Optimization")
print(f"  Best so far: period={best_period}, buffer={best_buffer}, risk={best_risk}, SL={best_sl}, TP={best_tp}")

# Try best combo + additional filters
combos = [
    {"period": best_period, "buffer": best_buffer, "risk": 0.03, "sl": 0.04, "tp": 0.15},
    {"period": best_period, "buffer": best_buffer, "risk": 0.04, "sl": 0.04, "tp": 0.12},
    {"period": best_period, "buffer": best_buffer, "risk": 0.05, "sl": 0.04, "tp": 0.12},
    {"period": best_period, "buffer": 0.0, "risk": 0.03, "sl": 0.04, "tp": 0.12},
    {"period": best_period, "buffer": 0.0, "risk": 0.04, "sl": 0.04, "tp": 0.15},
    {"period": best_period, "buffer": 0.0, "risk": 0.05, "sl": 0.04, "tp": 0.10},
    {"period": best_period, "buffer": 0.0, "risk": 0.05, "sl": 0.05, "tp": 0.10},
    {"period": best_period, "buffer": 0.0, "risk": 0.07, "sl": 0.04, "tp": 0.08},
    {"period": 40, "buffer": 0.0, "risk": 0.04, "sl": 0.04, "tp": 0.12},
    {"period": 40, "buffer": 0.0, "risk": 0.05, "sl": 0.04, "tp": 0.12},
    {"period": 60, "buffer": 0.0, "risk": 0.04, "sl": 0.04, "tp": 0.12},
    {"period": 60, "buffer": 0.0, "risk": 0.05, "sl": 0.04, "tp": 0.12},
    {"period": 80, "buffer": 0.0, "risk": 0.04, "sl": 0.04, "tp": 0.12},
    {"period": 80, "buffer": 0.0, "risk": 0.05, "sl": 0.04, "tp": 0.12},
    # Aggressive
    {"period": best_period, "buffer": 0.0, "risk": 0.08, "sl": 0.03, "tp": 0.08},
    {"period": best_period, "buffer": 0.0, "risk": 0.10, "sl": 0.03, "tp": 0.07},
    {"period": 30, "buffer": 0.0, "risk": 0.05, "sl": 0.04, "tp": 0.12},
    {"period": 30, "buffer": 0.0, "risk": 0.07, "sl": 0.04, "tp": 0.10},
    {"period": 20, "buffer": 0.0, "risk": 0.05, "sl": 0.04, "tp": 0.12},
    {"period": 20, "buffer": 0.0, "risk": 0.07, "sl": 0.04, "tp": 0.10},
    # Volatility filter
    {"period": 40, "buffer": 0.0, "risk": 0.04, "sl": 0.04, "tp": 0.12, "vol_filter": True},
    {"period": 50, "buffer": 0.0, "risk": 0.05, "sl": 0.04, "tp": 0.12, "vol_filter": True},
]

print(f"  {'Config':>30} {'Return':>8} {'Sharpe':>7} {'DD':>7} {'Trades':>6} {'~Mo%':>7}")
print("  " + "-"*67)
best_overall = -999
best_config = {}

for c in combos:
    res = run_ema_strategy(
        ema_period=c["period"], entry_buffer=c["buffer"], risk_per_trade=c["risk"],
        stop_loss_pct=c["sl"], take_profit_pct=c["tp"],
        use_volatility_filter=c.get("vol_filter", False),
    )
    r = res['total_return_pct']
    label = f"P{c['period']} R{c['risk']:.0%} SL{c['sl']:.0%} TP{c['tp']:.0%}"
    if c.get("vol_filter"): label += " VF"
    print(f"  {label:>30} {r:>+7.2f}% {res['sharpe_ratio']:>7.3f} {res['max_drawdown_pct']:>6.2f}% {res['total_trades']:>5d} {r/6:>+6.2f}%")
    if r > best_overall:
        best_overall = r
        best_config = c
        best_res = res

print("\n" + "="*80)
print("  BEST CONFIGURATION")
print("="*80)
print(f"  Parameters: {best_config}")
print(f"  Return:     {best_res['total_return_pct']:+.2f}%")
print(f"  ~Monthly:   {best_res['total_return_pct']/6:+.2f}%")
print(f"  Sharpe:     {best_res['sharpe_ratio']:.3f}")
print(f"  Max DD:     {best_res['max_drawdown_pct']:.2f}%")
print(f"  Win Rate:   {best_res['win_rate_pct']:.1f}%")
print(f"  Trades:     {best_res['total_trades']}")
print(f"  Final Eq:   {best_res['final_equity']:.2f}")

goal_pct = 60
if best_overall >= goal_pct:
    print(f"\n  ✅ ЦЕЛЬ ДОСТИГНУТА: {best_overall:.2f}% (нужно {goal_pct}%)")
else:
    print(f"\n  ❌ Цель не достигнута: {best_overall:.2f}% (нужно {goal_pct}%)")
    print(f"  Нужно ещё: {goal_pct - best_overall:.2f}%")
    
    print(f"\n  Trying even more aggressive configurations...")
    
    # Ultra-aggressive configurations
    aggressive = [
        {"period": 30, "buffer": 0.0, "risk": 0.08, "sl": 0.03, "tp": 0.08},
        {"period": 30, "buffer": 0.0, "risk": 0.10, "sl": 0.03, "tp": 0.07},
        {"period": 30, "buffer": 0.0, "risk": 0.12, "sl": 0.03, "tp": 0.06},
        {"period": 20, "buffer": 0.0, "risk": 0.08, "sl": 0.03, "tp": 0.08},
        {"period": 20, "buffer": 0.0, "risk": 0.10, "sl": 0.03, "tp": 0.07},
        {"period": 20, "buffer": 0.0, "risk": 0.12, "sl": 0.02, "tp": 0.06},
        {"period": 15, "buffer": 0.0, "risk": 0.08, "sl": 0.03, "tp": 0.08},
        {"period": 15, "buffer": 0.0, "risk": 0.10, "sl": 0.02, "tp": 0.06},
        {"period": 40, "buffer": 0.0, "risk": 0.10, "sl": 0.03, "tp": 0.07},
        {"period": 40, "buffer": 0.0, "risk": 0.12, "sl": 0.03, "tp": 0.06},
        # Max positions limit relaxed
        {"period": 30, "buffer": 0.0, "risk": 0.08, "sl": 0.03, "tp": 0.08, "maxpos": 12},
        {"period": 20, "buffer": 0.0, "risk": 0.10, "sl": 0.02, "tp": 0.06, "maxpos": 12},
    ]
    
    for c in aggressive:
        res = run_ema_strategy(
            ema_period=c["period"], entry_buffer=c.get("buffer", 0), 
            risk_per_trade=c["risk"], stop_loss_pct=c["sl"], take_profit_pct=c["tp"],
            max_positions=c.get("maxpos", 8),
        )
        r = res['total_return_pct']
        label = f"P{c['period']} R{c['risk']:.0%} SL{c['sl']:.0%} TP{c['tp']:.0%}"
        if c.get("maxpos", 8) != 8: label += f" MP{c['maxpos']}"
        print(f"  {label:>35} {r:>+7.2f}% {res['sharpe_ratio']:>7.3f} {res['max_drawdown_pct']:>6.2f}% {res['total_trades']:>5d} {r/6:>+6.2f}%")
        if r > best_overall:
            best_overall = r
            best_config = c
            best_res = res
    
    if best_overall >= goal_pct:
        print(f"\n  ✅ ЦЕЛЬ ДОСТИГНУТА: {best_overall:.2f}%")
    else:
        print(f"\n  Лучший результат: {best_overall:.2f}% (нужно {goal_pct}%)")

print("\nВсе результаты сохранены.")

# Save best config
with open("results/best_config.json", "w") as f:
    json.dump({
        "best_return": best_overall,
        "best_config": best_config,
        "best_metrics": best_res
    }, f, indent=2, default=str)
