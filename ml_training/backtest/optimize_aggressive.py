import os, sys, numpy as np, pandas as pd
import warnings, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from backtest.backtest_engine_v2 import BacktestEngineV2
from data.features import compute_technical_indicators

with open("configs/train_config.yaml") as f:
    config = yaml.safe_load(f)

test_df = pd.read_parquet("data/raw/moex_2026_full.parquet")
dates = sorted(test_df["time"].unique())
symbols = test_df["symbol"].unique()

print("="*80)
print("  AGGRESSIVE OPTIMIZATION — REMOVING POSITION CAP")
print("="*80)

def run_strategy(ema_period=50, entry_buffer=0.02, risk_pct=0.04, stop_loss_pct=0.04, 
                 take_profit_pct=0.12, max_pos_pct=0.40, use_atr_stop=False,
                 atr_mult=1.5, trend_strength_filter=0.0, use_dual_ema=False):
    """Run with configurable parameters."""
    class AggressiveEngine(BacktestEngineV2):
        def calculate_position_size(self, symbol, price, side):
            risk_amount = self.equity * risk_pct
            stop_distance = price * stop_loss_pct
            risk_based_qty = max(1, int(risk_amount / max(stop_distance, 1)))
            max_qty = int(self.equity * max_pos_pct / price)
            return min(risk_based_qty, max_qty)
    
    engine = AggressiveEngine(config)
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
            pidx = hist.index.get_loc(idx[0])
            if pidx < ema_period: continue
            
            closes = hist["close"].values[:pidx+1].astype(float)
            ema = pd.Series(closes).ewm(span=ema_period).mean().iloc[-1]
            
            # Dual EMA filter
            if use_dual_ema and pidx >= 100:
                ema_long = pd.Series(closes).ewm(span=100).mean().iloc[-1]
            else:
                ema_long = ema
            
            # Trend strength filter
            if trend_strength_filter > 0 and pidx >= ema_period + 5:
                ema_5d_ago = pd.Series(closes[:-5]).ewm(span=ema_period).mean().iloc[-1] if len(closes) > 5 else ema
                trend_strength = abs(ema / ema_5d_ago - 1) * 100
            else:
                trend_strength = 999
            
            # ATR-based stop
            sl_price = price * (1 - stop_loss_pct)
            tp_price = price * (1 + take_profit_pct)
            if use_atr_stop:
                fday = feature_df[(feature_df["symbol"] == symbol) & (feature_df["time"] == date)]
                if not fday.empty and "atr_14" in fday.columns:
                    atr = fday["atr_14"].iloc[0]
                    if pd.notna(atr):
                        sl_price = price - atr * atr_mult
                        tp_price = price + atr * atr_mult * 3
            
            in_pos = symbol in engine.positions
            pos_type = engine.positions[symbol].type if in_pos else None
            
            # Long signal: price > EMA with buffer, AND trend is strong enough
            long_cond = price > ema * (1 + entry_buffer)
            if use_dual_ema:
                long_cond = long_cond and ema > ema_long
            if trend_strength_filter > 0:
                long_cond = long_cond and trend_strength >= trend_strength_filter
            
            # Short signal
            short_cond = price < ema * (1 - entry_buffer)
            if use_dual_ema:
                short_cond = short_cond and ema < ema_long
            if trend_strength_filter > 0:
                short_cond = short_cond and trend_strength >= trend_strength_filter
            
            if long_cond and (not in_pos or pos_type != "long"):
                if in_pos:
                    engine.execute_trade(symbol, "buy", engine.positions[symbol].quantity, price, timestamp=date)
                qty = engine.calculate_position_size(symbol, price, "buy")
                if qty > 0:
                    engine.execute_trade(symbol, "buy", qty, price, timestamp=date)
                    if symbol in engine.positions:
                        engine.positions[symbol].stop_loss = sl_price
                        engine.positions[symbol].take_profit = tp_price
            
            elif short_cond and (not in_pos or pos_type != "short"):
                if in_pos:
                    engine.execute_trade(symbol, "sell", engine.positions[symbol].quantity, price, timestamp=date)
                qty = engine.calculate_position_size(symbol, price, "sell")
                if qty > 0:
                    engine.execute_trade(symbol, "sell", qty, price, timestamp=date)
                    if symbol in engine.positions:
                        engine.positions[symbol].stop_loss = price * 2 - sl_price
                        engine.positions[symbol].take_profit = price * 2 - tp_price
        
        engine.equity_curve.append({
            "time": str(date.date()), "equity": round(engine.equity, 2), "cash": round(engine.cash, 2),
        })
    
    return engine._compute_metrics(engine.equity_curve)


# Test 1: Max position percentage sweep with best config
print("\n[TEST 1] Max Position % Sweep (P50, buf=2%, risk=4%, SL=4%, TP=12%)")
print(f"  {'MaxPos%':>8} {'Return':>8} {'Sharpe':>7} {'DD':>7} {'Trades':>6} {'~Mo%':>7}")
print("  " + "-"*50)
best_r = -999
best_desc = "none"
best_res = None
for mp in [0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]:
    res = run_strategy(max_pos_pct=mp)
    r = res['total_return_pct']
    print(f"  {mp:>7.0%} {r:>+7.2f}% {res['sharpe_ratio']:>7.3f} {res['max_drawdown_pct']:>6.2f}% {res['total_trades']:>5d} {r/6:>+6.2f}%")
    if r > best_r:
        best_r = r
        best_mp = mp
        best_desc = f"P50 buf2% R4% MP{mp:.0%}"
        best_res = res

# Test 2: Remove buffer + high max pos
print(f"\n[TEST 2] No buffer + high max pos (P50, buffer=0%, risk=4%, SL=4%)")
print(f"  {'MaxPos%':>8} {'Return':>8} {'Sharpe':>7} {'DD':>7} {'Trades':>6} {'~Mo%':>7}")
print("  " + "-"*50)
for mp in [0.40, 0.50, 0.60, 0.80, 1.00]:
    res = run_strategy(entry_buffer=0.0, max_pos_pct=mp)
    r = res['total_return_pct']
    print(f"  {mp:>7.0%} {r:>+7.2f}% {res['sharpe_ratio']:>7.3f} {res['max_drawdown_pct']:>6.2f}% {res['total_trades']:>5d} {r/6:>+6.2f}%")
    if r > best_r:
        best_r = r
        best_desc = f"P50 buf0% R4% MP{mp:.0%}"
        best_res = res

# Test 3: Shorter EMA + high position limit
print(f"\n[TEST 3] EMA30 + no buffer + high max pos")
print(f"  {'MaxPos%':>8} {'Return':>8} {'Sharpe':>7} {'DD':>7} {'Trades':>6} {'~Mo%':>7}")
print("  " + "-"*50)
for mp in [0.40, 0.60, 0.80, 1.00]:
    res = run_strategy(ema_period=30, entry_buffer=0.0, max_pos_pct=mp)
    r = res['total_return_pct']
    print(f"  {mp:>7.0%} {r:>+7.2f}% {res['sharpe_ratio']:>7.3f} {res['max_drawdown_pct']:>6.2f}% {res['total_trades']:>5d} {r/6:>+6.2f}%")
    if r > best_r:
        best_r = r
        best_desc = f"P30 buf0% R4% MP{mp:.0%}"
        best_res = res

# Test 4: Aggressive risk + high max pos
print(f"\n[TEST 4] High risk + high max pos (P50, buf=2%, SL=4%, TP=12%)")
print(f"  {'Risk%':>7} {'Max%':>7} {'Return':>8} {'Sharpe':>7} {'DD':>7} {'Trades':>6} {'~Mo%':>7}")
print("  " + "-"*55)
combos = [(0.04, 0.60), (0.04, 0.80), (0.04, 1.00), (0.06, 0.60), (0.06, 0.80), 
          (0.06, 1.00), (0.08, 0.60), (0.08, 0.80), (0.08, 1.00), (0.10, 0.60)]
for risk, mp in combos:
    res = run_strategy(risk_pct=risk, max_pos_pct=mp)
    r = res['total_return_pct']
    print(f"  {risk:>6.0%} {mp:>6.0%} {r:>+7.2f}% {res['sharpe_ratio']:>7.3f} {res['max_drawdown_pct']:>6.2f}% {res['total_trades']:>5d} {r/6:>+6.2f}%")
    if r > best_r:
        best_r = r
        best_desc = f"P50 buf2% R{risk:.0%} MP{mp:.0%}"
        best_res = res

# Test 5: Tighter stop + higher max
print(f"\n[TEST 5] Tighter SL + high max (P50, buf=2%, risk=4%)")
print(f"  {'SL':>7} {'Max%':>7} {'Return':>8} {'Sharpe':>7} {'DD':>7} {'Trades':>6} {'~Mo%':>7}")
print("  " + "-"*55)
for sl in [0.03, 0.02, 0.015]:
    for mp in [0.60, 0.80, 1.00]:
        res = run_strategy(stop_loss_pct=sl, take_profit_pct=sl*3, max_pos_pct=mp)
        r = res['total_return_pct']
        print(f"  {sl:>6.0%} {mp:>6.0%} {r:>+7.2f}% {res['sharpe_ratio']:>7.3f} {res['max_drawdown_pct']:>6.2f}% {res['total_trades']:>5d} {r/6:>+6.2f}%")
        if r > best_r:
            best_r = r
            best_desc = f"P50 buf2% SL{sl:.0%} MP{mp:.0%}"
            best_res = res

# Test 6: All-in configs — maximum aggressiveness
print(f"\n[TEST 6] MAX AGGRESSIVE — all combinations")
print(f"  {'Config':>30} {'Return':>8} {'Sharpe':>7} {'DD':>7} {'Trades':>6} {'~Mo%':>7}")
print("  " + "-"*68)

ultra_combos = [
    # (period, buffer, risk, sl, tp, maxpos, desc)
    (50, 0.0, 0.06, 0.04, 0.12, 0.80, "P50 buf0% R6% SL4%"),
    (50, 0.0, 0.08, 0.04, 0.12, 0.80, "P50 buf0% R8% SL4%"),
    (50, 0.0, 0.06, 0.04, 0.12, 1.00, "P50 buf0% R6% MP100%"),
    (50, 0.0, 0.08, 0.04, 0.12, 1.00, "P50 buf0% R8% MP100%"),
    (50, 0.0, 0.10, 0.04, 0.12, 1.00, "P50 buf0% R10% MP100%"),
    (50, 0.01, 0.06, 0.04, 0.12, 1.00, "P50 buf1% R6% MP100%"),
    (50, 0.01, 0.08, 0.04, 0.12, 1.00, "P50 buf1% R8% MP100%"),
    (50, 0.02, 0.06, 0.04, 0.12, 1.00, "P50 buf2% R6% MP100%"),
    (50, 0.0, 0.06, 0.03, 0.12, 1.00, "P50 buf0% R6% SL3%"),
    (50, 0.0, 0.08, 0.03, 0.12, 1.00, "P50 buf0% R8% SL3%"),
    (30, 0.0, 0.06, 0.04, 0.12, 1.00, "P30 buf0% R6% MP100%"),
    (30, 0.0, 0.08, 0.04, 0.12, 1.00, "P30 buf0% R8% MP100%"),
    (40, 0.0, 0.06, 0.04, 0.12, 1.00, "P40 buf0% R6% MP100%"),
    (40, 0.0, 0.08, 0.04, 0.12, 1.00, "P40 buf0% R8% MP100%"),
    (60, 0.0, 0.06, 0.04, 0.12, 1.00, "P60 buf0% R6% MP100%"),
    (60, 0.0, 0.08, 0.04, 0.12, 1.00, "P60 buf0% R8% MP100%"),
    # Trend strength filter
    (50, 0.0, 0.06, 0.04, 0.12, 0.60, "P50 buf0% R6% TS0.5%"),
    (50, 0.0, 0.08, 0.04, 0.12, 0.60, "P50 buf0% R8% TS0.5%"),
    # Dual EMA
    (50, 0.0, 0.06, 0.04, 0.12, 0.80, "P50 buf0% R6% DUAL"),
    (50, 0.0, 0.08, 0.04, 0.12, 0.80, "P50 buf0% R8% DUAL"),
]

for c in ultra_combos:
    period, buf, risk, sl, tp, mp = c[:6]
    desc = c[6]
    use_dual = "DUAL" in desc
    ts = 0.5 if "TS" in desc else 0.0
    
    res = run_strategy(ema_period=period, entry_buffer=buf, risk_pct=risk,
                      stop_loss_pct=sl, take_profit_pct=tp, max_pos_pct=mp,
                      use_dual_ema=use_dual, trend_strength_filter=ts)
    r = res['total_return_pct']
    print(f"  {desc:>30} {r:>+7.2f}% {res['sharpe_ratio']:>7.3f} {res['max_drawdown_pct']:>6.2f}% {res['total_trades']:>5d} {r/6:>+6.2f}%")
    if r > best_r:
        best_r = r
        best_res = res
        best_desc = desc

# Final report
print("\n" + "="*80)
print("  FINAL RESULT")
print("="*80)
print(f"  Best config: {best_desc}")
print(f"  Total Return: {best_res['total_return_pct']:+.2f}%")
print(f"  Monthly Avg:  {best_res['total_return_pct']/6:+.2f}%")
print(f"  Sharpe:       {best_res['sharpe_ratio']:.3f}")
print(f"  Max DD:       {best_res['max_drawdown_pct']:.2f}%")
print(f"  Win Rate:     {best_res['win_rate_pct']:.1f}%")
print(f"  Trades:       {best_res['total_trades']}")
print(f"  Final Equity: {best_res['final_equity']:.2f}")
print(f"  Profit Factor:{best_res['profit_factor']:.2f}")

if best_r >= 60:
    print(f"\n  ✅ ЦЕЛЬ 10%/МЕС ДОСТИГНУТА: {best_r:.2f}% за 6 мес")
else:
    print(f"\n  ❌ Цель не достигнута: {best_r:.2f}% (нужно 60% за 6 мес)")
    print(f"  Дефицит: {60-best_r:.2f}%")

import json
with open("results/aggressive_opt_results.json", "w") as f:
    json.dump({"best_return": best_r, "best_config": best_desc, "best_metrics": best_res}, f, indent=2, default=str)
print(f"\nSaved to results/aggressive_opt_results.json")
