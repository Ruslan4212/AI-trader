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

print("=" * 80)
print("  BEST STRATEGY — FINAL BACKTEST 2026 (MOEX REAL DATA)")
print("=" * 80)
print(f"  Strategy: EMA50, buffer=2%, risk=4%, SL=3%, TP=12%, max_pos=100%")
print(f"  Initial Capital: {20000:,.2f} RUB")
print(f"  Period: {dates[0].date()} to {dates[-1].date()}")
print(f"  Symbols: {', '.join(symbols)}")
print("=" * 80)

class AggressiveEngine(BacktestEngineV2):
    def calculate_position_size(self, symbol, price, side):
        risk_amount = self.equity * 0.04
        stop_distance = price * 0.03
        risk_based_qty = max(1, int(risk_amount / max(stop_distance, 1)))
        max_qty = int(self.equity * 1.00 / price)  # 100% max position
        return min(risk_based_qty, max_qty)

engine = AggressiveEngine(config)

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
        if pidx < 50: continue
        
        closes = hist["close"].values[:pidx+1].astype(float)
        ema50 = pd.Series(closes).ewm(span=50).mean().iloc[-1]
        
        in_pos = symbol in engine.positions
        pos_type = engine.positions[symbol].type if in_pos else None
        
        # LONG: price > EMA50 * 1.02
        if price > ema50 * 1.02 and (not in_pos or pos_type != "long"):
            if in_pos:
                engine.execute_trade(symbol, "buy", engine.positions[symbol].quantity, price, timestamp=date)
            qty = engine.calculate_position_size(symbol, price, "buy")
            if qty > 0:
                engine.execute_trade(symbol, "buy", qty, price, timestamp=date)
                if symbol in engine.positions:
                    engine.positions[symbol].stop_loss = price * 0.97
                    engine.positions[symbol].take_profit = price * 1.12
        
        # SHORT: price < EMA50 * 0.98
        elif price < ema50 * 0.98 and (not in_pos or pos_type != "short"):
            if in_pos:
                engine.execute_trade(symbol, "sell", engine.positions[symbol].quantity, price, timestamp=date)
            qty = engine.calculate_position_size(symbol, price, "sell")
            if qty > 0:
                engine.execute_trade(symbol, "sell", qty, price, timestamp=date)
                if symbol in engine.positions:
                    engine.positions[symbol].stop_loss = price * 1.03
                    engine.positions[symbol].take_profit = price * 0.88
    
    engine.equity_curve.append({
        "time": str(date.date()),
        "equity": round(engine.equity, 2),
        "cash": round(engine.cash, 2),
    })

res = engine._compute_metrics(engine.equity_curve)

print(f"\n{'='*80}")
print(f"  ИТОГОВЫЕ МЕТРИКИ")
print(f"{'='*80}")
print(f"  Стартовый капитал:     {20000:>10.2f} RUB")
print(f"  Финальный капитал:     {res['final_equity']:>10.2f} RUB")
print(f"  Общая доходность:     {res['total_return_pct']:>+10.2f}%")
print(f"  Средняя месячная:     {res['total_return_pct']/6:>+10.2f}%")
print(f"  CAGR:                 {res['cagr_pct']:>+10.2f}%")
print(f"  Sharpe Ratio:         {res['sharpe_ratio']:>10.3f}")
print(f"  Sortino Ratio:        {res['sortino_ratio']:>10.3f}")
print(f"  Максимальная просадка:{res['max_drawdown_pct']:>10.2f}%")
print(f"  Win Rate:             {res['win_rate_pct']:>10.1f}%")
print(f"  Profit Factor:        {res['profit_factor']:>10.2f}")
print(f"  Всего сделок:         {res['total_trades']:>10d}")
print(f"{'='*80}")

# Monthly P&L table
print(f"\n{'='*110}")
print(f"  ПОМЕСЯЧНАЯ ТАБЛИЦА P&L")
print(f"{'='*110}")
print(f"  {'Месяц':<10} {'Старт':>10} {'Финиш':>10} {'Итог':>10} {'Дох%':>8} {'Сделки':>7} {'Доход':>10} {'Убыток':>10} {'Просадка':>9}")
print(f"  {'-'*86}")

eq_curve = res.get("equity_curve", [])
month_names = ["Январь","Февраль","Март","Апрель","Май","Июнь"]

monthly_data = {}
for point in eq_curve:
    dt = pd.to_datetime(point["time"])
    m = dt.month
    if m not in monthly_data:
        monthly_data[m] = {"first": point["equity"], "last": point["equity"], 
                          "name": month_names[m-1], "equities": []}
    monthly_data[m]["last"] = point["equity"]
    monthly_data[m]["equities"].append(point["equity"])

prev_month_end = 20000
for m in sorted(monthly_data.keys()):
    md = monthly_data[m]
    net = md["last"] - md["first"]
    ret_pct = (md["last"] / md["first"] - 1) * 100
    
    month_trades = [t for t in engine.trades if hasattr(t, 'timestamp') and 
                    pd.to_datetime(t.timestamp).month == m]
    n_trades = len(month_trades)
    gross_profit = sum(max(0, getattr(t, 'pnl', 0)) for t in month_trades)
    gross_loss = sum(abs(min(0, getattr(t, 'pnl', 0))) for t in month_trades)
    
    equities = md["equities"]
    if len(equities) > 1:
        peak = np.maximum.accumulate(equities)
        dd = ((np.array(equities) - peak) / peak).min() * 100
    else:
        dd = 0
    
    print(f"  {md['name']:<10} {md['first']:>10.2f} {md['last']:>10.2f} {net:>+10.2f} "
          f"{ret_pct:>+7.2f}% {n_trades:>7d} {gross_profit:>10.2f} {gross_loss:>10.2f} {dd:>8.2f}%")
    prev_month_end = md["last"]

print(f"  {'-'*86}")
print(f"  {'ИТОГО':<10} {20000:>10.2f} {res['final_equity']:>10.2f} {res['final_equity']-20000:>+10.2f} "
      f"{res['total_return_pct']:>+7.2f}% {res['total_trades']:>7d} {'—':>10} {'—':>10} {res['max_drawdown_pct']:>8.2f}%")

# AI vs Buy & Hold
print(f"\n{'='*70}")
print(f"  AI TRADER vs BUY & HOLD")
print(f"{'='*70}")
print(f"  {'Инструмент':<10} {'Buy&Hold':>10} {'AI Trader':>10} {'Разница':>10}")
print(f"  {'-'*42}")

bh_returns = []
for symbol in symbols:
    sd = test_df[test_df["symbol"] == symbol].sort_values("time")
    if len(sd) > 1:
        bh = (float(sd["close"].iloc[-1]) / float(sd["close"].iloc[0]) - 1) * 100
        bh_returns.append(bh)
        ai_r = res['total_return_pct']
        print(f"  {symbol:<10} {bh:>+10.2f}% {ai_r:>+10.2f}% {ai_r - bh:>+10.2f}%")

avg_bh = np.mean(bh_returns)
ai_r = res['total_return_pct']
print(f"  {'-'*42}")
print(f"  {'СРЕДНЕЕ':<10} {avg_bh:>+10.2f}% {ai_r:>+10.2f}% {ai_r - avg_bh:>+10.2f}%")
print(f"{'='*70}")

# Goal check
target_6mo = 60  # 10%/month * 6
actual = res['total_return_pct']
if actual >= target_6mo:
    print(f"\n  ✅ ЦЕЛЬ 10%/МЕС ДОСТИГНУТА: {actual:.2f}% за 6 мес ({actual/6:.2f}%/мес)")
    print(f"  ✅ Превышение: {actual - target_6mo:.2f}%")
else:
    print(f"\n  ❌ Цель не достигнута: {actual:.2f}% (нужно {target_6mo}%)")

# Save
with open("results/final_best_result.json", "w") as f:
    json.dump(res, f, indent=2, default=str)
