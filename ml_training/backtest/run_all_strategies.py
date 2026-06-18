import os, sys, numpy as np, pandas as pd
import warnings, importlib, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml

with open("configs/train_config.yaml") as f:
    config = yaml.safe_load(f)

os.makedirs("results", exist_ok=True)

print("=" * 80)
print("  AI QUANT PLATFORM — СТРЕСС-ТЕСТ ВСЕХ СТРАТЕГИЙ (MOEX REAL DATA)")
print("=" * 80)

# Load data
train_df = pd.read_parquet("data/raw/moex_2023_2025_full.parquet")
test_df = pd.read_parquet("data/raw/moex_2026_full.parquet")
print(f"\nTraining data: {len(train_df)} rows (2023-2025)")
print(f"Test data: {len(test_df)} rows (2026 YTD)")

results = {}

# Strategy 1: Trend Following
print("\n" + "-"*60)
print("STRATEGY 1: Trend Following (EMA crossover)")
print("-"*60)
from backtest.strategy_trend import TrendStrategy
engine = TrendStrategy(config)
res = engine.run(test_df)
results["trend_following"] = res
print(f"  Return: {res['total_return_pct']:+.2f}% | Sharpe: {res['sharpe_ratio']:.3f} | DD: {res['max_drawdown_pct']:.2f}% | Trades: {res['total_trades']}")
monthly_return = res['total_return_pct'] / 6  # Approx monthly from 6 months
print(f"  ~Monthly: {monthly_return:+.2f}% | Target: +10%/month | {'✅' if monthly_return >= 10 else '❌'}")

# Strategy 2: RSI + MACD
print("\n" + "-"*60)
print("STRATEGY 2: RSI + MACD Combo")
print("-"*60)
try:
    from backtest.strategy_rsi_macd import RSI_MACD_Strategy
    engine2 = RSI_MACD_Strategy(config)
    res2 = engine2.run(test_df)
    results["rsi_macd"] = res2
    print(f"  Return: {res2['total_return_pct']:+.2f}% | Sharpe: {res2['sharpe_ratio']:.3f} | DD: {res2['max_drawdown_pct']:.2f}% | Trades: {res2['total_trades']}")
    monthly_return2 = res2['total_return_pct'] / 6
    print(f"  ~Monthly: {monthly_return2:+.2f}% | Target: +10%/month | {'✅' if monthly_return2 >= 10 else '❌'}")
except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()

# Strategy 3: Short-biased
print("\n" + "-"*60)
print("STRATEGY 3: Short-biased (Bear market)")
print("-"*60)
try:
    from backtest.strategy_short import ShortBiasedStrategy
    engine3 = ShortBiasedStrategy(config)
    res3 = engine3.run(test_df)
    results["short_biased"] = res3
    print(f"  Return: {res3['total_return_pct']:+.2f}% | Sharpe: {res3['sharpe_ratio']:.3f} | DD: {res3['max_drawdown_pct']:.2f}% | Trades: {res3['total_trades']}")
    monthly_return3 = res3['total_return_pct'] / 6
    print(f"  ~Monthly: {monthly_return3:+.2f}% | Target: +10%/month | {'✅' if monthly_return3 >= 10 else '❌'}")
except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()

# Strategy 4: Momentum
print("\n" + "-"*60)
print("STRATEGY 4: Momentum Rotation")
print("-"*60)
try:
    from backtest.strategy_momentum import MomentumStrategy
    engine4 = MomentumStrategy(config)
    res4 = engine4.run(test_df)
    results["momentum"] = res4
    print(f"  Return: {res4['total_return_pct']:+.2f}% | Sharpe: {res4['sharpe_ratio']:.3f} | DD: {res4['max_drawdown_pct']:.2f}% | Trades: {res4['total_trades']}")
    monthly_return4 = res4['total_return_pct'] / 6
    print(f"  ~Monthly: {monthly_return4:+.2f}% | Target: +10%/month | {'✅' if monthly_return4 >= 10 else '❌'}")
except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()

# Strategy 5: ML with Optuna (LightGBM)
print("\n" + "-"*60)
print("STRATEGY 5: LightGBM + Optuna")
print("-"*60)
try:
    from backtest.strategy_ml_optuna import MLOptunaStrategy
    ml5 = MLOptunaStrategy(config)
    ml5.train(train_df)
    test_features, predictions = ml5.predict(test_df)
    
    # Backtest with buy/sell thresholds as percentiles
    buy_th = np.percentile(predictions, 70)
    sell_th = np.percentile(predictions, 30)
    
    engine5 = BacktestEngine(config)
    
    symbols = test_features["symbol"].unique()
    dates = sorted(test_features["time"].unique())
    
    for i, date in enumerate(dates):
        engine5.current_date = date
        day_data = test_df[test_df["time"] == date]
        if i > 0: engine5.daily_pnl = 0
        
        market_prices = {}
        for _, row in day_data.iterrows():
            market_prices[row["symbol"]] = float(row["close"])
        
        engine5.update_positions(market_prices)
        
        for symbol in symbols:
            mask = (test_features["symbol"] == symbol) & (test_features["time"] == date)
            idx = test_features[mask].index
            if len(idx) == 0: continue
            row_idx = list(test_features.index).index(idx[0])
            if row_idx >= len(predictions): continue
            
            pred = predictions[row_idx]
            price = market_prices.get(symbol)
            if price is None: continue
            
            if pred > buy_th and symbol not in engine5.positions:
                qty = engine5.calculate_position_size(symbol, price)
                if qty > 0:
                    engine5.execute_trade(symbol, "buy", qty, price, timestamp=date)
            elif pred < sell_th and symbol in engine5.positions:
                pos = engine5.positions[symbol]
                engine5.execute_trade(symbol, "sell", pos["quantity"], price, timestamp=date)
        
        engine5.equity_curve.append({
            "time": str(date.date()) if hasattr(date,'date') else str(date),
            "equity": round(engine5.equity, 2),
            "cash": round(engine5.cash, 2),
        })
    
    res5 = engine5._compute_metrics(engine5.equity_curve)
    results["ml_optuna"] = res5
    print(f"  Return: {res5['total_return_pct']:+.2f}% | Sharpe: {res5['sharpe_ratio']:.3f} | DD: {res5['max_drawdown_pct']:.2f}% | Trades: {res5['total_trades']}")
    monthly_return5 = res5['total_return_pct'] / 6
    print(f"  ~Monthly: {monthly_return5:+.2f}% | Target: +10%/month | {'✅' if monthly_return5 >= 10 else '❌'}")
except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()

# Strategy 6: XGBoost + Optuna
print("\n" + "-"*60)
print("STRATEGY 6: XGBoost + Optuna")
print("-"*60)
try:
    from backtest.strategy_xgb import XGBoostStrategy
    ml6 = XGBoostStrategy(config)
    ml6.train(train_df)
    test_features6, predictions6 = ml6.predict(test_df)
    
    # Backtest with buy/sell thresholds as percentiles
    buy_th6 = np.percentile(predictions6, 70)
    sell_th6 = np.percentile(predictions6, 30)
    
    engine6 = BacktestEngine(config)
    
    symbols6 = test_features6["symbol"].unique()
    dates6 = sorted(test_features6["time"].unique())
    
    for i, date in enumerate(dates6):
        engine6.current_date = date
        day_data = test_df[test_df["time"] == date]
        if i > 0: engine6.daily_pnl = 0
        
        market_prices = {}
        for _, row in day_data.iterrows():
            market_prices[row["symbol"]] = float(row["close"])
        
        engine6.update_positions(market_prices)
        
        for symbol in symbols6:
            mask = (test_features6["symbol"] == symbol) & (test_features6["time"] == date)
            idx = test_features6[mask].index
            if len(idx) == 0: continue
            row_idx = list(test_features6.index).index(idx[0])
            if row_idx >= len(predictions6): continue
            
            pred = predictions6[row_idx]
            price = market_prices.get(symbol)
            if price is None: continue
            
            if pred > buy_th6 and symbol not in engine6.positions:
                qty = engine6.calculate_position_size(symbol, price)
                if qty > 0:
                    engine6.execute_trade(symbol, "buy", qty, price, timestamp=date)
            elif pred < sell_th6 and symbol in engine6.positions:
                pos = engine6.positions[symbol]
                engine6.execute_trade(symbol, "sell", pos["quantity"], price, timestamp=date)
        
        engine6.equity_curve.append({
            "time": str(date.date()) if hasattr(date,'date') else str(date),
            "equity": round(engine6.equity, 2),
            "cash": round(engine6.cash, 2),
        })
    
    res6 = engine6._compute_metrics(engine6.equity_curve)
    results["xgb_optuna"] = res6
    print(f"  Return: {res6['total_return_pct']:+.2f}% | Sharpe: {res6['sharpe_ratio']:.3f} | DD: {res6['max_drawdown_pct']:.2f}% | Trades: {res6['total_trades']}")
    monthly_return6 = res6['total_return_pct'] / 6
    print(f"  ~Monthly: {monthly_return6:+.2f}% | Target: +10%/month | {'✅' if monthly_return6 >= 10 else '❌'}")
except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()

# Save all results
with open("results/all_strategies_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

# Summary table
print("\n" + "="*80)
print("  SUMMARY — СРАВНЕНИЕ ВСЕХ СТРАТЕГИЙ")
print("="*80)
print(f"  {'Strategy':<25} {'Return':>10} {'Sharpe':>8} {'MaxDD':>8} {'Trades':>7} {'~Mo.%':>8} {'Goal':>6}")
print("  " + "-"*72)

for name, res in sorted(results.items(), key=lambda x: x[1].get('total_return_pct', -999), reverse=True):
    r = res.get('total_return_pct', 0)
    s = res.get('sharpe_ratio', 0)
    dd = res.get('max_drawdown_pct', 0)
    t = res.get('total_trades', 0)
    mo = r / 6
    goal = "✅" if mo >= 10 else "❌"
    print(f"  {name:<25} {r:>+9.2f}% {s:>8.3f} {dd:>7.2f}% {t:>7d} {mo:>+7.2f}% {goal:>6}")

print("="*80)
print("\nResults saved to results/all_strategies_results.json")
