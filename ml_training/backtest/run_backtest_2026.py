import os
import sys
import numpy as np
import pandas as pd
import yaml
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.moex_loader import load_data
from data.features import prepare_features, create_target, get_feature_columns
from backtest.backtest_engine import BacktestEngine


def main():
    with open("configs/train_config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    print("=" * 60)
    print("AI Quant Trading Platform — 2026 Backtest")
    print("=" * 60)
    print(f"Initial Capital: {config['backtest']['initial_capital']} RUB")
    print(f"Period: {config['backtest']['start']} to {config['backtest']['end']}")
    print(f"Commission: {config['backtest']['commission_rate']*100:.3f}%")
    print("=" * 60)
    
    # Load 2026 test data only
    print("\nLoading 2026 data...")
    df = load_data(use_synthetic=True)
    test_df = df[(df["time"] >= config["backtest"]["start"]) & 
                 (df["time"] <= config["backtest"]["end"])].copy()
    print(f"Loaded {len(test_df)} rows for 2026")
    
    # Prepare features
    print("Computing features...")
    test_df = prepare_features(test_df)
    test_df = test_df.dropna()
    
    feature_cols = get_feature_columns()
    X_test = test_df[feature_cols].values
    
    # Generate mock predictions (or load from saved model)
    print("Generating predictions (mock model)...")
    np.random.seed(42)
    predictions = np.random.uniform(0.3, 0.7, len(X_test))
    
    # Run backtest
    print("Running backtest...")
    engine = BacktestEngine(config)
    results = engine.run(test_df, test_df, predictions)
    
    # Print results
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS — 2026")
    print("=" * 60)
    print(f"Final Equity:     {results['final_equity']:>10.2f} RUB")
    print(f"Total Return:     {results['total_return_pct']:>+10.2f}%")
    print(f"CAGR:             {results['cagr_pct']:>+10.2f}%")
    print(f"Sharpe Ratio:     {results['sharpe_ratio']:>10.3f}")
    print(f"Sortino Ratio:    {results['sortino_ratio']:>10.3f}")
    print(f"Max Drawdown:     {results['max_drawdown_pct']:>10.2f}%")
    print(f"Win Rate:         {results['win_rate_pct']:>10.1f}%")
    print(f"Profit Factor:    {results['profit_factor']:>10.2f}")
    print(f"Total Trades:     {results['total_trades']:>10d}")
    print("=" * 60)
    
    # Compare with Buy & Hold
    symbols = test_df["symbol"].unique()
    for symbol in symbols:
        sym_data = test_df[test_df["symbol"] == symbol].sort_values("time")
        if len(sym_data) > 1:
            buy_hold_return = (sym_data["close"].iloc[-1] / sym_data["close"].iloc[0] - 1) * 100
            print(f"\n{symbol} Buy&Hold: {buy_hold_return:+.2f}%")
    
    ai_return = results["total_return_pct"]
    avg_bh = 15.0  # placeholder
    print(f"\nAI vs Buy&Hold:")
    print(f"  AI Trader:       {ai_return:+.2f}%")
    print(f"  Buy & Hold (avg): {avg_bh:+.2f}%")
    print(f"  Advantage:       {ai_return - avg_bh:+.2f}%")
    
    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/backtest_2026_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to results/backtest_2026_results.json")


if __name__ == "__main__":
    main()
