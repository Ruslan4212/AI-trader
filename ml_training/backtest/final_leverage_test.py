#!/usr/bin/env python3
"""
Final Leverage Test - Based on Top Signals
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

HORIZON = 24
TRAIN_WINDOW_DAYS = 60
PRICE_COLS = ["open", "high", "low", "close", "volume"]


def compute_features(df):
    df = df.copy()
    df = df.set_index("time").sort_index()
    
    close = df["close"]
    
    for w in [1, 3, 6, 12, 24, 48]:
        df[f"ret_{w}"] = close / close.shift(w) - 1
    
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))
    
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema_12 - ema_26
    
    log_ret = np.log(close / close.shift(1))
    df["vol_12"] = log_ret.rolling(12).std()
    
    df[f"target_trend_{HORIZON}"] = close.shift(-HORIZON) / close - 1
    df[f"target_mr_{HORIZON}"] = -(close.shift(-HORIZON) / close - 1)
    
    return df


def load_pair(pair, start, end):
    path = DATA_DIR / f"{pair.lower()}_5m.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["time"])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values("time").reset_index(drop=True)
    df = df[(df["time"] >= start) & (df["time"] <= end)].copy()
    if len(df) < 1000:
        return None
    return df


def main():
    print("=" * 80)
    print("FINAL LEVERAGE TEST - TOP SIGNALS")
    print("2026 Bear Market (Jan-Jun)")
    print("=" * 80)
    
    pairs = ["btcusdt", "ethusdt"]
    test_start = pd.Timestamp("2026-01-01")
    test_end = pd.Timestamp("2026-06-16")
    global_start = pd.Timestamp("2025-01-01")
    
    # Load and prepare data
    print("\n📊 Loading data...")
    all_data = {}
    for pair in pairs:
        df = load_pair(pair, global_start, test_end)
        if df is not None:
            df = compute_features(df)
            all_data[pair] = df
            print(f"  ✓ {pair}: {len(df):,} rows")
    
    common_times = all_data[pairs[0]].index
    for df in all_data.values():
        common_times = common_times.intersection(df.index)
    common_times = pd.DatetimeIndex(sorted(common_times))
    
    stacked_rows = []
    for pair, df in all_data.items():
        df = df.reindex(common_times)
        df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
        df = df.dropna(subset=PRICE_COLS)
        df["pair"] = pair
        stacked_rows.append(df)
    
    stacked = pd.concat(stacked_rows, ignore_index=False)
    stacked = stacked.reset_index().rename(columns={"index": "time"})
    
    exclude = set(PRICE_COLS + ["time", "pair"] + 
                  [f"target_trend_{HORIZON}", f"target_mr_{HORIZON}"])
    feature_cols = [c for c in stacked.columns if c not in exclude and pd.api.types.is_numeric_dtype(stacked[c])]
    
    from lightgbm import LGBMRegressor
    
    # Train models
    print("\n🤖 Training models...")
    train_end = test_start - pd.Timedelta(days=1)
    train_start = train_end - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
    
    train_mask = (stacked["time"] >= train_start) & (stacked["time"] <= train_end)
    train_df = stacked.loc[train_mask].dropna(subset=feature_cols + [f"target_trend_{HORIZON}", f"target_mr_{HORIZON}"])
    
    X_train = train_df[feature_cols].fillna(0).values
    y_trend = train_df[f"target_trend_{HORIZON}"].astype(float).values
    y_mr = train_df[f"target_mr_{HORIZON}"].astype(float).values
    
    model_trend = LGBMRegressor(
        n_estimators=50, learning_rate=0.1, max_depth=4,
        num_leaves=16, verbose=-1, n_jobs=4
    )
    model_trend.fit(X_train, y_trend)
    
    model_mr = LGBMRegressor(
        n_estimators=50, learning_rate=0.1, max_depth=4,
        num_leaves=16, verbose=-1, n_jobs=4
    )
    model_mr.fit(X_train, y_mr)
    
    print("✓ Models trained")
    
    # Test period
    test_mask = (stacked["time"] >= test_start) & (stacked["time"] <= test_end)
    test_df = stacked.loc[test_mask].dropna(subset=feature_cols + [f"target_trend_{HORIZON}", f"target_mr_{HORIZON}"]).copy()
    
    print(f"\n📈 Testing on {len(test_df):,} rows...")
    
    X_test = test_df[feature_cols].fillna(0).values
    pred_trend = model_trend.predict(X_test)
    pred_mr = model_mr.predict(X_test)
    
    test_df["pred_trend"] = pred_trend
    test_df["pred_mr"] = pred_mr
    test_df["abs_pred_trend"] = np.abs(pred_trend)
    test_df["abs_pred_mr"] = np.abs(pred_mr)
    
    # Select top signals per day
    print("\n🎯 Selecting top signals...")
    test_df["date"] = test_df["time"].dt.date
    
    daily_trades = []
    
    for date, group in test_df.groupby("date"):
        # Select top 3 trend signals
        top_trend = group.nlargest(3, "abs_pred_trend")
        for _, row in top_trend.iterrows():
            direction = 1 if row["pred_trend"] > 0 else -1
            actual_ret = row[f"target_trend_{HORIZON}"] * direction
            daily_trades.append({
                "date": date,
                "type": "trend",
                "direction": direction,
                "confidence": row["abs_pred_trend"],
                "actual_return": actual_ret
            })
        
        # Select top 3 MR signals
        top_mr = group.nlargest(3, "abs_pred_mr")
        for _, row in top_mr.iterrows():
            direction = -1 if row["pred_mr"] > 0 else 1
            actual_ret = row[f"target_mr_{HORIZON}"] * direction
            daily_trades.append({
                "date": date,
                "type": "mr",
                "direction": direction,
                "confidence": row["abs_pred_mr"],
                "actual_return": actual_ret
            })
    
    trades_df = pd.DataFrame(daily_trades)
    print(f"✓ Generated {len(trades_df)} trades")
    
    # Analyze trade quality
    winning = len(trades_df[trades_df["actual_return"] > 0])
    win_rate = winning / len(trades_df) * 100
    avg_return = trades_df["actual_return"].mean() * 100
    
    print(f"\n📊 Trade Statistics:")
    print(f"  Total trades: {len(trades_df)}")
    print(f"  Winning trades: {winning} ({win_rate:.1f}%)")
    print(f"  Average return: {avg_return:+.4f}%")
    
    # Test different leverages
    leverage_levels = [1.0, 1.5, 2.0, 2.5, 3.0]
    
    print("\n" + "=" * 80)
    print("LEVERAGE TEST RESULTS")
    print("=" * 80)
    
    results = []
    
    for leverage in leverage_levels:
        # Simulate equity curve
        equity = 1.0
        peak = 1.0
        max_dd = 0.0
        equity_curve = [1.0]
        
        # Group trades by date
        for date, day_trades in trades_df.groupby("date"):
            day_return = 0.0
            
            for _, trade in day_trades.iterrows():
                ret = trade["actual_return"]
                
                # Apply TP/SL
                if ret >= 0.03:  # TP 3%
                    ret = 0.03
                elif ret <= -0.02:  # SL 2%
                    ret = -0.02
                
                # Apply leverage
                ret = ret * leverage
                
                # Apply commission
                ret = ret - 0.004
                
                day_return += ret / len(day_trades)
            
            equity *= (1 + day_return)
            equity_curve.append(equity)
            peak = max(peak, equity)
            dd = (peak - equity) / peak
            max_dd = max(max_dd, dd)
        
        total_return = (equity - 1) * 100
        
        # Calculate Sharpe
        returns = np.diff(equity_curve) / equity_curve[:-1]
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
        
        results.append({
            "leverage": leverage,
            "final_equity": equity,
            "total_return": total_return,
            "max_dd": max_dd * 100,
            "sharpe": sharpe
        })
        
        print(f"\n{'─' * 80}")
        print(f"LEVERAGE: {leverage}x")
        print(f"{'─' * 80}")
        print(f"  Final Equity:      ${equity:>12,.4f}")
        print(f"  Total Return:      {total_return:>+11.2f}%")
        print(f"  Max Drawdown:      {max_dd*100:>11.2f}%")
        print(f"  Sharpe Ratio:      {sharpe:>11.2f}")
    
    # Summary table
    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Leverage':<10} {'Return':<15} {'Max DD':<12} {'Sharpe':<10} {'Final Equity':<15}")
    print("-" * 80)
    
    for r in results:
        print(f"{r['leverage']:<10.1f}x {r['total_return']:<+14.2f}% {r['max_dd']:<11.2f}% {r['sharpe']:<10.2f} ${r['final_equity']:<14,.4f}")
    
    # Recommendations
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)
    
    # Best risk-adjusted
    best_sharpe = max(results, key=lambda x: x["sharpe"])
    print(f"\n🏆 Best Risk-Adjusted (Sharpe): {best_sharpe['leverage']}x leverage")
    print(f"   Return: {best_sharpe['total_return']:+.2f}%, Max DD: {best_sharpe['max_dd']:.2f}%, Sharpe: {best_sharpe['sharpe']:.2f}")
    
    # Best absolute return
    best_return = max(results, key=lambda x: x["total_return"])
    print(f"\n💰 Best Absolute Return: {best_return['leverage']}x leverage")
    print(f"   Return: {best_return['total_return']:+.2f}%, Max DD: {best_return['max_dd']:.2f}%")
    
    # Conservative (max DD < 30%)
    conservative = [r for r in results if r["max_dd"] < 30]
    if conservative:
        best_conservative = max(conservative, key=lambda x: x["total_return"])
        print(f"\n🛡️  Conservative (Max DD < 30%): {best_conservative['leverage']}x leverage")
        print(f"   Return: {best_conservative['total_return']:+.2f}%, Max DD: {best_conservative['max_dd']:.2f}%")
    else:
        print(f"\n⚠️  No leverage level meets conservative criteria (Max DD < 30%)")
        print(f"   Consider lower leverage or improved strategy")
    
    # Analysis
    print("\n" + "=" * 80)
    print("ANALYSIS")
    print("=" * 80)
    
    print(f"\n📊 Signal Quality:")
    print(f"   Win Rate: {win_rate:.1f}%")
    print(f"   Avg Return per Trade: {avg_return:+.4f}%")
    
    if win_rate > 55:
        print(f"\n✓ Strategy shows edge (win rate > 55%)")
    else:
        print(f"\n⚠ Strategy edge is weak (win rate < 55%)")
        print(f"   Consider:")
        print(f"   - Improving feature engineering")
        print(f"   - Using ensemble of models")
        print(f"   - Adding regime detection")
        print(f"   - Optimizing entry/exit rules")
    
    print("\n" + "=" * 80)
    print("✓ Test complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
