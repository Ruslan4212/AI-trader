#!/usr/bin/env python3
"""
Realistic Leverage Test - Fixed Logic
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

HORIZON = 24
TOP_K = 3
STOP_LOSS = 0.02  # 2% stop loss
TAKE_PROFIT_TREND = 0.03
TAKE_PROFIT_SIDEWAYS = 0.02
COMMISSION = 0.001
SLIPPAGE = 0.001

TRAIN_WINDOW_DAYS = 60
MIN_TRAIN_ROWS = 3000

PRICE_COLS = ["open", "high", "low", "close", "volume"]


def compute_features(df):
    df = df.copy()
    df = df.set_index("time").sort_index()
    
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    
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
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    
    sma = close.rolling(20).mean()
    std = close.rolling(20).std()
    upper = sma + 2 * std
    lower = sma - 2 * std
    df["bb_width"] = (upper - lower) / sma.replace(0, np.nan)
    df["bb_pct_b"] = (close - lower) / (upper - lower).replace(0, np.nan)
    
    log_ret = np.log(close / close.shift(1))
    df["vol_12"] = log_ret.rolling(12).std()
    df["vol_48"] = log_ret.rolling(48).std()
    
    df["range_24"] = (high.rolling(24).max() - low.rolling(24).min()) / close.replace(0, np.nan)
    
    vol_mean = volume.rolling(24).mean()
    df["volume_ratio"] = volume / vol_mean.replace(0, np.nan)
    
    df["ema_12_48"] = close.ewm(span=12, adjust=False).mean() / close.ewm(span=48, adjust=False).mean().replace(0, np.nan)
    
    # Actual future returns for validation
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


def simulate_trade(entry_price, direction, future_prices, tp, sl):
    """Simulate a trade with TP/SL using future price series."""
    exit_price = None
    exit_reason = "timeout"
    
    for i, price in enumerate(future_prices):
        # Check stop loss
        if direction == 1:  # Long
            if price <= entry_price * (1 - sl):
                exit_price = entry_price * (1 - sl)
                exit_reason = "stop_loss"
                break
            if price >= entry_price * (1 + tp):
                exit_price = entry_price * (1 + tp)
                exit_reason = "take_profit"
                break
        else:  # Short
            if price >= entry_price * (1 + sl):
                exit_price = entry_price * (1 + sl)
                exit_reason = "stop_loss"
                break
            if price <= entry_price * (1 - tp):
                exit_price = entry_price * (1 - tp)
                exit_reason = "take_profit"
                break
    
    if exit_price is None:
        # Exit at last price
        exit_price = future_prices[-1] if len(future_prices) > 0 else entry_price
        exit_reason = "timeout"
    
    # Calculate return
    if direction == 1:
        ret = (exit_price / entry_price - 1)
    else:
        ret = (entry_price / exit_price - 1)
    
    # Apply commission and slippage
    ret = ret - 2 * COMMISSION - 2 * SLIPPAGE
    
    return ret, exit_reason


def main():
    print("=" * 80)
    print("UNIVERSAL ENSEMBLE STRATEGY - REALISTIC LEVERAGE TEST")
    print("2026 Bear Market (Jan 1 - Jun 16)")
    print("=" * 80)
    
    pairs = ["btcusdt", "ethusdt", "solusdt"]
    test_start = pd.Timestamp("2026-01-01")
    test_end = pd.Timestamp("2026-06-16 23:55")
    global_start = pd.Timestamp("2024-01-01")
    
    # Load data
    print("\n📊 Loading data...")
    all_data = {}
    for pair in pairs:
        df = load_pair(pair, global_start, test_end)
        if df is not None:
            df = compute_features(df)
            all_data[pair] = df
            print(f"  ✓ {pair}: {len(df):,} rows")
    
    if not all_data:
        print("❌ No data loaded!")
        return
    
    # Common time grid
    common_times = all_data[pairs[0]].index
    for df in all_data.values():
        common_times = common_times.intersection(df.index)
    common_times = pd.DatetimeIndex(sorted(common_times))
    
    # Stack data
    stacked_rows = []
    for pair, df in all_data.items():
        df = df.reindex(common_times)
        df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
        df = df.dropna(subset=PRICE_COLS)
        df["pair"] = pair
        stacked_rows.append(df)
    
    stacked = pd.concat(stacked_rows, ignore_index=False)
    stacked = stacked.reset_index().rename(columns={"index": "time"})
    stacked["pair"] = stacked["pair"].astype("category")
    
    exclude = set(PRICE_COLS + ["time", "pair"] + 
                  [f"target_trend_{HORIZON}", f"target_mr_{HORIZON}"])
    feature_cols = [c for c in stacked.columns if c not in exclude and pd.api.types.is_numeric_dtype(stacked[c])]
    
    from lightgbm import LGBMRegressor
    
    test_days = pd.date_range(test_start, test_end, freq="D")
    
    # Train models
    print("\n🤖 Training models...")
    train_end = test_start - pd.Timedelta(days=1)
    train_start = train_end - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
    
    train_mask = (stacked["time"] >= train_start) & (stacked["time"] <= train_end)
    train_df = stacked.loc[train_mask].dropna(subset=feature_cols + [f"target_trend_{HORIZON}", f"target_mr_{HORIZON}"])
    
    if len(train_df) < MIN_TRAIN_ROWS:
        print(f"❌ Not enough training data: {len(train_df)} < {MIN_TRAIN_ROWS}")
        return
    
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
    
    # Collect trades with realistic simulation
    print("\n📈 Simulating trades...")
    trades = []
    
    for i, day in enumerate(test_days):
        if i % 30 == 0:
            print(f"  Day {i+1}/{len(test_days)}")
        
        pred_mask = stacked["time"].dt.date == day.date()
        pred_df = stacked.loc[pred_mask].copy()
        if pred_df.empty:
            continue
        
        X_pred = pred_df[feature_cols].fillna(0).values
        pred_trend = model_trend.predict(X_pred)
        pred_mr = model_mr.predict(X_pred)
        
        pred_df["pred_trend"] = pred_trend
        pred_df["pred_mr"] = pred_mr
        
        vol = pred_df["vol_12"].mean()
        regime = "sideways" if vol < 0.02 else "trending"
        
        if regime == "trending":
            pred_df["abs_pred"] = pred_df["pred_trend"].abs()
            selected = pred_df.sort_values("abs_pred", ascending=False).head(TOP_K)
            selected = selected[selected["abs_pred"] >= 0.005]
            
            for _, row in selected.iterrows():
                direction = 1 if row["pred_trend"] > 0 else -1
                entry_price = row["close"]
                
                # Get future prices for this pair
                pair_data = stacked[stacked["pair"] == row["pair"]]
                future_mask = pair_data["time"] > row["time"]
                future_prices = pair_data.loc[future_mask, "close"].head(HORIZON * 2).values
                
                if len(future_prices) > 0:
                    ret, exit_reason = simulate_trade(
                        entry_price, direction, future_prices,
                        TAKE_PROFIT_TREND, STOP_LOSS
                    )
                    trades.append({
                        "date": day,
                        "pair": row["pair"],
                        "direction": direction,
                        "ret": ret,
                        "exit_reason": exit_reason,
                        "regime": regime
                    })
        
        else:
            pred_df["abs_pred"] = pred_df["pred_mr"].abs()
            selected = pred_df.sort_values("abs_pred", ascending=False).head(TOP_K)
            selected = selected[selected["abs_pred"] >= 0.003]
            
            for _, row in selected.iterrows():
                direction = -1 if row["pred_mr"] > 0 else 1
                entry_price = row["close"]
                
                pair_data = stacked[stacked["pair"] == row["pair"]]
                future_mask = pair_data["time"] > row["time"]
                future_prices = pair_data.loc[future_mask, "close"].head(HORIZON * 2).values
                
                if len(future_prices) > 0:
                    ret, exit_reason = simulate_trade(
                        entry_price, direction, future_prices,
                        TAKE_PROFIT_SIDEWAYS, STOP_LOSS
                    )
                    trades.append({
                        "date": day,
                        "pair": row["pair"],
                        "direction": direction,
                        "ret": ret,
                        "exit_reason": exit_reason,
                        "regime": regime
                    })
    
    print(f"✓ Collected {len(trades)} trades")
    
    # Analyze trades
    trades_df = pd.DataFrame(trades)
    if len(trades_df) == 0:
        print("❌ No trades generated!")
        return
    
    winning_trades = len(trades_df[trades_df["ret"] > 0])
    losing_trades = len(trades_df[trades_df["ret"] < 0])
    win_rate = winning_trades / len(trades_df) * 100
    
    print(f"\n📊 Trade Statistics:")
    print(f"  Winning trades: {winning_trades} ({win_rate:.1f}%)")
    print(f"  Losing trades:  {losing_trades} ({100-win_rate:.1f}%)")
    print(f"  Avg win:  {trades_df[trades_df['ret'] > 0]['ret'].mean()*100:.2f}%")
    print(f"  Avg loss: {trades_df[trades_df['ret'] < 0]['ret'].mean()*100:.2f}%")
    
    # Test different leverages
    leverage_levels = [1.0, 1.5, 2.0, 2.5, 3.0]
    
    print("\n" + "=" * 80)
    print("RESULTS BY LEVERAGE")
    print("=" * 80)
    
    results = []
    
    for leverage in leverage_levels:
        equity = 1.0
        peak = 1.0
        max_dd = 0.0
        equity_curve = [1.0]
        
        for _, trade in trades_df.iterrows():
            ret_leveraged = trade["ret"] * leverage
            equity *= (1 + ret_leveraged / TOP_K)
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
    
    print("\n" + "=" * 80)
    print("✓ Analysis complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
