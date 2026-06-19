#!/usr/bin/env python3
"""
ULTIMATE ENHANCED STRATEGY
Optimized Risk Management + Dynamic Leverage

Key improvements:
1. Dynamic leverage based on confidence (1.5x - 5.0x)
2. Optimal position sizing
3. Better risk-adjusted returns
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

# Strategy parameters
CONFIDENCE_THRESHOLD = 0.010
TAKE_PROFIT = 0.025
STOP_LOSS = 0.015
TRAILING_LOCK = 0.015
HORIZON = 12
TOP_K = 3
TRAIN_WINDOW_DAYS = 60
RETRAIN_FREQ_DAYS = 7
MIN_TRAIN_ROWS = 5000
COMMISSION = 0.0005
SLIPPAGE = 0.0005

PRICE_COLS = ["open", "high", "low", "close", "volume"]

# Test periods
TEST_PERIODS = {
    "2024_Q4_Bull": ("2024-10-01", "2024-12-31"),
    "2025_H1_Sideways": ("2025-01-01", "2025-06-30"),
    "2026_YTD_Bear": ("2026-01-01", "2026-06-16"),
}


def get_pairs():
    files = sorted(DATA_DIR.glob("*_5m.csv"))
    return [f.stem.replace("_5m", "") for f in files]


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


def rsi(prices, window=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_pair_features(df):
    df = df.copy()
    df = df.set_index("time").sort_index()

    close = df["close"]
    volume = df["volume"]

    for w in [1, 3, 6, 12, 24, 48]:
        df[f"ret_{w}"] = close / close.shift(w) - 1

    df["rsi_14"] = rsi(close, 14)

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_48 = close.ewm(span=48, adjust=False).mean()
    df["close_ema_12"] = close / ema_12.replace(0, np.nan)
    df["ema_12_48"] = ema_12 / ema_48.replace(0, np.nan)

    log_ret = np.log(close / close.shift(1))
    df["vol_12"] = log_ret.rolling(12).std()
    df["vol_48"] = log_ret.rolling(48).std()

    vol_sma = volume.rolling(24).mean()
    df["volume_ratio"] = volume / vol_sma.replace(0, np.nan)

    df[f"target_{HORIZON}"] = close.shift(-HORIZON) / close - 1

    return df


def simulate_trade(entry_price, direction, future_prices):
    """Simulate trade and return raw PnL."""
    entry = entry_price * (1 + direction * SLIPPAGE)
    locked_profit = False
    peak_pnl = 0.0
    exit_pnl = 0.0
    
    for price in future_prices:
        if direction == 1:
            current_pnl = (price / entry - 1)
        else:
            current_pnl = (entry / price - 1)
        
        peak_pnl = max(peak_pnl, current_pnl)
        
        if not locked_profit and peak_pnl >= TRAILING_LOCK:
            locked_profit = True
        
        if locked_profit and current_pnl < TRAILING_LOCK:
            exit_pnl = TRAILING_LOCK
            break
        
        if current_pnl >= TAKE_PROFIT:
            exit_pnl = TAKE_PROFIT
            break
        
        if not locked_profit and current_pnl <= -STOP_LOSS:
            exit_pnl = -STOP_LOSS
            break
    else:
        exit_pnl = current_pnl
    
    final_pnl = exit_pnl - 2 * COMMISSION - 2 * SLIPPAGE
    return final_pnl


def get_dynamic_leverage(confidence):
    """Dynamic leverage based on confidence level."""
    if confidence >= 0.020:  # Very high confidence (>2%)
        return 4.0
    elif confidence >= 0.015:  # High confidence (1.5-2%)
        return 3.5
    elif confidence >= 0.012:  # Medium-high confidence (1.2-1.5%)
        return 3.0
    elif confidence >= 0.010:  # Medium confidence (1.0-1.2%)
        return 2.5
    else:  # Low confidence
        return 2.0


def test_period_ultimate(period_name, start_str, end_str, stacked, feature_cols):
    """Test ultimate strategy with dynamic leverage."""
    print(f"\n{'='*80}")
    print(f"Testing: {period_name}")
    print(f"{'='*80}")
    
    test_start = pd.Timestamp(start_str)
    test_end = pd.Timestamp(end_str + " 23:55")
    target_col = f"target_{HORIZON}"
    test_days = pd.date_range(test_start, test_end, freq="D")
    
    cash = 1.0
    peak = 1.0
    max_dd = 0.0
    trades = []
    
    model = None
    last_train_day = -RETRAIN_FREQ_DAYS
    
    for i, day in enumerate(test_days):
        if i % 30 == 0:
            print(f"  Day {i+1}/{len(test_days)}")
        
        # Retrain model
        if model is None or (i - last_train_day) >= RETRAIN_FREQ_DAYS:
            train_end = day - pd.Timedelta(days=1)
            train_start = train_end - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
            
            train_mask = (stacked["time"] >= train_start) & (stacked["time"] <= train_end)
            train_df = stacked.loc[train_mask].dropna(subset=feature_cols + [target_col])
            
            if len(train_df) >= MIN_TRAIN_ROWS:
                X_train = train_df[feature_cols].fillna(0).values
                y_train = train_df[target_col].astype(float).values
                
                model = LGBMRegressor(
                    n_estimators=100, learning_rate=0.05, max_depth=5,
                    num_leaves=32, subsample=0.8, colsample_bytree=0.8,
                    random_state=42, n_jobs=4, verbose=-1
                )
                model.fit(X_train, y_train)
                last_train_day = i
        
        if model is None:
            continue
        
        # Predict
        pred_mask = stacked["time"].dt.date == day.date()
        pred_df = stacked.loc[pred_mask].copy()
        if pred_df.empty:
            continue
        
        X_pred = pred_df[feature_cols].fillna(0).values
        predictions = model.predict(X_pred)
        
        pred_df["prediction"] = predictions
        pred_df["abs_prediction"] = np.abs(predictions)
        
        # Filter by confidence
        pred_df = pred_df[pred_df["abs_prediction"] >= CONFIDENCE_THRESHOLD]
        
        if len(pred_df) == 0:
            continue
        
        # Select top K
        selected = pred_df.sort_values("abs_prediction", ascending=False).head(TOP_K)
        
        for _, row in selected.iterrows():
            direction = 1 if row["prediction"] > 0 else -1
            entry_price = row["close"]
            entry_time = row["time"]
            confidence = row["abs_prediction"]
            
            pair_data = stacked[stacked["pair"] == row["pair"]]
            future_mask = pair_data["time"] > entry_time
            future_prices = pair_data.loc[future_mask, "close"].head(HORIZON * 3).values
            
            if len(future_prices) > 0:
                raw_pnl = simulate_trade(entry_price, direction, future_prices)
                
                # Dynamic leverage
                leverage = get_dynamic_leverage(confidence)
                
                # Position sizing: equal weight across TOP_K
                position_size = 1.0 / TOP_K
                
                # Apply leverage and position sizing
                final_pnl = raw_pnl * leverage * position_size
                
                trades.append({
                    "date": day,
                    "pair": row["pair"],
                    "direction": direction,
                    "raw_pnl": raw_pnl,
                    "leverage": leverage,
                    "final_pnl": final_pnl,
                    "confidence": confidence
                })
                
                cash *= (1 + final_pnl)
                peak = max(peak, cash)
                dd = (peak - cash) / peak
                max_dd = max(max_dd, dd)
    
    # Results
    total_return = (cash - 1) * 100
    num_days = (test_end - test_start).days
    monthly_return = total_return / (num_days / 30)
    
    trades_df = pd.DataFrame(trades)
    
    print(f"\n{'='*80}")
    print(f"RESULTS: {period_name}")
    print(f"{'='*80}")
    print(f"Total Return: {total_return:+.2f}%")
    print(f"Monthly Return: {monthly_return:+.2f}%")
    print(f"Max Drawdown: {max_dd*100:.2f}%")
    
    if len(trades_df) > 0:
        winning = len(trades_df[trades_df["final_pnl"] > 0])
        win_rate = winning / len(trades_df) * 100
        avg_pnl = trades_df["final_pnl"].mean() * 100
        trades_per_day = len(trades_df) / num_days
        
        # Leverage statistics
        avg_leverage = trades_df["leverage"].mean()
        max_leverage = trades_df["leverage"].max()
        min_leverage = trades_df["leverage"].min()
        
        print(f"Total Trades: {len(trades_df)} ({trades_per_day:.2f}/day)")
        print(f"Win Rate: {win_rate:.1f}%")
        print(f"Avg PnL: {avg_pnl:+.4f}%")
        print(f"\nLeverage Stats:")
        print(f"  Avg: {avg_leverage:.2f}x")
        print(f"  Min: {min_leverage:.2f}x")
        print(f"  Max: {max_leverage:.2f}x")
        
        # Confidence distribution
        print(f"\nConfidence Distribution:")
        conf_bins = [
            (0.010, 0.012, "1.0-1.2%"),
            (0.012, 0.015, "1.2-1.5%"),
            (0.015, 0.020, "1.5-2.0%"),
            (0.020, 1.0, "2.0%+")
        ]
        
        for low, high, label in conf_bins:
            count = len(trades_df[(trades_df["confidence"] >= low) & (trades_df["confidence"] < high)])
            pct = count / len(trades_df) * 100
            if count > 0:
                avg_ret = trades_df[(trades_df["confidence"] >= low) & (trades_df["confidence"] < high)]["final_pnl"].mean() * 100
                print(f"  {label}: {count} trades ({pct:.1f}%), avg PnL: {avg_ret:+.4f}%")
        
        # Monthly breakdown
        trades_df["month"] = trades_df["date"].dt.to_period("M")
        monthly = trades_df.groupby("month").agg({
            "final_pnl": ["count", "sum", "mean"]
        })
        monthly.columns = ["trades", "total_pnl", "avg_pnl"]
        monthly["total_pnl"] = monthly["total_pnl"] * 100
        
        print(f"\nMonthly Breakdown:")
        for month, row in monthly.iterrows():
            print(f"  {month}: {row['total_pnl']:+.2f}% ({int(row['trades'])} trades)")
        
        return {
            "period": period_name,
            "total_return": total_return,
            "monthly_return": monthly_return,
            "max_dd": max_dd * 100,
            "trades": len(trades_df),
            "trades_per_day": trades_per_day,
            "win_rate": win_rate,
            "avg_pnl": avg_pnl,
            "avg_leverage": avg_leverage
        }
    else:
        print("No trades generated!")
        return None


def main():
    print("="*80)
    print("ULTIMATE ENHANCED STRATEGY")
    print("Dynamic Leverage + Optimized Risk Management")
    print("="*80)
    print(f"\nParameters:")
    print(f"  Confidence Threshold: {CONFIDENCE_THRESHOLD*100:.1f}%")
    print(f"  TP: {TAKE_PROFIT*100:.1f}% | SL: {STOP_LOSS*100:.1f}% | Trailing: {TRAILING_LOCK*100:.1f}%")
    print(f"  Dynamic Leverage: 2.0x - 4.0x (based on confidence)")
    print("="*80)
    
    # Load data
    global_start = pd.Timestamp("2024-07-01")
    global_end = pd.Timestamp("2026-06-16 23:55")
    
    pairs = get_pairs()[:10]
    print(f"\nLoading data for {len(pairs)} pairs...")
    
    all_data = {}
    for pair in pairs:
        df = load_pair(pair, global_start, global_end)
        if df is not None:
            df = compute_pair_features(df)
            all_data[pair] = df
            print(f"  ✓ {pair}: {len(df)} rows")
    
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
    
    exclude = set(PRICE_COLS + ["time", "pair", f"target_{HORIZON}"])
    feature_cols = [c for c in stacked.columns if c not in exclude and pd.api.types.is_numeric_dtype(stacked[c])]
    
    print(f"\nFeatures: {len(feature_cols)}")
    
    # Test all periods
    all_results = []
    
    for period_name, (start_str, end_str) in TEST_PERIODS.items():
        result = test_period_ultimate(period_name, start_str, end_str, stacked, feature_cols)
        if result:
            all_results.append(result)
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY - ALL PERIODS")
    print("="*80)
    
    for result in all_results:
        print(f"\n{result['period']}:")
        print(f"  Return: {result['total_return']:+.2f}% ({result['monthly_return']:+.2f}%/month)")
        print(f"  Max DD: {result['max_dd']:.2f}%")
        print(f"  Trades: {result['trades']} ({result['trades_per_day']:.2f}/day)")
        print(f"  Win Rate: {result['win_rate']:.1f}%")
        print(f"  Avg Leverage: {result['avg_leverage']:.2f}x")
    
    # Overall statistics
    if all_results:
        avg_monthly = np.mean([r["monthly_return"] for r in all_results])
        avg_win_rate = np.mean([r["win_rate"] for r in all_results])
        avg_leverage = np.mean([r["avg_leverage"] for r in all_results])
        total_trades = sum([r["trades"] for r in all_results])
        
        print("\n" + "="*80)
        print("OVERALL STATISTICS")
        print("="*80)
        print(f"Average Monthly Return: {avg_monthly:+.2f}%")
        print(f"Average Win Rate: {avg_win_rate:.1f}%")
        print(f"Average Leverage: {avg_leverage:.2f}x")
        print(f"Total Trades: {total_trades}")
        
        # Comparison with previous strategy
        print("\n" + "="*80)
        print("COMPARISON WITH PREVIOUS STRATEGY")
        print("="*80)
        print(f"Previous (Fixed 2.0x): ~5.24%/month")
        print(f"Ultimate (Dynamic 2.0-4.0x): {avg_monthly:+.2f}%/month")
        print(f"Improvement: {avg_monthly - 5.24:+.2f}%/month")
        
        if avg_monthly >= 10:
            print("\n✓ TARGET ACHIEVED: 10%+ per month average")
        elif avg_monthly >= 5:
            print("\n⚠ PARTIAL TARGET: 5-10% per month average")
        else:
            print("\n✗ TARGET NOT MET: <5% per month average")
    
    print("\n" + "="*80)
    print("✓ Testing complete!")
    print("="*80)


if __name__ == "__main__":
    main()
