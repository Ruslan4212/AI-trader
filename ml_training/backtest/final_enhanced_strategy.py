#!/usr/bin/env python3
"""
Final Enhanced Intraday Strategy

Optimized parameters:
- Confidence threshold: 1.0%
- TP: 2.5%
- SL: 1.5%
- Trailing: 1.5%
- Leverage: 2.0x

Tested on bull/bear/sideways markets
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

# Optimized parameters
CONFIDENCE_THRESHOLD = 0.010  # 1.0%
TAKE_PROFIT = 0.025  # 2.5%
STOP_LOSS = 0.015    # 1.5%
TRAILING_LOCK = 0.015  # 1.5%
LEVERAGE = 2.0

# Strategy parameters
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
    high = df["high"]
    low = df["low"]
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


def test_period(period_name, start_str, end_str, stacked, feature_cols):
    """Test strategy on a specific period."""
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
    equity_curve = []
    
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
                    n_estimators=100,
                    learning_rate=0.05,
                    max_depth=5,
                    num_leaves=32,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=4,
                    verbose=-1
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
        
        # Select top K pairs
        selected = pred_df.sort_values("abs_prediction", ascending=False).head(TOP_K)
        
        for _, row in selected.iterrows():
            direction = 1 if row["prediction"] > 0 else -1
            entry_price = row["close"]
            entry_time = row["time"]
            
            pair_data = stacked[stacked["pair"] == row["pair"]]
            future_mask = pair_data["time"] > entry_time
            future_prices = pair_data.loc[future_mask, "close"].head(HORIZON * 3).values
            
            if len(future_prices) > 0:
                # Simulate trade
                entry = entry_price * (1 + direction * SLIPPAGE)
                locked_profit = False
                peak_pnl = 0.0
                exit_pnl = 0.0
                exit_reason = "timeout"
                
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
                        exit_reason = "trailing"
                        break
                    
                    if current_pnl >= TAKE_PROFIT:
                        exit_pnl = TAKE_PROFIT
                        exit_reason = "tp"
                        break
                    
                    if not locked_profit and current_pnl <= -STOP_LOSS:
                        exit_pnl = -STOP_LOSS
                        exit_reason = "sl"
                        break
                else:
                    exit_pnl = current_pnl
                
                final_pnl = exit_pnl * LEVERAGE - 2 * COMMISSION - 2 * SLIPPAGE
                
                trades.append({
                    "date": day,
                    "pair": row["pair"],
                    "direction": direction,
                    "pnl": final_pnl,
                    "exit_reason": exit_reason,
                    "confidence": row["abs_prediction"]
                })
                
                cash *= (1 + final_pnl / TOP_K)
                peak = max(peak, cash)
                dd = (peak - cash) / peak
                max_dd = max(max_dd, dd)
        
        equity_curve.append({"date": day, "equity": cash})
    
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
        winning = len(trades_df[trades_df["pnl"] > 0])
        win_rate = winning / len(trades_df) * 100
        avg_pnl = trades_df["pnl"].mean() * 100
        trades_per_day = len(trades_df) / num_days
        
        print(f"Total Trades: {len(trades_df)} ({trades_per_day:.2f}/day)")
        print(f"Win Rate: {win_rate:.1f}%")
        print(f"Avg PnL: {avg_pnl:+.4f}%")
        
        print("\nExit Reasons:")
        for reason, count in trades_df["exit_reason"].value_counts().items():
            pct = count / len(trades_df) * 100
            print(f"  {reason}: {count} ({pct:.1f}%)")
        
        # Monthly breakdown
        trades_df["month"] = trades_df["date"].dt.to_period("M")
        monthly = trades_df.groupby("month").agg({
            "pnl": ["count", "sum", "mean"]
        })
        monthly.columns = ["trades", "total_pnl", "avg_pnl"]
        monthly["total_pnl"] = monthly["total_pnl"] * 100 / TOP_K
        monthly["avg_pnl"] = monthly["avg_pnl"] * 100
        
        print("\nMonthly Breakdown:")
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
            "avg_pnl": avg_pnl
        }
    else:
        print("No trades generated!")
        return None


def main():
    print("="*80)
    print("FINAL ENHANCED INTRADAY STRATEGY")
    print("="*80)
    print(f"Confidence: {CONFIDENCE_THRESHOLD*100:.1f}%")
    print(f"TP: {TAKE_PROFIT*100:.1f}% | SL: {STOP_LOSS*100:.1f}% | Trailing: {TRAILING_LOCK*100:.1f}%")
    print(f"Leverage: {LEVERAGE}x")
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
        result = test_period(period_name, start_str, end_str, stacked, feature_cols)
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
    
    # Overall statistics
    if all_results:
        avg_monthly = np.mean([r["monthly_return"] for r in all_results])
        avg_win_rate = np.mean([r["win_rate"] for r in all_results])
        total_trades = sum([r["trades"] for r in all_results])
        
        print("\n" + "="*80)
        print("OVERALL STATISTICS")
        print("="*80)
        print(f"Average Monthly Return: {avg_monthly:+.2f}%")
        print(f"Average Win Rate: {avg_win_rate:.1f}%")
        print(f"Total Trades: {total_trades}")
        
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
