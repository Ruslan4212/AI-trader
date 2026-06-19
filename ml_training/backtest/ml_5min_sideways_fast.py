#!/usr/bin/env python3
"""
Sideways/Flat market ML strategy - FAST VERSION for quick testing.
Optimized for speed with smaller dataset.
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")
OUTPUT_DIR = Path("/home/rus/AIprojectFree/ml_training/results")

# Faster config
HORIZONS = [12, 24]
TOP_K = 3
STOP_LOSS = 0.015
TAKE_PROFIT = 0.02
COMMISSION = 0.001
SLIPPAGE = 0.001

TRAIN_WINDOW_DAYS = 30
MIN_TRAIN_ROWS = 2000

PRICE_COLS = ["open", "high", "low", "close", "volume"]


def rsi(prices, window=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0/window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0/window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_features(df):
    df = df.copy()
    df = df.set_index("time").sort_index()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    
    # Returns
    for w in [1, 3, 6, 12, 24]:
        df[f"ret_{w}"] = close / close.shift(w) - 1
    
    # RSI
    df["rsi_14"] = rsi(close, 14)
    df["rsi_extreme"] = ((df["rsi_14"] < 30) | (df["rsi_14"] > 70)).astype(int)
    
    # Bollinger Bands
    sma = close.rolling(20).mean()
    std = close.rolling(20).std()
    upper = sma + 2 * std
    lower = sma - 2 * std
    df["bb_width"] = (upper - lower) / sma.replace(0, np.nan)
    df["bb_pct_b"] = (close - lower) / (upper - lower).replace(0, np.nan)
    
    # Volatility
    log_ret = np.log(close / close.shift(1))
    df["vol_12"] = log_ret.rolling(12).std()
    df["vol_48"] = log_ret.rolling(48).std()
    
    # Range
    df["range_24"] = (high.rolling(24).max() - low.rolling(24).min()) / close.replace(0, np.nan)
    
    # Volume
    vol_mean = volume.rolling(24).mean()
    df["volume_ratio"] = volume / vol_mean.replace(0, np.nan)
    
    # Targets (mean reversion)
    for h in HORIZONS:
        df[f"target_{h}"] = -(close.shift(-h) / close - 1)
    
    return df


def load_pair_fast(pair, start, end):
    path = DATA_DIR / f"{pair.lower()}_5m.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["time"])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values("time").reset_index(drop=True)
    df = df[(df["time"] >= start) & (df["time"] <= end)].copy()
    if len(df) < 500:
        return None
    return df


def main():
    print("=" * 70)
    print("Sideways Strategy - FAST VERSION")
    print("=" * 70)
    
    # 2025 Q1-Q2 for quick test
    test_start = pd.Timestamp("2025-01-01")
    test_end = pd.Timestamp("2025-06-30 23:55")
    global_start = pd.Timestamp("2024-10-01")
    
    print(f"Loading data {global_start.date()} -> {test_end.date()}...")
    
    # Load subset of pairs for speed
    pairs = ["btcusdt", "ethusdt", "solusdt", "bnbusdt", "xrpusdt", "dogeusdt"]
    
    all_data = {}
    for pair in pairs:
        df = load_pair_fast(pair, global_start, test_end)
        if df is not None:
            df = compute_features(df)
            all_data[pair] = df
            print(f"  {pair}: {len(df)} rows")
    
    if not all_data:
        print("No data loaded!")
        return
    
    # Common time grid
    common_times = all_data[pairs[0]].index
    for df in all_data.values():
        common_times = common_times.intersection(df.index)
    common_times = pd.DatetimeIndex(sorted(common_times))
    print(f"Common grid: {len(common_times)} bars")
    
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
    
    # Feature columns
    exclude = set(PRICE_COLS + ["time", "pair"] + [f"target_{h}" for h in HORIZONS])
    feature_cols = [c for c in stacked.columns if c not in exclude and pd.api.types.is_numeric_dtype(stacked[c])]
    
    print(f"Features: {len(feature_cols)}")
    
    # Quick walk-forward
    from lightgbm import LGBMRegressor
    
    test_days = pd.date_range(test_start, test_end, freq="D")
    
    for horizon in HORIZONS:
        print(f"\n{'='*70}")
        print(f"Horizon {horizon} bars")
        print(f"{'='*70}")
        
        target_col = f"target_{horizon}"
        predictions = []
        
        for i, day in enumerate(test_days):
            if i % 30 == 0:
                print(f"  Day {i+1}/{len(test_days)}")
            
            # Train
            train_end = day - pd.Timedelta(days=1)
            train_start = train_end - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
            
            train_mask = (stacked["time"] >= train_start) & (stacked["time"] <= train_end)
            train_df = stacked.loc[train_mask].dropna(subset=feature_cols + [target_col])
            
            if len(train_df) < MIN_TRAIN_ROWS:
                continue
            
            X_train = train_df[feature_cols].fillna(0).values
            y_train = train_df[target_col].astype(float).values
            
            model = LGBMRegressor(
                n_estimators=50,
                learning_rate=0.1,
                max_depth=4,
                num_leaves=16,
                verbose=-1,
                n_jobs=4
            )
            model.fit(X_train, y_train)
            
            # Predict
            pred_mask = stacked["time"].dt.date == day.date()
            pred_df = stacked.loc[pred_mask].copy()
            if pred_df.empty:
                continue
            
            X_pred = pred_df[feature_cols].fillna(0).values
            pred_df["pred_return"] = model.predict(X_pred)
            predictions.append(pred_df[["time", "pair", "pred_return"] + PRICE_COLS])
        
        if not predictions:
            continue
        
        pred_all = pd.concat(predictions)
        
        # Simple backtest
        cash = 1.0
        trades = 0
        wins = 0
        
        for date, group in pred_all.groupby(pred_all["time"].dt.date):
            group = group.dropna(subset=["pred_return"])
            if group.empty:
                continue
            
            group["abs_pred"] = group["pred_return"].abs()
            selected = group.sort_values("abs_pred", ascending=False).head(TOP_K)
            selected = selected[selected["abs_pred"] >= 0.003]
            
            if selected.empty:
                continue
            
            for _, row in selected.iterrows():
                direction = -1 if row["pred_return"] > 0 else 1  # Mean reversion
                entry = row["close"] * (1 + direction * SLIPPAGE)
                # Simulate exit at next day close
                next_day = date + pd.Timedelta(days=1)
                next_close = pred_all.loc[pred_all["time"].dt.date == next_day]
                if next_close.empty:
                    continue
                next_close = next_close.loc[next_close["pair"] == row["pair"], "close"]
                if next_close.empty:
                    continue
                exit_price = next_close.iloc[0] * (1 - direction * SLIPPAGE)
                
                ret = direction * (exit_price / entry - 1) * (1 - COMMISSION)**2
                cash *= (1 + ret / TOP_K)
                trades += 1
                if ret > 0:
                    wins += 1
        
        total_return = (cash - 1) * 100
        win_rate = 100 * wins / trades if trades > 0 else 0
        
        print(f"\nResults H={horizon}:")
        print(f"  Total return: {total_return:+.2f}%")
        print(f"  Trades: {trades}")
        print(f"  Win rate: {win_rate:.1f}%")
    
    print("\n" + "=" * 70)
    print("FAST VERSION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
