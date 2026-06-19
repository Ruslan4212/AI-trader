#!/usr/bin/env python3
"""
Quick Leverage Test - Only 2026 Bear Market
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

HORIZON = 24
TOP_K = 3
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
    print("=" * 70)
    print("QUICK LEVERAGE TEST - 2026 BEAR MARKET")
    print("=" * 70)
    
    pairs = ["btcusdt", "ethusdt", "solusdt"]
    test_start = pd.Timestamp("2026-01-01")
    test_end = pd.Timestamp("2026-06-16 23:55")
    global_start = pd.Timestamp("2024-01-01")
    
    # Load data once
    print("\nLoading data...")
    all_data = {}
    for pair in pairs:
        df = load_pair(pair, global_start, test_end)
        if df is not None:
            df = compute_features(df)
            all_data[pair] = df
            print(f"  ✓ {pair}: {len(df)} rows")
    
    if not all_data:
        print("No data loaded!")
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
    
    # Train models once (not per leverage)
    print("\nTraining models...")
    train_end = test_start - pd.Timedelta(days=1)
    train_start = train_end - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
    
    train_mask = (stacked["time"] >= train_start) & (stacked["time"] <= train_end)
    train_df = stacked.loc[train_mask].dropna(subset=feature_cols + [f"target_trend_{HORIZON}", f"target_mr_{HORIZON}"])
    
    if len(train_df) < MIN_TRAIN_ROWS:
        print(f"Not enough training data: {len(train_df)} < {MIN_TRAIN_ROWS}")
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
    
    # Collect all trades
    print("\nCollecting trades...")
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
                entry = row["close"] * (1 + direction * SLIPPAGE)
                exit_price = row["close"] * (1 + direction * TAKE_PROFIT_TREND)
                ret = direction * (exit_price / entry - 1) * (1 - COMMISSION)**2
                trades.append({"date": day, "ret": ret, "regime": regime})
        
        else:
            pred_df["abs_pred"] = pred_df["pred_mr"].abs()
            selected = pred_df.sort_values("abs_pred", ascending=False).head(TOP_K)
            selected = selected[selected["abs_pred"] >= 0.003]
            
            for _, row in selected.iterrows():
                direction = -1 if row["pred_mr"] > 0 else 1
                entry = row["close"] * (1 + direction * SLIPPAGE)
                exit_price = row["close"] * (1 + direction * TAKE_PROFIT_SIDEWAYS)
                ret = direction * (exit_price / entry - 1) * (1 - COMMISSION)**2
                trades.append({"date": day, "ret": ret, "regime": regime})
    
    print(f"✓ Collected {len(trades)} trades")
    
    # Test different leverages
    leverage_levels = [1.0, 1.5, 2.0, 2.5, 3.0]
    
    print("\n" + "=" * 70)
    print("RESULTS BY LEVERAGE")
    print("=" * 70)
    print(f"{'Leverage':<12} {'Final Equity':<15} {'Return':<12} {'Max DD':<12} {'Trades':<10}")
    print("-" * 70)
    
    for leverage in leverage_levels:
        cash = 1.0
        peak = 1.0
        max_dd = 0.0
        
        for trade in trades:
            ret_leveraged = trade["ret"] * leverage
            cash *= (1 + ret_leveraged / TOP_K)
            peak = max(peak, cash)
            dd = (peak - cash) / peak
            max_dd = max(max_dd, dd)
        
        final_return = (cash - 1) * 100
        print(f"{leverage:<12.1f}x ${cash:<14.4f} {final_return:<+11.2f}% {max_dd*100:<11.2f}% {len(trades):<10}")
    
    print("=" * 70)
    print("\n✓ Test complete!")


if __name__ == "__main__":
    main()
