#!/usr/bin/env python3
"""
Universal Ensemble Strategy with Leverage Testing

Tests different leverage levels: 1x, 1.5x, 2x, 3x
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")
OUTPUT_DIR = Path("/home/rus/AIprojectFree/ml_training/results")

# Config
HORIZON = 24
TOP_K = 3
STOP_LOSS = 0.015
TAKE_PROFIT_TREND = 0.03
TAKE_PROFIT_SIDEWAYS = 0.02
COMMISSION = 0.001
SLIPPAGE = 0.001

TRAIN_WINDOW_DAYS = 60
MIN_TRAIN_ROWS = 3000

PRICE_COLS = ["open", "high", "low", "close", "volume"]


def detect_regime(df_daily, lookback=20):
    """Detect market regime: bull, bear, or sideways."""
    close = df_daily["close"]
    
    ret_20d = close / close.shift(lookback) - 1
    trend_strength = ret_20d.abs()
    
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(lookback).std()
    
    high = df_daily["high"]
    low = df_daily["low"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(lookback).mean()
    
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
    
    plus_di = 100 * (plus_dm.rolling(lookback).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.rolling(lookback).mean() / atr.replace(0, np.nan))
    
    adx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    
    regime = pd.Series("sideways", index=df_daily.index)
    regime[adx > 25] = "trending"
    
    direction = pd.Series(0, index=df_daily.index)
    direction[ret_20d > 0.05] = "bull"
    direction[ret_20d < -0.05] = "bear"
    
    final_regime = regime.copy()
    final_regime[(regime == "trending") & (direction == "bull")] = "bull"
    final_regime[(regime == "trending") & (direction == "bear")] = "bear"
    
    return final_regime


def compute_features(df):
    """Compute features for both trend and mean-reversion strategies."""
    df = df.copy()
    df = df.set_index("time").sort_index()
    
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    
    # Trend features
    for w in [1, 3, 6, 12, 24, 48]:
        df[f"ret_{w}"] = close / close.shift(w) - 1
    
    # RSI
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))
    
    # MACD
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    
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
    
    # EMA ratios
    df["ema_12_48"] = close.ewm(span=12, adjust=False).mean() / close.ewm(span=48, adjust=False).mean().replace(0, np.nan)
    
    # Targets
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


def run_backtest_with_leverage(leverage, period_name, test_start, test_end, pairs):
    """Run backtest with specific leverage."""
    print(f"\n{'='*70}")
    print(f"Testing Leverage: {leverage}x")
    print(f"{'='*70}")
    
    global_start = pd.Timestamp("2024-01-01")
    
    # Load data
    all_data = {}
    for pair in pairs:
        df = load_pair(pair, global_start, test_end)
        if df is not None:
            df = compute_features(df)
            all_data[pair] = df
    
    if not all_data:
        print("No data loaded!")
        return None
    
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
    
    # Feature columns
    exclude = set(PRICE_COLS + ["time", "pair"] + 
                  [f"target_trend_{HORIZON}", f"target_mr_{HORIZON}"])
    feature_cols = [c for c in stacked.columns if c not in exclude and pd.api.types.is_numeric_dtype(stacked[c])]
    
    from lightgbm import LGBMRegressor
    
    test_days = pd.date_range(test_start, test_end, freq="D")
    
    cash_trend = 1.0
    cash_sideways = 1.0
    cash_ensemble = 1.0
    
    trades_count = {"trend": 0, "sideways": 0, "ensemble": 0}
    equity_curve = []
    
    target_trend = f"target_trend_{HORIZON}"
    target_mr = f"target_mr_{HORIZON}"
    
    for i, day in enumerate(test_days):
        if i % 30 == 0:
            print(f"  Day {i+1}/{len(test_days)}")
        
        # Train both models
        train_end = day - pd.Timedelta(days=1)
        train_start = train_end - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
        
        train_mask = (stacked["time"] >= train_start) & (stacked["time"] <= train_end)
        train_df = stacked.loc[train_mask].dropna(subset=feature_cols + [target_trend, target_mr])
        
        if len(train_df) < MIN_TRAIN_ROWS:
            continue
        
        X_train = train_df[feature_cols].fillna(0).values
        y_trend = train_df[target_trend].astype(float).values
        y_mr = train_df[target_mr].astype(float).values
        
        # Train trend model
        model_trend = LGBMRegressor(
            n_estimators=50, learning_rate=0.1, max_depth=4,
            num_leaves=16, verbose=-1, n_jobs=4
        )
        model_trend.fit(X_train, y_trend)
        
        # Train mean-reversion model
        model_mr = LGBMRegressor(
            n_estimators=50, learning_rate=0.1, max_depth=4,
            num_leaves=16, verbose=-1, n_jobs=4
        )
        model_mr.fit(X_train, y_mr)
        
        # Predict
        pred_mask = stacked["time"].dt.date == day.date()
        pred_df = stacked.loc[pred_mask].copy()
        if pred_df.empty:
            continue
        
        X_pred = pred_df[feature_cols].fillna(0).values
        pred_trend = model_trend.predict(X_pred)
        pred_mr = model_mr.predict(X_pred)
        
        pred_df["pred_trend"] = pred_trend
        pred_df["pred_mr"] = pred_mr
        
        # Detect regime
        vol = pred_df["vol_12"].mean()
        regime = "sideways" if vol < 0.02 else "trending"
        
        # Select trades based on regime
        if regime == "trending":
            pred_df["abs_pred"] = pred_df["pred_trend"].abs()
            selected = pred_df.sort_values("abs_pred", ascending=False).head(TOP_K)
            selected = selected[selected["abs_pred"] >= 0.005]
            
            for _, row in selected.iterrows():
                direction = 1 if row["pred_trend"] > 0 else -1
                entry = row["close"] * (1 + direction * SLIPPAGE)
                exit_price = row["close"] * (1 + direction * TAKE_PROFIT_TREND)
                ret = direction * (exit_price / entry - 1) * (1 - COMMISSION)**2
                # Apply leverage
                ret_leveraged = ret * leverage
                cash_trend *= (1 + ret_leveraged / TOP_K)
                trades_count["trend"] += 1
                cash_ensemble *= (1 + ret_leveraged / TOP_K)
                trades_count["ensemble"] += 1
        
        else:  # sideways
            pred_df["abs_pred"] = pred_df["pred_mr"].abs()
            selected = pred_df.sort_values("abs_pred", ascending=False).head(TOP_K)
            selected = selected[selected["abs_pred"] >= 0.003]
            
            for _, row in selected.iterrows():
                direction = -1 if row["pred_mr"] > 0 else 1  # Mean reversion
                entry = row["close"] * (1 + direction * SLIPPAGE)
                exit_price = row["close"] * (1 + direction * TAKE_PROFIT_SIDEWAYS)
                ret = direction * (exit_price / entry - 1) * (1 - COMMISSION)**2
                # Apply leverage
                ret_leveraged = ret * leverage
                cash_sideways *= (1 + ret_leveraged / TOP_K)
                trades_count["sideways"] += 1
                cash_ensemble *= (1 + ret_leveraged / TOP_K)
                trades_count["ensemble"] += 1
        
        # Track equity
        equity_curve.append({
            "date": day,
            "ensemble": cash_ensemble,
            "trend": cash_trend,
            "sideways": cash_sideways
        })
    
    results = {
        "leverage": leverage,
        "period": period_name,
        "trend": (cash_trend - 1) * 100,
        "sideways": (cash_sideways - 1) * 100,
        "ensemble": (cash_ensemble - 1) * 100,
        "trades_trend": trades_count["trend"],
        "trades_sideways": trades_count["sideways"],
        "trades_ensemble": trades_count["ensemble"],
        "equity_curve": equity_curve
    }
    
    return results


def main():
    print("=" * 70)
    print("UNIVERSAL ENSEMBLE STRATEGY - LEVERAGE TESTING")
    print("=" * 70)
    
    # Test periods
    periods = [
        ("2024_Q4_Bull", "2024-10-01", "2024-12-31"),
        ("2025_H1_Sideways", "2025-01-01", "2025-06-30"),
        ("2026_YTD_Bear", "2026-01-01", "2026-06-16"),
    ]
    
    pairs = ["btcusdt", "ethusdt", "solusdt", "bnbusdt", "xrpusdt", "dogeusdt"]
    
    leverage_levels = [1.0, 1.5, 2.0, 3.0]
    
    all_results = []
    
    for period_name, start_str, end_str in periods:
        print(f"\n{'='*70}")
        print(f"Period: {period_name} ({start_str} -> {end_str})")
        print(f"{'='*70}")
        
        test_start = pd.Timestamp(start_str)
        test_end = pd.Timestamp(end_str + " 23:55")
        
        for leverage in leverage_levels:
            result = run_backtest_with_leverage(leverage, period_name, test_start, test_end, pairs)
            if result:
                all_results.append(result)
                print(f"\n  Results for {leverage}x leverage:")
                print(f"    Trend-only:      {result['trend']:+.2f}% ({result['trades_trend']} trades)")
                print(f"    Sideways-only:   {result['sideways']:+.2f}% ({result['trades_sideways']} trades)")
                print(f"    ENSEMBLE:        {result['ensemble']:+.2f}% ({result['trades_ensemble']} trades)")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY - ENSEMBLE STRATEGY")
    print("=" * 70)
    print(f"{'Period':<20} {'Leverage':<10} {'Return':<12} {'Trades':<10}")
    print("-" * 70)
    
    for result in all_results:
        print(f"{result['period']:<20} {result['leverage']:<10.1f}x {result['ensemble']:<+11.2f}% {result['trades_ensemble']:<10}")
    
    # Best leverage per period
    print("\n" + "=" * 70)
    print("BEST LEVERAGE PER PERIOD")
    print("=" * 70)
    
    for period_name, _, _ in periods:
        period_results = [r for r in all_results if r["period"] == period_name]
        if period_results:
            best = max(period_results, key=lambda x: x["ensemble"])
            print(f"{period_name:<20} Leverage: {best['leverage']:.1f}x | Return: {best['ensemble']:+.2f}%")
    
    # Save results
    output_file = OUTPUT_DIR / "ensemble_leverage_results.json"
    results_df = pd.DataFrame(all_results)
    results_df.to_json(output_file, orient="records", indent=2)
    print(f"\n✓ Results saved to: {output_file}")
    
    print("\n" + "=" * 70)
    print("LEVERAGE TESTING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
