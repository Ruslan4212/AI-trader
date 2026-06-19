#!/usr/bin/env python3
"""
Fast Signal Quality Analysis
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
    print("FAST SIGNAL QUALITY ANALYSIS")
    print("2026 Bear Market")
    print("=" * 80)
    
    pairs = ["btcusdt", "ethusdt"]
    test_start = pd.Timestamp("2026-01-01")
    test_end = pd.Timestamp("2026-06-16")
    global_start = pd.Timestamp("2025-01-01")
    
    # Load data
    print("\n📊 Loading data...")
    all_data = {}
    for pair in pairs:
        df = load_pair(pair, global_start, test_end)
        if df is not None:
            df = compute_features(df)
            all_data[pair] = df
            print(f"  ✓ {pair}: {len(df):,} rows")
    
    # Prepare stacked data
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
    
    print(f"  Training data: {len(train_df):,} rows")
    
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
    test_df = stacked.loc[test_mask].dropna(subset=feature_cols + [f"target_trend_{HORIZON}", f"target_mr_{HORIZON}"])
    
    print(f"\n📈 Testing on {len(test_df):,} rows...")
    
    X_test = test_df[feature_cols].fillna(0).values
    y_trend_test = test_df[f"target_trend_{HORIZON}"].astype(float).values
    y_mr_test = test_df[f"target_mr_{HORIZON}"].astype(float).values
    
    # Predict
    pred_trend = model_trend.predict(X_test)
    pred_mr = model_mr.predict(X_test)
    
    # Analyze signal quality
    print("\n" + "=" * 80)
    print("SIGNAL QUALITY ANALYSIS")
    print("=" * 80)
    
    # Trend signals
    print("\n📊 Trend Model:")
    print(f"  Predictions: {len(pred_trend):,}")
    print(f"  Mean prediction: {pred_trend.mean()*100:.4f}%")
    print(f"  Std prediction: {pred_trend.std()*100:.4f}%")
    print(f"  Actual mean: {y_trend_test.mean()*100:.4f}%")
    print(f"  Actual std: {y_trend_test.std()*100:.4f}%")
    
    # Correlation
    corr_trend = np.corrcoef(pred_trend, y_trend_test)[0, 1]
    print(f"  Correlation: {corr_trend:.4f}")
    
    # Direction accuracy
    correct_dir = np.sum(np.sign(pred_trend) == np.sign(y_trend_test))
    accuracy = correct_dir / len(pred_trend) * 100
    print(f"  Direction accuracy: {accuracy:.2f}%")
    
    # Top signals analysis
    print("\n🎯 Top Trend Signals (highest confidence):")
    top_k = min(100, len(pred_trend) // 10)
    top_indices = np.argsort(np.abs(pred_trend))[-top_k:]
    top_preds = pred_trend[top_indices]
    top_actual = y_trend_test[top_indices]
    
    top_corr = np.corrcoef(top_preds, top_actual)[0, 1]
    top_correct = np.sum(np.sign(top_preds) == np.sign(top_actual))
    top_accuracy = top_correct / len(top_preds) * 100
    
    print(f"  Top {top_k} signals:")
    print(f"    Correlation: {top_corr:.4f}")
    print(f"    Direction accuracy: {top_accuracy:.2f}%")
    print(f"    Mean predicted: {top_preds.mean()*100:.4f}%")
    print(f"    Mean actual: {top_actual.mean()*100:.4f}%")
    
    # Mean reversion signals
    print("\n📊 Mean Reversion Model:")
    print(f"  Predictions: {len(pred_mr):,}")
    print(f"  Mean prediction: {pred_mr.mean()*100:.4f}%")
    print(f"  Std prediction: {pred_mr.std()*100:.4f}%")
    
    corr_mr = np.corrcoef(pred_mr, y_mr_test)[0, 1]
    print(f"  Correlation: {corr_mr:.4f}")
    
    correct_dir_mr = np.sum(np.sign(pred_mr) == np.sign(y_mr_test))
    accuracy_mr = correct_dir_mr / len(pred_mr) * 100
    print(f"  Direction accuracy: {accuracy_mr:.2f}%")
    
    # Top MR signals
    print("\n🎯 Top MR Signals:")
    top_indices_mr = np.argsort(np.abs(pred_mr))[-top_k:]
    top_preds_mr = pred_mr[top_indices_mr]
    top_actual_mr = y_mr_test[top_indices_mr]
    
    top_corr_mr = np.corrcoef(top_preds_mr, top_actual_mr)[0, 1]
    top_correct_mr = np.sum(np.sign(top_preds_mr) == np.sign(top_actual_mr))
    top_accuracy_mr = top_correct_mr / len(top_preds_mr) * 100
    
    print(f"  Top {top_k} signals:")
    print(f"    Correlation: {top_corr_mr:.4f}")
    print(f"    Direction accuracy: {top_accuracy_mr:.2f}%")
    print(f"    Mean predicted: {top_preds_mr.mean()*100:.4f}%")
    print(f"    Mean actual: {top_actual_mr.mean()*100:.4f}%")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    print(f"\nTrend Model:")
    print(f"  Overall correlation: {corr_trend:.4f}")
    print(f"  Overall accuracy: {accuracy:.2f}%")
    print(f"  Top signals correlation: {top_corr:.4f}")
    print(f"  Top signals accuracy: {top_accuracy:.2f}%")
    
    print(f"\nMean Reversion Model:")
    print(f"  Overall correlation: {corr_mr:.4f}")
    print(f"  Overall accuracy: {accuracy_mr:.2f}%")
    print(f"  Top signals correlation: {top_corr_mr:.4f}")
    print(f"  Top signals accuracy: {top_accuracy_mr:.2f}%")
    
    # Recommendations
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)
    
    if top_accuracy > 55:
        print(f"\n✓ Trend model shows promise (top signals accuracy: {top_accuracy:.1f}%)")
        print(f"  Consider optimizing entry/exit rules for trend-following strategy")
    else:
        print(f"\n⚠ Trend model accuracy is low ({top_accuracy:.1f}%)")
        print(f"  May need feature engineering or different model architecture")
    
    if top_accuracy_mr > 55:
        print(f"\n✓ MR model shows promise (top signals accuracy: {top_accuracy_mr:.1f}%)")
        print(f"  Consider optimizing for mean-reversion strategy")
    else:
        print(f"\n⚠ MR model accuracy is low ({top_accuracy_mr:.1f}%)")
        print(f"  May need different approach for sideways markets")
    
    print("\n" + "=" * 80)
    print("✓ Analysis complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
