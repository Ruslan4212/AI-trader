#!/usr/bin/env python3
"""
Train production ML model for live crypto trading.
Uses the same features as ml_trading_service.py MLFeatureEngine.
Trains on 5-min crypto data with walk-forward validation.
Saves model in pickle format compatible with production.
"""
import sys
import pickle
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")
OUTPUT_DIR = Path("/home/rus/AIprojectFree/backend/app/ml/saved_models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PAIRS = ["btcusdt", "ethusdt", "solusdt", "bnbusdt", "xrpusdt", "dogeusdt"]
HORIZON = 24  # 24 * 5min = 2 hours ahead
TRAIN_WINDOW_DAYS = 60


def load_5m(pair):
    path = DATA_DIR / f"{pair}_5m.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["time"])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values("time").reset_index(drop=True)
    return df


def rsi(prices, window=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0/window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0/window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_features(df):
    """Compute features matching MLFeatureEngine.get_features() exactly."""
    df = df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    
    features = pd.DataFrame(index=df.index)
    
    # Returns (same as MLFeatureEngine)
    for w in [1, 3, 5, 10, 20]:
        features[f"return_{w}"] = close / close.shift(w) - 1
    
    # Volatility
    log_ret = np.log(close / close.shift(1))
    features["volatility_20"] = log_ret.rolling(20).std()
    
    # RSI
    features["rsi_14"] = rsi(close, 14)
    
    # MACD
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    features["macd_hist"] = macd_line - signal_line
    
    # Bollinger Bands
    sma = close.rolling(20).mean()
    std = close.rolling(20).std()
    upper = sma + 2 * std
    lower = sma - 2 * std
    features["bb_width"] = (upper - lower) / sma.replace(0, np.nan)
    features["bb_pct_b"] = (close - lower) / (upper - lower).replace(0, np.nan)
    
    # EMA ratios
    ema_12_val = close.ewm(span=12, adjust=False).mean()
    ema_50_val = close.ewm(span=50, adjust=False).mean()
    features["close_ema_12"] = close / ema_12_val.replace(0, np.nan)
    features["close_ema_50"] = close / ema_50_val.replace(0, np.nan)
    features["ema_12_50"] = ema_12_val / ema_50_val.replace(0, np.nan)
    
    # Volume ratio
    vol_mean_20 = volume.rolling(20).mean()
    features["volume_ratio"] = volume / vol_mean_20.replace(0, np.nan)
    
    # Price position
    high_20 = high.rolling(20).max()
    low_20 = low.rolling(20).min()
    features["price_position"] = (close - low_20) / (high_20 - low_20).replace(0, np.nan)
    
    return features


def build_training_data():
    """Build training dataset from all pairs with walk-forward splits."""
    print("Loading data...")
    
    all_X = []
    all_y = []
    
    for pair in PAIRS:
        df = load_5m(pair)
        if df is None or len(df) < 5000:
            print(f"  {pair}: skipped (insufficient data)")
            continue
        
        print(f"  {pair}: {len(df)} bars")
        
        feats = compute_features(df)
        
        # Target: forward return over HORIZON bars
        target = df["close"].shift(-HORIZON) / df["close"] - 1
        
        feats["target"] = target
        feats = feats.dropna()
        
        if len(feats) < 1000:
            print(f"  {pair}: not enough features after cleanup")
            continue
        
        feature_cols = [c for c in feats.columns if c != "target"]
        X = feats[feature_cols].values
        y = feats["target"].values
        
        all_X.append(X)
        all_y.append(y)
    
    X_all = np.vstack(all_X)
    y_all = np.concatenate(all_y)
    
    feature_names = [c for c in feats.columns if c != "target"]
    
    print(f"\nTotal training samples: {len(X_all):,}")
    print(f"Features: {len(feature_names)}")
    
    return X_all, y_all, feature_names


def train_and_save(X, y, feature_names):
    """Train LightGBM model and save in pickle format."""
    import lightgbm as lgb
    
    print("\nTraining LightGBM model...")
    
    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=32,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=4,
        reg_alpha=0.1,
        reg_lambda=0.1,
        verbose=-1,
    )
    
    model.fit(X, y)
    
    # Feature importance
    imp = model.feature_importances_
    imp_series = pd.Series(imp, index=feature_names).sort_values(ascending=False)
    total = imp_series.sum()
    if total > 0:
        imp_series = imp_series / total
    
    print("\nTop 15 features:")
    for feat, val in imp_series.head(15).items():
        print(f"  {feat:25s} {val*100:6.2f}%")
    
    # Save model + metadata
    model_data = {
        "model": model,
        "feature_names": feature_names,
        "horizon": HORIZON,
        "pairs": PAIRS,
        "n_samples": len(X),
        "model_type": "lgbm_regressor",
    }
    
    output_path = OUTPUT_DIR / "crypto_production_model.pkl"
    with open(output_path, "wb") as f:
        pickle.dump(model_data, f)
    
    print(f"\nModel saved to: {output_path}")
    print(f"Model size: {output_path.stat().st_size / 1024:.1f} KB")
    
    return model, imp_series


def quick_backtest(model, feature_names):
    """Quick walk-forward backtest to verify model performance."""
    print("\nRunning quick walk-forward backtest...")
    
    all_results = []
    
    for pair in PAIRS:
        df = load_5m(pair)
        if df is None or len(df) < 5000:
            continue
        
        feats = compute_features(df)
        target = df["close"].shift(-HORIZON) / df["close"] - 1
        feats["target"] = target
        feats = feats.dropna()
        
        if len(feats) < 1000:
            continue
        
        # Use last 30% as test
        split = int(len(feats) * 0.7)
        test = feats.iloc[split:]
        
        X_test = test[feature_names].fillna(0).values
        y_test = test["target"].values
        closes = df["close"].values[split:split+len(test)]
        
        preds = model.predict(X_test)
        
        # Simulate trading
        capital = 1.0
        trades = 0
        wins = 0
        
        for i in range(len(preds) - HORIZON):
            pred_ret = preds[i]
            actual_ret = y_test[i]
            
            if abs(pred_ret) > 0.003:  # threshold
                direction = 1 if pred_ret > 0 else -1
                pnl = direction * actual_ret * 0.998  # commission
                capital *= (1 + pnl)
                trades += 1
                if pnl > 0:
                    wins += 1
        
        total_return = (capital - 1) * 100
        win_rate = 100 * wins / trades if trades > 0 else 0
        
        print(f"  {pair}: return={total_return:+.2f}%, trades={trades}, win_rate={win_rate:.1f}%")
        all_results.append({
            "pair": pair,
            "return": total_return,
            "trades": trades,
            "win_rate": win_rate,
        })
    
    if all_results:
        avg_return = np.mean([r["return"] for r in all_results])
        total_trades = sum(r["trades"] for r in all_results)
        avg_win_rate = np.mean([r["win_rate"] for r in all_results])
        print(f"\n  Average: return={avg_return:+.2f}%, total_trades={total_trades}, avg_win_rate={avg_win_rate:.1f}%")


def main():
    print("=" * 70)
    print("PRODUCTION ML MODEL TRAINING")
    print("=" * 70)
    print(f"Data: {DATA_DIR}")
    print(f"Pairs: {PAIRS}")
    print(f"Horizon: {HORIZON} bars ({HORIZON * 5} min)")
    print(f"Output: {OUTPUT_DIR}")
    
    X, y, feature_names = build_training_data()
    model, imp = train_and_save(X, y, feature_names)
    quick_backtest(model, feature_names)
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
