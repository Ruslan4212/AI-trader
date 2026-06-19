#!/usr/bin/env python3
"""
Quick Parameter Optimization
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

HORIZON = 24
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
    
    log_ret = np.log(close / close.shift(1))
    df["vol_12"] = log_ret.rolling(12).std()
    
    vol_mean = volume.rolling(24).mean()
    df["volume_ratio"] = volume / vol_mean.replace(0, np.nan)
    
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
    print("QUICK PARAMETER OPTIMIZATION")
    print("=" * 80)
    
    pairs = ["btcusdt", "ethusdt"]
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
    
    # Prepare data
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
    
    # Collect predictions once
    print("\n📈 Collecting predictions...")
    all_predictions = []
    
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
        pred_df["vol"] = pred_df["vol_12"]
        
        for _, row in pred_df.iterrows():
            all_predictions.append({
                "date": day,
                "pair": row["pair"],
                "close": row["close"],
                "time": row["time"],
                "pred_trend": row["pred_trend"],
                "pred_mr": row["pred_mr"],
                "vol": row["vol"]
            })
    
    pred_df = pd.DataFrame(all_predictions)
    print(f"✓ Collected {len(pred_df)} predictions")
    
    # Get future prices for each prediction
    print("\n💰 Getting future prices...")
    future_returns = []
    
    for idx, row in pred_df.iterrows():
        pair_data = stacked[stacked["pair"] == row["pair"]]
        future_mask = pair_data["time"] > row["time"]
        future_prices = pair_data.loc[future_mask, "close"].head(HORIZON).values
        
        if len(future_prices) > 0:
            actual_return = future_prices[-1] / row["close"] - 1
            future_returns.append(actual_return)
        else:
            future_returns.append(0)
    
    pred_df["actual_return"] = future_returns
    print(f"✓ Got future returns for {len(future_returns)} predictions")
    
    # Test different parameter sets
    param_sets = [
        {"name": "Conservative", "TOP_K": 2, "THRESHOLD": 0.005, "TP": 0.02, "SL": 0.015},
        {"name": "Balanced", "TOP_K": 3, "THRESHOLD": 0.005, "TP": 0.03, "SL": 0.02},
        {"name": "Aggressive", "TOP_K": 5, "THRESHOLD": 0.003, "TP": 0.04, "SL": 0.025},
        {"name": "High TP", "TOP_K": 3, "THRESHOLD": 0.005, "TP": 0.05, "SL": 0.02},
        {"name": "Tight SL", "TOP_K": 3, "THRESHOLD": 0.005, "TP": 0.03, "SL": 0.01},
    ]
    
    print("\n" + "=" * 80)
    print("RESULTS BY PARAMETER SET")
    print("=" * 80)
    
    results = []
    
    for params in param_sets:
        TOP_K = params["TOP_K"]
        THRESHOLD = params["THRESHOLD"]
        TP = params["TP"]
        SL = params["SL"]
        
        # Select trades
        trades = []
        
        for day in test_days:
            day_preds = pred_df[pred_df["date"] == day].copy()
            if day_preds.empty:
                continue
            
            # Detect regime
            vol = day_preds["vol"].mean()
            regime = "sideways" if vol < 0.02 else "trending"
            
            if regime == "trending":
                day_preds["abs_pred"] = day_preds["pred_trend"].abs()
                selected = day_preds.sort_values("abs_pred", ascending=False).head(TOP_K)
                selected = selected[selected["abs_pred"] >= THRESHOLD]
                
                for _, row in selected.iterrows():
                    direction = 1 if row["pred_trend"] > 0 else -1
                    trades.append({
                        "direction": direction,
                        "actual_return": row["actual_return"] * direction
                    })
            
            else:
                day_preds["abs_pred"] = day_preds["pred_mr"].abs()
                selected = day_preds.sort_values("abs_pred", ascending=False).head(TOP_K)
                selected = selected[selected["abs_pred"] >= THRESHOLD * 0.6]
                
                for _, row in selected.iterrows():
                    direction = -1 if row["pred_mr"] > 0 else 1
                    trades.append({
                        "direction": direction,
                        "actual_return": row["actual_return"] * direction
                    })
        
        if len(trades) == 0:
            continue
        
        # Simulate with TP/SL
        equity = 1.0
        peak = 1.0
        max_dd = 0.0
        
        for trade in trades:
            ret = trade["actual_return"]
            
            # Apply TP/SL
            if ret >= TP:
                ret = TP
            elif ret <= -SL:
                ret = -SL
            
            ret = ret - 0.004  # Commission + slippage
            equity *= (1 + ret / TOP_K)
            peak = max(peak, equity)
            dd = (peak - equity) / peak
            max_dd = max(max_dd, dd)
        
        total_return = (equity - 1) * 100
        winning = sum(1 for t in trades if t["actual_return"] > 0)
        win_rate = winning / len(trades) * 100
        
        results.append({
            "name": params["name"],
            "params": params,
            "return": total_return,
            "max_dd": max_dd * 100,
            "trades": len(trades),
            "win_rate": win_rate,
            "final_equity": equity
        })
        
        print(f"\n{'─' * 80}")
        print(f"{params['name']}")
        print(f"{'─' * 80}")
        print(f"  TOP_K: {TOP_K}, Threshold: {THRESHOLD:.3f}, TP: {TP:.3f}, SL: {SL:.3f}")
        print(f"  Return: {total_return:+.2f}%")
        print(f"  Max DD: {max_dd*100:.2f}%")
        print(f"  Trades: {len(trades)}")
        print(f"  Win Rate: {win_rate:.1f}%")
        print(f"  Final Equity: ${equity:.4f}")
    
    # Best result
    if results:
        best = max(results, key=lambda x: x["return"])
        
        print("\n" + "=" * 80)
        print("🏆 BEST PARAMETERS")
        print("=" * 80)
        print(f"Name: {best['name']}")
        print(f"Return: {best['return']:+.2f}%")
        print(f"Max Drawdown: {best['max_dd']:.2f}%")
        print(f"Total Trades: {best['trades']}")
        print(f"Win Rate: {best['win_rate']:.1f}%")
        print(f"Final Equity: ${best['final_equity']:.4f}")
        print(f"\nParameters:")
        for k, v in best['params'].items():
            if k != "name":
                print(f"  {k}: {v}")
    
    print("\n" + "=" * 80)
    print("✓ Optimization complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
