#!/usr/bin/env python3
"""
Optimize Universal Ensemble Strategy Parameters
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import product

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


def simulate_trade(entry_price, direction, future_prices, tp, sl):
    exit_price = None
    
    for price in future_prices:
        if direction == 1:
            if price <= entry_price * (1 - sl):
                exit_price = entry_price * (1 - sl)
                break
            if price >= entry_price * (1 + tp):
                exit_price = entry_price * (1 + tp)
                break
        else:
            if price >= entry_price * (1 + sl):
                exit_price = entry_price * (1 + sl)
                break
            if price <= entry_price * (1 - tp):
                exit_price = entry_price * (1 - tp)
                break
    
    if exit_price is None:
        exit_price = future_prices[-1] if len(future_prices) > 0 else entry_price
    
    if direction == 1:
        ret = (exit_price / entry_price - 1)
    else:
        ret = (entry_price / exit_price - 1)
    
    ret = ret - 0.004  # Commission + slippage
    return ret


def run_backtest(params, stacked, feature_cols, test_days, model_trend, model_mr):
    """Run backtest with given parameters."""
    TOP_K, TP_TREND, TP_SIDEWAYS, SL, CONF_THRESHOLD = params
    
    trades = []
    
    for day in test_days:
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
            selected = selected[selected["abs_pred"] >= CONF_THRESHOLD]
            
            for _, row in selected.iterrows():
                direction = 1 if row["pred_trend"] > 0 else -1
                entry_price = row["close"]
                
                pair_data = stacked[stacked["pair"] == row["pair"]]
                future_mask = pair_data["time"] > row["time"]
                future_prices = pair_data.loc[future_mask, "close"].head(HORIZON * 2).values
                
                if len(future_prices) > 0:
                    ret = simulate_trade(entry_price, direction, future_prices, TP_TREND, SL)
                    trades.append(ret)
        
        else:
            pred_df["abs_pred"] = pred_df["pred_mr"].abs()
            selected = pred_df.sort_values("abs_pred", ascending=False).head(TOP_K)
            selected = selected[selected["abs_pred"] >= CONF_THRESHOLD * 0.6]
            
            for _, row in selected.iterrows():
                direction = -1 if row["pred_mr"] > 0 else 1
                entry_price = row["close"]
                
                pair_data = stacked[stacked["pair"] == row["pair"]]
                future_mask = pair_data["time"] > row["time"]
                future_prices = pair_data.loc[future_mask, "close"].head(HORIZON * 2).values
                
                if len(future_prices) > 0:
                    ret = simulate_trade(entry_price, direction, future_prices, TP_SIDEWAYS, SL)
                    trades.append(ret)
    
    if len(trades) == 0:
        return {"return": -100, "max_dd": 100, "trades": 0, "win_rate": 0}
    
    # Calculate metrics
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    
    for ret in trades:
        equity *= (1 + ret / TOP_K)
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        max_dd = max(max_dd, dd)
    
    total_return = (equity - 1) * 100
    winning = sum(1 for t in trades if t > 0)
    win_rate = winning / len(trades) * 100
    
    return {
        "return": total_return,
        "max_dd": max_dd * 100,
        "trades": len(trades),
        "win_rate": win_rate,
        "final_equity": equity
    }


def main():
    print("=" * 80)
    print("UNIVERSAL ENSEMBLE - PARAMETER OPTIMIZATION")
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
    
    # Parameter grid
    param_grid = {
        "TOP_K": [2, 3, 5],
        "TP_TREND": [0.02, 0.03, 0.05],
        "TP_SIDEWAYS": [0.015, 0.02, 0.025],
        "SL": [0.01, 0.015, 0.02],
        "CONF_THRESHOLD": [0.003, 0.005, 0.008]
    }
    
    # Generate all combinations
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = list(product(*values))
    
    print(f"\n🔍 Testing {len(combinations)} parameter combinations...")
    
    results = []
    
    for i, combo in enumerate(combinations):
        if i % 20 == 0:
            print(f"  Progress: {i}/{len(combinations)}")
        
        params = combo
        result = run_backtest(params, stacked, feature_cols, test_days, model_trend, model_mr)
        result["params"] = dict(zip(keys, params))
        results.append(result)
    
    # Sort by return
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("return", ascending=False)
    
    print("\n" + "=" * 80)
    print("TOP 10 PARAMETER SETS")
    print("=" * 80)
    
    for i, row in results_df.head(10).iterrows():
        print(f"\n{'─' * 80}")
        print(f"Return: {row['return']:+.2f}% | Max DD: {row['max_dd']:.2f}% | Trades: {row['trades']} | Win Rate: {row['win_rate']:.1f}%")
        print(f"Params: TOP_K={row['params']['TOP_K']}, TP_T={row['params']['TP_TREND']:.3f}, TP_S={row['params']['TP_SIDEWAYS']:.3f}, SL={row['params']['SL']:.3f}, CONF={row['params']['CONF_THRESHOLD']:.3f}")
    
    # Best result
    best = results_df.iloc[0]
    print("\n" + "=" * 80)
    print("🏆 BEST PARAMETERS")
    print("=" * 80)
    print(f"Return: {best['return']:+.2f}%")
    print(f"Max Drawdown: {best['max_dd']:.2f}%")
    print(f"Total Trades: {best['trades']}")
    print(f"Win Rate: {best['win_rate']:.1f}%")
    print(f"Final Equity: ${best['final_equity']:.4f}")
    print(f"\nParameters:")
    for k, v in best['params'].items():
        print(f"  {k}: {v}")
    
    # Save results
    output_file = Path("/home/rus/AIprojectFree/ml_training/results/optimized_params.json")
    results_df.to_json(output_file, orient="records", indent=2)
    print(f"\n✓ Results saved to: {output_file}")
    
    print("\n" + "=" * 80)
    print("✓ Optimization complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
