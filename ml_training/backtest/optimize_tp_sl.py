#!/usr/bin/env python3
"""
Optimized intraday strategy with better TP/SL ratios
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

# Optimized parameters
TAKE_PROFIT = 0.025  # 2.5% (more realistic)
STOP_LOSS = 0.02     # 2.0% (give more room)
TRAILING_LOCK = 0.015  # Lock 1.5% if trade went our way
LEVERAGE = 2.0  # Higher leverage to compensate for smaller TP

# Strategy parameters
HORIZON = 12
TOP_K = 3
TRAIN_WINDOW_DAYS = 60
RETRAIN_FREQ_DAYS = 7
MIN_TRAIN_ROWS = 5000

COMMISSION = 0.0005
SLIPPAGE = 0.0005

PRICE_COLS = ["open", "high", "low", "close", "volume"]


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

    # Returns
    for w in [1, 3, 6, 12, 24, 48]:
        df[f"ret_{w}"] = close / close.shift(w) - 1

    # RSI
    df["rsi_14"] = rsi(close, 14)

    # EMA ratios
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_48 = close.ewm(span=48, adjust=False).mean()
    df["close_ema_12"] = close / ema_12.replace(0, np.nan)
    df["ema_12_48"] = ema_12 / ema_48.replace(0, np.nan)

    # Volatility
    log_ret = np.log(close / close.shift(1))
    df["vol_12"] = log_ret.rolling(12).std()
    df["vol_48"] = log_ret.rolling(48).std()

    # Volume
    vol_sma = volume.rolling(24).mean()
    df["volume_ratio"] = volume / vol_sma.replace(0, np.nan)

    # Target
    df[f"target_{HORIZON}"] = close.shift(-HORIZON) / close - 1

    return df


def simulate_trade(entry_price, direction, future_prices):
    """Simulate trade with TP/SL/Trailing."""
    entry = entry_price * (1 + direction * SLIPPAGE)
    
    locked_profit = False
    peak_pnl = 0.0
    
    for price in future_prices:
        if direction == 1:
            current_pnl = (price / entry - 1)
        else:
            current_pnl = (entry / price - 1)
        
        peak_pnl = max(peak_pnl, current_pnl)
        
        if not locked_profit and peak_pnl >= TRAILING_LOCK:
            locked_profit = True
        
        exit_reason = None
        exit_pnl = current_pnl
        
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
    
    if exit_reason is None:
        exit_reason = "timeout"
    
    final_pnl = exit_pnl * LEVERAGE - 2 * COMMISSION - 2 * SLIPPAGE
    return final_pnl, exit_reason


def test_parameters(tp, sl, trailing, leverage, test_start, test_end, stacked, feature_cols):
    """Test specific parameter set."""
    target_col = f"target_{HORIZON}"
    test_days = pd.date_range(test_start, test_end, freq="D")
    
    cash = 1.0
    trades = []
    model = None
    last_train_day = -RETRAIN_FREQ_DAYS
    
    for i, day in enumerate(test_days):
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
        
        selected = pred_df.sort_values("abs_prediction", ascending=False).head(TOP_K)
        
        for _, row in selected.iterrows():
            direction = 1 if row["prediction"] > 0 else -1
            entry_price = row["close"]
            entry_time = row["time"]
            
            pair_data = stacked[stacked["pair"] == row["pair"]]
            future_mask = pair_data["time"] > entry_time
            future_prices = pair_data.loc[future_mask, "close"].head(HORIZON * 3).values
            
            if len(future_prices) > 0:
                # Simulate with custom parameters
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
                    
                    if not locked_profit and peak_pnl >= trailing:
                        locked_profit = True
                    
                    if locked_profit and current_pnl < trailing:
                        exit_pnl = trailing
                        break
                    
                    if current_pnl >= tp:
                        exit_pnl = tp
                        break
                    
                    if not locked_profit and current_pnl <= -sl:
                        exit_pnl = -sl
                        break
                else:
                    exit_pnl = current_pnl
                
                final_pnl = exit_pnl * leverage - 2 * COMMISSION - 2 * SLIPPAGE
                trades.append(final_pnl)
                cash *= (1 + final_pnl / TOP_K)
    
    total_return = (cash - 1) * 100
    num_days = (test_end - test_start).days
    monthly_return = total_return / (num_days / 30)
    
    if len(trades) > 0:
        winning = sum(1 for t in trades if t > 0)
        win_rate = winning / len(trades) * 100
        avg_pnl = np.mean(trades) * 100
    else:
        win_rate = 0
        avg_pnl = 0
    
    return {
        "total_return": total_return,
        "monthly_return": monthly_return,
        "trades": len(trades),
        "win_rate": win_rate,
        "avg_pnl": avg_pnl
    }


def main():
    print("="*80)
    print("PARAMETER OPTIMIZATION")
    print("="*80)
    
    # Load data once
    test_start = pd.Timestamp("2026-01-01")
    test_end = pd.Timestamp("2026-06-16 23:55")
    global_start = test_start - pd.Timedelta(days=TRAIN_WINDOW_DAYS + 10)
    
    pairs = get_pairs()[:10]
    print(f"\nLoading data for {len(pairs)} pairs...")
    
    all_data = {}
    for pair in pairs:
        df = load_pair(pair, global_start, test_end)
        if df is not None:
            df = compute_pair_features(df)
            all_data[pair] = df
    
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
    
    print(f"Features: {len(feature_cols)}")
    
    # Test different parameter sets
    param_sets = [
        {"tp": 0.020, "sl": 0.015, "trailing": 0.012, "leverage": 2.0, "name": "Conservative"},
        {"tp": 0.025, "sl": 0.020, "trailing": 0.015, "leverage": 2.0, "name": "Balanced"},
        {"tp": 0.030, "sl": 0.020, "trailing": 0.018, "leverage": 1.5, "name": "Aggressive TP"},
        {"tp": 0.020, "sl": 0.025, "trailing": 0.012, "leverage": 2.5, "name": "Wide SL"},
        {"tp": 0.025, "sl": 0.015, "trailing": 0.015, "leverage": 2.0, "name": "Tight SL"},
    ]
    
    print("\n" + "="*80)
    print("TESTING PARAMETER SETS")
    print("="*80)
    
    results = []
    
    for params in param_sets:
        print(f"\nTesting: {params['name']}")
        print(f"  TP: {params['tp']*100:.1f}% | SL: {params['sl']*100:.1f}% | Trailing: {params['trailing']*100:.1f}% | Leverage: {params['leverage']}x")
        
        result = test_parameters(
            params["tp"], params["sl"], params["trailing"], params["leverage"],
            test_start, test_end, stacked, feature_cols
        )
        
        result["name"] = params["name"]
        result["params"] = params
        results.append(result)
        
        print(f"  Result: {result['total_return']:+.2f}% ({result['monthly_return']:+.2f}%/month)")
        print(f"  Trades: {result['trades']} | Win Rate: {result['win_rate']:.1f}% | Avg PnL: {result['avg_pnl']:+.4f}%")
    
    # Best result
    print("\n" + "="*80)
    print("BEST PARAMETERS")
    print("="*80)
    
    best = max(results, key=lambda x: x["monthly_return"])
    
    print(f"\n{best['name']}:")
    print(f"  TP: {best['params']['tp']*100:.1f}%")
    print(f"  SL: {best['params']['sl']*100:.1f}%")
    print(f"  Trailing: {best['params']['trailing']*100:.1f}%")
    print(f"  Leverage: {best['params']['leverage']}x")
    print(f"\n  Total Return: {best['total_return']:+.2f}%")
    print(f"  Monthly Return: {best['monthly_return']:+.2f}%")
    print(f"  Trades: {best['trades']}")
    print(f"  Win Rate: {best['win_rate']:.1f}%")
    print(f"  Avg PnL: {best['avg_pnl']:+.4f}%")
    
    print("\n" + "="*80)
    print("✓ Optimization complete!")
    print("="*80)


if __name__ == "__main__":
    main()
