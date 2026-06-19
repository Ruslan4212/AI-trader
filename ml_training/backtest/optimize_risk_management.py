#!/usr/bin/env python3
"""
Risk Management & Leverage Optimization

Analyze:
1. Optimal leverage (Kelly Criterion)
2. Dynamic position sizing
3. Confidence-based leverage
4. Aggressive compounding
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

# Strategy parameters (unchanged)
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
    """Simulate trade and return raw PnL (before leverage)."""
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
    
    # Apply costs
    final_pnl = exit_pnl - 2 * COMMISSION - 2 * SLIPPAGE
    return final_pnl


def collect_trades(stacked, feature_cols, test_start, test_end):
    """Collect all trades with raw PnL and confidence."""
    target_col = f"target_{HORIZON}"
    test_days = pd.date_range(test_start, test_end, freq="D")
    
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
            
            pair_data = stacked[stacked["pair"] == row["pair"]]
            future_mask = pair_data["time"] > entry_time
            future_prices = pair_data.loc[future_mask, "close"].head(HORIZON * 3).values
            
            if len(future_prices) > 0:
                raw_pnl = simulate_trade(entry_price, direction, future_prices)
                
                trades.append({
                    "date": day,
                    "raw_pnl": raw_pnl,
                    "confidence": row["abs_prediction"],
                    "direction": direction
                })
    
    return pd.DataFrame(trades)


def kelly_criterion(win_rate, win_loss_ratio):
    """Calculate Kelly Criterion for optimal bet size."""
    q = 1 - win_rate
    kelly = win_rate - (q / win_loss_ratio)
    # Half Kelly for safety
    return kelly / 2


def test_leverage_strategy(trades_df, leverage, position_size, name):
    """Test a specific leverage/position sizing strategy."""
    cash = 1.0
    peak = 1.0
    max_dd = 0.0
    
    for _, trade in trades_df.iterrows():
        # Apply leverage and position sizing
        pnl = trade["raw_pnl"] * leverage * position_size
        cash *= (1 + pnl)
        peak = max(peak, cash)
        dd = (peak - cash) / peak
        max_dd = max(max_dd, dd)
    
    total_return = (cash - 1) * 100
    num_days = (trades_df["date"].max() - trades_df["date"].min()).days
    monthly_return = total_return / (num_days / 30) if num_days > 0 else 0
    
    return {
        "name": name,
        "leverage": leverage,
        "position_size": position_size,
        "total_return": total_return,
        "monthly_return": monthly_return,
        "max_dd": max_dd * 100,
        "final_equity": cash
    }


def test_dynamic_leverage(trades_df, name):
    """Test confidence-based dynamic leverage."""
    cash = 1.0
    peak = 1.0
    max_dd = 0.0
    
    for _, trade in trades_df.iterrows():
        # Dynamic leverage based on confidence
        conf = trade["confidence"]
        if conf >= 0.020:  # Very high confidence
            leverage = 3.0
        elif conf >= 0.015:  # High confidence
            leverage = 2.5
        elif conf >= 0.010:  # Medium confidence
            leverage = 2.0
        else:  # Low confidence
            leverage = 1.5
        
        position_size = 1.0 / TOP_K
        pnl = trade["raw_pnl"] * leverage * position_size
        cash *= (1 + pnl)
        peak = max(peak, cash)
        dd = (peak - cash) / peak
        max_dd = max(max_dd, dd)
    
    total_return = (cash - 1) * 100
    num_days = (trades_df["date"].max() - trades_df["date"].min()).days
    monthly_return = total_return / (num_days / 30) if num_days > 0 else 0
    
    return {
        "name": name,
        "total_return": total_return,
        "monthly_return": monthly_return,
        "max_dd": max_dd * 100,
        "final_equity": cash
    }


def test_kelly_sizing(trades_df, leverage, name):
    """Test Kelly Criterion position sizing."""
    # Calculate win rate and win/loss ratio
    winning_trades = trades_df[trades_df["raw_pnl"] > 0]
    losing_trades = trades_df[trades_df["raw_pnl"] < 0]
    
    win_rate = len(winning_trades) / len(trades_df)
    avg_win = winning_trades["raw_pnl"].mean()
    avg_loss = abs(losing_trades["raw_pnl"].mean())
    win_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 1
    
    kelly = kelly_criterion(win_rate, win_loss_ratio)
    
    cash = 1.0
    peak = 1.0
    max_dd = 0.0
    
    for _, trade in trades_df.iterrows():
        # Kelly-based position sizing
        position_size = min(kelly, 0.5)  # Cap at 50%
        pnl = trade["raw_pnl"] * leverage * position_size
        cash *= (1 + pnl)
        peak = max(peak, cash)
        dd = (peak - cash) / peak
        max_dd = max(max_dd, dd)
    
    total_return = (cash - 1) * 100
    num_days = (trades_df["date"].max() - trades_df["date"].min()).days
    monthly_return = total_return / (num_days / 30) if num_days > 0 else 0
    
    return {
        "name": name,
        "kelly": kelly,
        "position_size": min(kelly, 0.5),
        "total_return": total_return,
        "monthly_return": monthly_return,
        "max_dd": max_dd * 100,
        "final_equity": cash
    }


def main():
    print("="*80)
    print("RISK MANAGEMENT & LEVERAGE OPTIMIZATION")
    print("="*80)
    
    # Load data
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
    
    # Collect all trades
    print("\nCollecting trades...")
    trades_df = collect_trades(stacked, feature_cols, test_start, test_end)
    
    print(f"\nCollected {len(trades_df)} trades")
    
    # Analyze trade statistics
    winning = trades_df[trades_df["raw_pnl"] > 0]
    losing = trades_df[trades_df["raw_pnl"] < 0]
    
    win_rate = len(winning) / len(trades_df) * 100
    avg_win = winning["raw_pnl"].mean() * 100
    avg_loss = abs(losing["raw_pnl"].mean()) * 100
    win_loss_ratio = avg_win / avg_loss
    
    print(f"\n{'='*80}")
    print("TRADE STATISTICS")
    print(f"{'='*80}")
    print(f"Win Rate: {win_rate:.1f}%")
    print(f"Avg Win: {avg_win:+.4f}%")
    print(f"Avg Loss: {avg_loss:.4f}%")
    print(f"Win/Loss Ratio: {win_loss_ratio:.2f}")
    
    kelly = kelly_criterion(win_rate/100, win_loss_ratio)
    print(f"\nKelly Criterion: {kelly*100:.2f}%")
    print(f"Half Kelly (recommended): {kelly*50:.2f}%")
    
    # Test different strategies
    print(f"\n{'='*80}")
    print("TESTING RISK MANAGEMENT STRATEGIES")
    print(f"{'='*80}")
    
    results = []
    
    # 1. Fixed leverage tests
    for leverage in [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
        result = test_leverage_strategy(trades_df, leverage, 1.0/TOP_K, f"Fixed {leverage}x")
        results.append(result)
        print(f"\n{result['name']}:")
        print(f"  Return: {result['total_return']:+.2f}% ({result['monthly_return']:+.2f}%/month)")
        print(f"  Max DD: {result['max_dd']:.2f}%")
    
    # 2. Dynamic leverage
    result = test_dynamic_leverage(trades_df, "Dynamic Leverage")
    results.append(result)
    print(f"\n{result['name']}:")
    print(f"  Return: {result['total_return']:+.2f}% ({result['monthly_return']:+.2f}%/month)")
    print(f"  Max DD: {result['max_dd']:.2f}%")
    
    # 3. Kelly sizing with different leverages
    for leverage in [2.0, 3.0, 4.0]:
        result = test_kelly_sizing(trades_df, leverage, f"Kelly {leverage}x")
        results.append(result)
        print(f"\n{result['name']} (Kelly: {result['kelly']*100:.2f}%):")
        print(f"  Return: {result['total_return']:+.2f}% ({result['monthly_return']:+.2f}%/month)")
        print(f"  Max DD: {result['max_dd']:.2f}%")
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY TABLE")
    print(f"{'='*80}")
    print(f"{'Strategy':<25} {'Return':<15} {'Monthly':<15} {'Max DD':<12} {'Final $':<12}")
    print("-"*80)
    
    for r in sorted(results, key=lambda x: x["monthly_return"], reverse=True):
        print(f"{r['name']:<25} {r['total_return']:<+14.2f}% {r['monthly_return']:<+14.2f}% {r['max_dd']:<11.2f}% ${r['final_equity']:<11.4f}")
    
    # Best strategy
    best = max(results, key=lambda x: x["monthly_return"])
    
    print(f"\n{'='*80}")
    print("BEST STRATEGY")
    print(f"{'='*80}")
    print(f"Name: {best['name']}")
    print(f"Total Return: {best['total_return']:+.2f}%")
    print(f"Monthly Return: {best['monthly_return']:+.2f}%")
    print(f"Max Drawdown: {best['max_dd']:.2f}%")
    print(f"Final Equity: ${best['final_equity']:.4f}")
    
    # Risk-adjusted metrics
    if best["max_dd"] > 0:
        calmar = best["monthly_return"] / best["max_dd"]
        print(f"\nCalmar Ratio (Monthly/DD): {calmar:.2f}")
    
    print(f"\n{'='*80}")
    print("✓ Optimization complete!")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
