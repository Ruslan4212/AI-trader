#!/usr/bin/env python3
"""
Enhanced Intraday ML Strategy with TP/SL/Trailing Stop and Leverage

Improvements over ml_5min_intraday.py:
- Take Profit: 4.5%
- Stop Loss: 1.5%
- Trailing Stop: Lock in 2.5% profit if trade went in our direction then reversed
- Leverage: 1.5x or 2x
- Test on bull/bear/sideways markets
- Target: 10%+ per month consistently
- Intraday: 1-2+ trades per day
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")
OUTPUT_DIR = Path("/home/rus/AIprojectFree/ml_training/results")

# Enhanced parameters
TAKE_PROFIT = 0.045  # 4.5%
STOP_LOSS = 0.015    # 1.5%
TRAILING_LOCK = 0.025  # Lock 2.5% if trade went our way
LEVERAGE_OPTIONS = [1.5, 2.0]

# Strategy parameters
HORIZON = 12  # 1 hour prediction (12 * 5min bars)
TOP_K = 3     # Top 3 pairs per signal
TRAIN_WINDOW_DAYS = 60
RETRAIN_FREQ_DAYS = 7
MIN_TRAIN_ROWS = 5000

# Cost scenarios
COST_SCENARIOS = {
    "A_retail_taker": {"commission": 0.001, "slippage": 0.001},
    "B_lower_fees": {"commission": 0.0005, "slippage": 0.0005},
}

# Test periods (bull/bear/sideways)
TEST_PERIODS = {
    "2024_Q4_Bull": ("2024-10-01", "2024-12-31"),
    "2025_H1_Sideways": ("2025-01-01", "2025-06-30"),
    "2026_YTD_Bear": ("2026-01-01", "2026-06-16"),
}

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


def macd_hist(prices, fast=12, slow=26, signal=9):
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    macd_signal = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line - macd_signal


def atr(df, window=14):
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()


def bollinger_bands(prices, window=20, num_std=2):
    sma = prices.rolling(window=window, min_periods=window).mean()
    std = prices.rolling(window=window, min_periods=window).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    width = (upper - lower) / sma.replace(0, np.nan)
    pct_b = (prices - lower) / (upper - lower).replace(0, np.nan)
    return width, pct_b


def compute_pair_features(df):
    """Compute all 5-minute features for a single pair."""
    df = df.copy()
    df = df.set_index("time").sort_index()

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Returns
    for w in [1, 3, 6, 12, 24, 48, 96]:
        df[f"ret_{w}"] = close / close.shift(w) - 1

    # RSI
    df["rsi_14"] = rsi(close, 14)
    df["rsi_28"] = rsi(close, 28)

    # MACD histogram
    df["macd_hist"] = macd_hist(close, 12, 26, 9)

    # Bollinger bands
    df["bb_width"], df["bb_pct_b"] = bollinger_bands(close, 20, 2)

    # ATR
    df["atr_14"] = atr(df, 14)

    # EMA ratios
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_48 = close.ewm(span=48, adjust=False).mean()
    df["close_ema_12"] = close / ema_12.replace(0, np.nan)
    df["close_ema_48"] = close / ema_48.replace(0, np.nan)
    df["ema_12_48"] = ema_12 / ema_48.replace(0, np.nan)

    # Volatility
    log_ret = np.log(close / close.shift(1))
    df["vol_12"] = log_ret.rolling(12).std()
    df["vol_48"] = log_ret.rolling(48).std()
    df["vol_96"] = log_ret.rolling(96).std()

    # Volume features
    vol_sma = volume.rolling(24).mean()
    df["volume_ratio"] = volume / vol_sma.replace(0, np.nan)

    # Range
    df["range_24"] = (high.rolling(24).max() - low.rolling(24).min()) / close.replace(0, np.nan)

    # Target: forward return over HORIZON bars
    df[f"target_{HORIZON}"] = close.shift(-HORIZON) / close - 1

    return df


def simulate_trade_with_tp_sl_trailing(entry_price, direction, future_prices, leverage, cost):
    """
    Simulate a trade with TP/SL and trailing stop.
    
    Logic:
    - TP: 4.5%
    - SL: 1.5%
    - Trailing: If trade went in our direction and reached +2.5%, lock it in
      If it then reverses, close at +2.5% instead of letting it hit SL
    """
    commission = cost["commission"]
    slippage = cost["slippage"]
    
    entry = entry_price * (1 + direction * slippage)
    
    # Track if we've locked profit
    locked_profit = False
    peak_pnl = 0.0
    
    for i, price in enumerate(future_prices):
        # Calculate current PnL
        if direction == 1:  # Long
            current_pnl = (price / entry - 1)
        else:  # Short
            current_pnl = (entry / price - 1)
        
        # Update peak PnL
        peak_pnl = max(peak_pnl, current_pnl)
        
        # Check if we should lock profit (reached TRAILING_LOCK)
        if not locked_profit and peak_pnl >= TRAILING_LOCK:
            locked_profit = True
        
        # Check exit conditions
        exit_reason = None
        exit_pnl = current_pnl
        
        if locked_profit:
            # We've locked profit, check if it drops below TRAILING_LOCK
            if current_pnl < TRAILING_LOCK:
                exit_pnl = TRAILING_LOCK
                exit_reason = "trailing_stop"
                break
        
        # Check TP
        if current_pnl >= TAKE_PROFIT:
            exit_pnl = TAKE_PROFIT
            exit_reason = "take_profit"
            break
        
        # Check SL (only if not locked)
        if not locked_profit and current_pnl <= -STOP_LOSS:
            exit_pnl = -STOP_LOSS
            exit_reason = "stop_loss"
            break
    
    # If no exit triggered, close at last price
    if exit_reason is None:
        exit_reason = "timeout"
    
    # Apply leverage, commission, and slippage
    final_pnl = exit_pnl * leverage - 2 * commission - 2 * slippage
    
    return final_pnl, exit_reason


def run_backtest(period_name, start_str, end_str, leverage, cost_name, cost):
    """Run backtest for a specific period with given leverage."""
    print(f"\n{'='*80}")
    print(f"Testing: {period_name} | Leverage: {leverage}x | Cost: {cost_name}")
    print(f"{'='*80}")
    
    test_start = pd.Timestamp(start_str)
    test_end = pd.Timestamp(end_str + " 23:55")
    
    # Load data from 60 days before test start for training
    global_start = test_start - pd.Timedelta(days=TRAIN_WINDOW_DAYS + 10)
    
    pairs = get_pairs()
    print(f"\nLoading data for {len(pairs)} pairs...")
    
    all_data = {}
    for pair in pairs:
        df = load_pair(pair, global_start, test_end)
        if df is not None:
            df = compute_pair_features(df)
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
    exclude = set(PRICE_COLS + ["time", "pair", f"target_{HORIZON}"])
    feature_cols = [c for c in stacked.columns if c not in exclude and pd.api.types.is_numeric_dtype(stacked[c])]
    
    print(f"Features: {len(feature_cols)}")
    
    # Walk-forward backtest
    test_days = pd.date_range(test_start, test_end, freq="D")
    
    cash = 1.0
    peak = 1.0
    max_dd = 0.0
    trades = []
    equity_curve = []
    
    target_col = f"target_{HORIZON}"
    model = None
    last_train_day = -RETRAIN_FREQ_DAYS  # Force initial training
    
    for i, day in enumerate(test_days):
        if i % 30 == 0:
            print(f"  Day {i+1}/{len(test_days)}")
        
        # Retrain model periodically
        if model is None or (i - last_train_day) >= RETRAIN_FREQ_DAYS:
            train_end = day - pd.Timedelta(days=1)
            train_start = train_end - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
            
            train_mask = (stacked["time"] >= train_start) & (stacked["time"] <= train_end)
            train_df = stacked.loc[train_mask].dropna(subset=feature_cols + [target_col])
            
            if len(train_df) >= MIN_TRAIN_ROWS:
                X_train = train_df[feature_cols].fillna(0).values
                y_train = train_df[target_col].astype(float).values
                
                # Train model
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
        
        # Predict for today
        pred_mask = stacked["time"].dt.date == day.date()
        pred_df = stacked.loc[pred_mask].copy()
        if pred_df.empty:
            continue
        
        X_pred = pred_df[feature_cols].fillna(0).values
        predictions = model.predict(X_pred)
        
        pred_df["prediction"] = predictions
        pred_df["abs_prediction"] = np.abs(predictions)
        
        # Select top K pairs
        selected = pred_df.sort_values("abs_prediction", ascending=False).head(TOP_K)
        
        # Trade each selected pair
        for _, row in selected.iterrows():
            direction = 1 if row["prediction"] > 0 else -1
            entry_price = row["close"]
            entry_time = row["time"]
            
            # Get future prices for this pair
            pair_data = stacked[stacked["pair"] == row["pair"]]
            future_mask = pair_data["time"] > entry_time
            future_prices = pair_data.loc[future_mask, "close"].head(HORIZON * 3).values
            
            if len(future_prices) > 0:
                pnl, exit_reason = simulate_trade_with_tp_sl_trailing(
                    entry_price, direction, future_prices, leverage, cost
                )
                
                trades.append({
                    "date": day,
                    "pair": row["pair"],
                    "direction": direction,
                    "pnl": pnl,
                    "exit_reason": exit_reason
                })
                
                # Update equity
                cash *= (1 + pnl / TOP_K)
                peak = max(peak, cash)
                dd = (peak - cash) / peak
                max_dd = max(max_dd, dd)
        
        equity_curve.append({"date": day, "equity": cash})
    
    # Calculate metrics
    total_return = (cash - 1) * 100
    num_days = (test_end - test_start).days
    monthly_return = total_return / (num_days / 30)
    
    trades_df = pd.DataFrame(trades)
    
    if len(trades_df) > 0:
        winning = len(trades_df[trades_df["pnl"] > 0])
        win_rate = winning / len(trades_df) * 100
        avg_pnl = trades_df["pnl"].mean() * 100
        
        # Exit reason breakdown
        exit_breakdown = trades_df["exit_reason"].value_counts().to_dict()
        
        # Calculate Sharpe
        equity_df = pd.DataFrame(equity_curve)
        equity_df["returns"] = equity_df["equity"].pct_change()
        sharpe = equity_df["returns"].mean() / equity_df["returns"].std() * np.sqrt(252) if equity_df["returns"].std() > 0 else 0
        
        # Trades per day
        trades_per_day = len(trades_df) / num_days
        
        result = {
            "period": period_name,
            "leverage": leverage,
            "cost": cost_name,
            "total_return": total_return,
            "monthly_return": monthly_return,
            "max_dd": max_dd * 100,
            "sharpe": sharpe,
            "total_trades": len(trades_df),
            "trades_per_day": trades_per_day,
            "win_rate": win_rate,
            "avg_pnl": avg_pnl,
            "exit_breakdown": exit_breakdown
        }
        
        print(f"\n✓ Results:")
        print(f"  Total Return: {total_return:+.2f}%")
        print(f"  Monthly Return: {monthly_return:+.2f}%")
        print(f"  Max Drawdown: {max_dd*100:.2f}%")
        print(f"  Sharpe Ratio: {sharpe:.2f}")
        print(f"  Total Trades: {len(trades_df)}")
        print(f"  Trades/Day: {trades_per_day:.2f}")
        print(f"  Win Rate: {win_rate:.1f}%")
        print(f"  Avg PnL: {avg_pnl:+.4f}%")
        print(f"  Exit Reasons: {exit_breakdown}")
        
        return result
    else:
        print("No trades generated!")
        return None


def main():
    print("="*80)
    print("ENHANCED INTRADAY ML STRATEGY")
    print("TP: 4.5% | SL: 1.5% | Trailing: 2.5% | Leverage: 1.5x/2.0x")
    print("="*80)
    
    all_results = []
    
    for period_name, (start_str, end_str) in TEST_PERIODS.items():
        for leverage in LEVERAGE_OPTIONS:
            for cost_name, cost in COST_SCENARIOS.items():
                result = run_backtest(period_name, start_str, end_str, leverage, cost_name, cost)
                if result:
                    all_results.append(result)
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY - ALL TESTS")
    print("="*80)
    
    results_df = pd.DataFrame(all_results)
    
    # Group by period and leverage
    summary = results_df.groupby(["period", "leverage"]).agg({
        "total_return": "mean",
        "monthly_return": "mean",
        "max_dd": "mean",
        "sharpe": "mean",
        "total_trades": "mean",
        "trades_per_day": "mean",
        "win_rate": "mean"
    }).round(2)
    
    print("\n" + summary.to_string())
    
    # Best configurations
    print("\n" + "="*80)
    print("BEST CONFIGURATIONS")
    print("="*80)
    
    for period_name in TEST_PERIODS.keys():
        period_results = results_df[results_df["period"] == period_name]
        if len(period_results) > 0:
            best = period_results.loc[period_results["monthly_return"].idxmax()]
            print(f"\n{period_name}:")
            print(f"  Leverage: {best['leverage']}x")
            print(f"  Cost: {best['cost']}")
            print(f"  Monthly Return: {best['monthly_return']:+.2f}%")
            print(f"  Max DD: {best['max_dd']:.2f}%")
            print(f"  Sharpe: {best['sharpe']:.2f}")
            print(f"  Trades/Day: {best['trades_per_day']:.2f}")
            print(f"  Win Rate: {best['win_rate']:.1f}%")
    
    # Overall best
    if len(results_df) > 0:
        overall_best = results_df.loc[results_df["monthly_return"].idxmax()]
        print("\n" + "="*80)
        print("OVERALL BEST CONFIGURATION")
        print("="*80)
        print(f"Period: {overall_best['period']}")
        print(f"Leverage: {overall_best['leverage']}x")
        print(f"Cost: {overall_best['cost']}")
        print(f"Monthly Return: {overall_best['monthly_return']:+.2f}%")
        print(f"Max DD: {overall_best['max_dd']:.2f}%")
        print(f"Sharpe: {overall_best['sharpe']:.2f}")
        print(f"Trades/Day: {overall_best['trades_per_day']:.2f}")
        print(f"Win Rate: {overall_best['win_rate']:.1f}%")
    
    # Save results
    output_file = OUTPUT_DIR / "enhanced_intraday_results.json"
    results_df.to_json(output_file, orient="records", indent=2)
    print(f"\n✓ Results saved to: {output_file}")
    
    print("\n" + "="*80)
    print("✓ Testing complete!")
    print("="*80)


if __name__ == "__main__":
    main()
