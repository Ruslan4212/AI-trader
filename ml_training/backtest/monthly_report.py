#!/usr/bin/env python3
"""
Monthly breakdown report for Ultimate Enhanced Strategy
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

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


def get_dynamic_leverage(confidence):
    if confidence >= 0.020:
        return 4.0
    elif confidence >= 0.015:
        return 3.5
    elif confidence >= 0.012:
        return 3.0
    elif confidence >= 0.010:
        return 2.5
    else:
        return 2.0


def simulate_trade(entry_price, direction, future_prices):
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

    return exit_pnl - 2 * COMMISSION - 2 * SLIPPAGE


def main():
    print("="*80)
    print("MONTHLY REPORT - ULTIMATE ENHANCED STRATEGY")
    print("="*80)

    # Full period: 2024-10 to 2026-06
    global_start = pd.Timestamp("2024-07-01")
    global_end = pd.Timestamp("2026-06-16 23:55")

    pairs = get_pairs()[:10]
    print(f"\nLoading data for {len(pairs)} pairs...")

    all_data = {}
    for pair in pairs:
        df = load_pair(pair, global_start, global_end)
        if df is not None:
            df = compute_pair_features(df)
            all_data[pair] = df
            print(f"  ✓ {pair}: {len(df)} rows")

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

    exclude = set(PRICE_COLS + ["time", "pair", f"target_{HORIZON}"])
    feature_cols = [c for c in stacked.columns if c not in exclude and pd.api.types.is_numeric_dtype(stacked[c])]

    print(f"Features: {len(feature_cols)}")

    # Run single continuous backtest
    test_start = pd.Timestamp("2024-10-01")
    test_end = pd.Timestamp("2026-06-16 23:55")
    target_col = f"target_{HORIZON}"
    test_days = pd.date_range(test_start, test_end, freq="D")

    trades = []
    model = None
    last_train_day = -RETRAIN_FREQ_DAYS

    print(f"\nRunning backtest: {test_start.date()} → {test_end.date()}")
    print(f"Total days: {len(test_days)}")

    for i, day in enumerate(test_days):
        if i % 60 == 0:
            print(f"  Day {i+1}/{len(test_days)}")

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

        pred_mask = stacked["time"].dt.date == day.date()
        pred_df = stacked.loc[pred_mask].copy()
        if pred_df.empty:
            continue

        X_pred = pred_df[feature_cols].fillna(0).values
        predictions = model.predict(X_pred)

        pred_df["prediction"] = predictions
        pred_df["abs_prediction"] = np.abs(predictions)
        pred_df = pred_df[pred_df["abs_prediction"] >= CONFIDENCE_THRESHOLD]

        if len(pred_df) == 0:
            continue

        selected = pred_df.sort_values("abs_prediction", ascending=False).head(TOP_K)

        for _, row in selected.iterrows():
            direction = 1 if row["prediction"] > 0 else -1
            entry_price = row["close"]
            entry_time = row["time"]
            confidence = row["abs_prediction"]

            pair_data = stacked[stacked["pair"] == row["pair"]]
            future_mask = pair_data["time"] > entry_time
            future_prices = pair_data.loc[future_mask, "close"].head(HORIZON * 3).values

            if len(future_prices) > 0:
                raw_pnl = simulate_trade(entry_price, direction, future_prices)
                leverage = get_dynamic_leverage(confidence)
                position_size = 1.0 / TOP_K
                final_pnl = raw_pnl * leverage * position_size

                trades.append({
                    "date": day,
                    "pair": row["pair"],
                    "direction": direction,
                    "raw_pnl": raw_pnl,
                    "leverage": leverage,
                    "final_pnl": final_pnl,
                    "confidence": confidence
                })

    trades_df = pd.DataFrame(trades)
    trades_df["month"] = trades_df["date"].dt.to_period("M")

    print(f"\n✓ Collected {len(trades_df)} trades")

    # Monthly report
    print("\n" + "="*80)
    print("MONTHLY REPORT")
    print("="*80)
    print(f"{'Month':<12} {'Return':>10} {'Trades':>8} {'Wins':>6} {'Losses':>8} {'Win%':>8} {'Avg PnL':>10} {'Avg Lev':>9} {'Equity':>10}")
    print("-"*80)

    equity = 1.0
    peak = 1.0
    max_dd_overall = 0.0
    monthly_rows = []

    for month, group in trades_df.groupby("month"):
        month_start_equity = equity

        winning = group[group["final_pnl"] > 0]
        losing = group[group["final_pnl"] <= 0]

        for _, trade in group.iterrows():
            equity *= (1 + trade["final_pnl"])
            peak = max(peak, equity)
            dd = (peak - equity) / peak
            max_dd_overall = max(max_dd_overall, dd)

        month_return = (equity / month_start_equity - 1) * 100
        win_rate = len(winning) / len(group) * 100
        avg_pnl = group["final_pnl"].mean() * 100
        avg_lev = group["leverage"].mean()

        monthly_rows.append({
            "month": str(month),
            "return": month_return,
            "trades": len(group),
            "wins": len(winning),
            "losses": len(losing),
            "win_rate": win_rate,
            "avg_pnl": avg_pnl,
            "avg_leverage": avg_lev,
            "equity": equity
        })

        sign = "+" if month_return >= 0 else ""
        print(f"{str(month):<12} {sign}{month_return:>9.2f}% {len(group):>8} {len(winning):>6} {len(losing):>8} {win_rate:>7.1f}% {avg_pnl:>+9.4f}% {avg_lev:>8.2f}x ${equity:>9.4f}")

    # Totals
    total_return = (equity - 1) * 100
    total_trades = len(trades_df)
    total_wins = len(trades_df[trades_df["final_pnl"] > 0])
    total_win_rate = total_wins / total_trades * 100
    num_months = len(monthly_rows)
    avg_monthly = total_return / num_months

    # Count positive/negative months
    positive_months = sum(1 for r in monthly_rows if r["return"] > 0)
    negative_months = sum(1 for r in monthly_rows if r["return"] <= 0)

    print("-"*80)
    print(f"{'TOTAL':<12} {total_return:>+9.2f}% {total_trades:>8} {total_wins:>6} {total_trades-total_wins:>8} {total_win_rate:>7.1f}%")
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"  Period: {monthly_rows[0]['month']} → {monthly_rows[-1]['month']} ({num_months} months)")
    print(f"  Total Return: {total_return:+.2f}%")
    print(f"  Average Monthly: {avg_monthly:+.2f}%")
    print(f"  Max Drawdown: {max_dd_overall*100:.2f}%")
    print(f"  Total Trades: {total_trades}")
    print(f"  Win Rate: {total_win_rate:.1f}%")
    print(f"  Positive Months: {positive_months}/{num_months} ({positive_months/num_months*100:.0f}%)")
    print(f"  Negative Months: {negative_months}/{num_months}")
    print(f"  Final Equity: ${equity:.4f}")
    print(f"  Best Month: {max(monthly_rows, key=lambda x: x['return'])['month']} ({max(monthly_rows, key=lambda x: x['return'])['return']:+.2f}%)")
    print(f"  Worst Month: {min(monthly_rows, key=lambda x: x['return'])['month']} ({min(monthly_rows, key=lambda x: x['return'])['return']:+.2f}%)")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
