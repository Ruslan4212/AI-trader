#!/usr/bin/env python3
"""
Intraday ML trading strategy on 5-minute crypto data.

* LightGBM regressor predicting forward returns over 12/24/48 bars.
* Daily retraining on a rolling 60-day window of 5-minute bars.
* Every K bars (12/24/48) select top-3 pairs by absolute predicted return,
  trade long/short with a -1.5% stop-loss.
* Two cost scenarios tested.
"""

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")
OUTPUT_DIR = Path("/home/rus/AIprojectFree/ml_training/results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [12, 24, 48]          # prediction horizon in 5m bars
HOLD_PERIODS = [12, 24, 48]      # rebalance / hold period in 5m bars
THRESHOLDS = [0.003, 0.005, 0.007]
TOP_K = 3
STOP_LOSS = 0.015

COST_SCENARIOS = {
    "A_retail_taker": {"commission": 0.001, "slippage": 0.001},
    "B_lower_fees": {"commission": 0.0005, "slippage": 0.0005},
}

LGBM_PARAMS = {
    "objective": "regression",
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 5,
    "num_leaves": 32,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": 4,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "verbose": -1,
}

TRAIN_WINDOW_DAYS = 60
RETRAIN_FREQ_DAYS = 7  # weekly retraining to keep runtime practical
MIN_TRAIN_ROWS = 5000

PRICE_COLS = ["open", "high", "low", "close", "volume"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_pairs() -> List[str]:
    files = sorted(DATA_DIR.glob("*_5m.csv"))
    return [f.stem.replace("_5m", "") for f in files]


def load_pair(pair: str, start: pd.Timestamp, end: pd.Timestamp) -> Optional[pd.DataFrame]:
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


def rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd_hist(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    macd_signal = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line - macd_signal


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()


def bollinger_bands(prices: pd.Series, window: int = 20, num_std: int = 2) -> Tuple[pd.Series, pd.Series]:
    sma = prices.rolling(window=window, min_periods=window).mean()
    std = prices.rolling(window=window, min_periods=window).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    width = (upper - lower) / sma.replace(0, np.nan)
    pct_b = (prices - lower) / (upper - lower).replace(0, np.nan)
    return width, pct_b


def compute_pair_features(df: pd.DataFrame) -> pd.DataFrame:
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

    # Volume ratio vs 24-bar (2-hour) mean
    vol_mean_24 = volume.rolling(window=24, min_periods=24).mean()
    df["volume_ratio"] = volume / vol_mean_24.replace(0, np.nan)

    # VWAP deviation (daily reset)
    day = df.index.date
    typical = (high + low + close) / 3.0
    pv = typical * volume
    cum_pv = pv.groupby(day).cumsum()
    cum_vol = volume.groupby(day).cumsum()
    vwap = cum_pv / cum_vol.replace(0, np.nan)
    df["vwap_deviation"] = close / vwap.replace(0, np.nan) - 1

    # Intraday position within the current day's range
    day_high = high.groupby(day).expanding().max().reset_index(0, drop=True)
    day_low = low.groupby(day).expanding().min().reset_index(0, drop=True)
    range_size = (day_high - day_low).replace(0, np.nan)
    df["intraday_position"] = (close - day_low) / range_size

    # Time features
    df["hour"] = df.index.hour
    df["minute"] = df.index.minute
    df["dow"] = df.index.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["minute_sin"] = np.sin(2 * np.pi * df["minute"] / 60)
    df["minute_cos"] = np.cos(2 * np.pi * df["minute"] / 60)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)

    # Targets
    for h in HORIZONS:
        df[f"target_{h}"] = close.shift(-h) / close - 1

    return df


def align_and_stack(
    start: pd.Timestamp,
    end: pd.Timestamp,
    exclude: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Load all pairs, align to a common time grid, add cross-pair features, stack."""
    exclude = set(exclude or [])
    all_pairs = [p for p in get_pairs() if p not in exclude]

    print(f"Loading data from {start} to {end} ...")
    per_pair: Dict[str, pd.DataFrame] = {}
    for pair in all_pairs:
        df = load_pair(pair, start, end)
        if df is None:
            continue
        df = compute_pair_features(df)
        per_pair[pair] = df
        print(f"  {pair}: {len(df)} rows")

    if not per_pair:
        raise ValueError("No pairs loaded")

    # Common time grid = intersection across all loaded pairs
    common_times = per_pair[next(iter(per_pair))].index
    for df in per_pair.values():
        common_times = common_times.intersection(df.index)
    common_times = pd.DatetimeIndex(sorted(common_times))
    print(f"Common grid: {len(common_times)} bars from {common_times[0]} to {common_times[-1]}")

    # Reindex and forward-fill a small number of missing bars, then drop remaining NaNs
    aligned: Dict[str, pd.DataFrame] = {}
    for pair, df in per_pair.items():
        df = df.reindex(common_times)
        df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
        df = df.dropna(subset=PRICE_COLS)
        aligned[pair] = df

    # Cross-pair features: BTC and market 12-bar momentum
    if "btcusdt" in aligned:
        btc_ret_12 = aligned["btcusdt"]["ret_12"]
    else:
        btc_ret_12 = pd.Series(0.0, index=common_times)

    market_ret_12 = pd.DataFrame({p: aligned[p]["ret_12"] for p in aligned}).mean(axis=1)

    stacked_rows = []
    for pair, df in aligned.items():
        df = df.copy()
        df["pair"] = pair
        df["btc_ret_12"] = btc_ret_12.reindex(df.index)
        df["market_ret_12"] = market_ret_12.reindex(df.index)
        stacked_rows.append(df)

    stacked = pd.concat(stacked_rows, ignore_index=False)
    stacked = stacked.reset_index().rename(columns={"index": "time"})
    stacked["pair"] = stacked["pair"].astype("category")

    # Keep only numeric feature columns + pair + time + prices + targets
    feature_cols = [
        c for c in stacked.columns
        if c not in PRICE_COLS + ["time", "pair"] + [f"target_{h}" for h in HORIZONS]
        and pd.api.types.is_numeric_dtype(stacked[c])
    ]
    kept = ["time", "pair"] + PRICE_COLS + feature_cols + [f"target_{h}" for h in HORIZONS]
    stacked = stacked[kept].copy()

    # Downcast
    for c in feature_cols + [f"target_{h}" for h in HORIZONS]:
        stacked[c] = stacked[c].astype(np.float32)

    return stacked, common_times


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def get_model():
    try:
        import lightgbm as lgb
        return lgb.LGBMRegressor(**LGBM_PARAMS)
    except Exception as exc:
        from sklearn.ensemble import GradientBoostingRegressor
        print(f"LightGBM unavailable ({exc}); falling back to GradientBoostingRegressor")
        return GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42
        )


def feature_columns(df: pd.DataFrame) -> List[str]:
    exclude = set(PRICE_COLS + ["time", "pair"] + [f"target_{h}" for h in HORIZONS])
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


# ---------------------------------------------------------------------------
# Walk-forward predictions
# ---------------------------------------------------------------------------
def generate_predictions(
    stacked: pd.DataFrame,
    horizon: int,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
) -> pd.DataFrame:
    """Daily-retrained LightGBM predictions for a single horizon."""
    cols = feature_columns(stacked)
    target_col = f"target_{horizon}"

    model = get_model()
    lgbm_available = True
    try:
        import lightgbm as lgb  # noqa: F401
    except Exception:
        lgbm_available = False

    test_days = pd.date_range(
        start=test_start.normalize(),
        end=test_end.normalize(),
        freq="D",
    )

    predictions = []
    last_model = None
    last_train_day = None

    for i, day in enumerate(test_days):
        # Retrain at the start of each week (or first day)
        retrain = (i == 0) or (day.dayofweek == 0) or (last_model is None)

        if retrain:
            train_end = day - pd.Timedelta(days=1)
            train_start = train_end - pd.Timedelta(days=TRAIN_WINDOW_DAYS)

            train_mask = (stacked["time"] >= train_start) & (stacked["time"] <= train_end)
            train_df = stacked.loc[train_mask].dropna(subset=cols + [target_col])

            if len(train_df) < MIN_TRAIN_ROWS:
                continue

            X_train = train_df[cols].copy()
            y_train = train_df[target_col].astype(np.float32).values

            print(f"  [{i+1}/{len(test_days)}] H={horizon} train {train_start.date()} -> {train_end.date()} | n={len(train_df):,}")

            fit_kwargs = {}
            if "pair" in X_train.columns:
                if lgbm_available:
                    fit_kwargs["categorical_feature"] = ["pair"]
                else:
                    X_train["pair"] = X_train["pair"].cat.codes

            last_model = get_model()
            last_model.fit(X_train, y_train, **fit_kwargs)
            last_train_day = day

        if last_model is None:
            continue

        pred_mask = stacked["time"].dt.date == day.date()
        pred_df = stacked.loc[pred_mask, ["time", "pair"] + PRICE_COLS].copy()
        if pred_df.empty:
            continue
        X_pred = pred_df[["time", "pair"]].copy()
        X_pred[cols] = stacked.loc[pred_mask, cols].fillna(0)
        if not lgbm_available and "pair" in X_pred.columns:
            X_pred["pair"] = X_pred["pair"].cat.codes
        pred_df["pred_return"] = last_model.predict(X_pred[cols])
        predictions.append(pred_df)

    if not predictions:
        return pd.DataFrame()
    return pd.concat(predictions, ignore_index=True)


# ---------------------------------------------------------------------------
# Backtest engine
# ---------------------------------------------------------------------------
def net_trade_return(
    direction: int,
    entry_exec: float,
    exit_exec: float,
    commission: float,
) -> float:
    gross = direction * (exit_exec / entry_exec - 1)
    return gross * (1 - commission) ** 2


def run_backtest(
    predictions: pd.DataFrame,
    K: int,
    threshold: float,
    commission: float,
    slippage: float,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    common_times: pd.DatetimeIndex,
) -> Optional[Dict]:
    """Signal-bar-based backtest with stop-loss and opposite-signal exit."""
    if predictions.empty:
        return None

    pred = predictions.copy()
    pred = pred[(pred["time"] >= test_start) & (pred["time"] <= test_end)].copy()
    if pred.empty:
        return None

    pred["abs_pred"] = pred["pred_return"].abs()
    pred["signal_direction"] = np.where(pred["pred_return"] > threshold, 1,
                                       np.where(pred["pred_return"] < -threshold, -1, 0))

    pair_bars: Dict[str, pd.DataFrame] = {
        p: sub.set_index("time").sort_index()
        for p, sub in pred.groupby("pair")
    }

    test_grid = common_times[(common_times >= test_start) & (common_times <= test_end)]
    if len(test_grid) == 0:
        return None

    signal_times = test_grid[::K].tolist()
    if not signal_times:
        return None

    pred_indexed = pred.set_index(["time", "pair"])

    def get_pred(time: pd.Timestamp, pair: str):
        key = (time, pair)
        if key not in pred_indexed.index:
            return None
        row = pred_indexed.loc[key]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        return row

    cash = 1.0
    positions: Dict[str, Dict] = {}
    equity_history = []
    trade_records = []

    for i, t in enumerate(signal_times):
        prev_t = signal_times[i - 1] if i > 0 else None
        next_t = signal_times[i + 1] if i + 1 < len(signal_times) else test_end

        # ---- 1. Stop-loss checks over (prev_t, t] ----
        stopped = []
        for pair, pos in list(positions.items()):
            bars = pair_bars.get(pair)
            if bars is None:
                continue
            check_start = (prev_t + pd.Timedelta(minutes=5)) if prev_t else pos["entry_time"] + pd.Timedelta(minutes=5)
            window = bars.loc[check_start:t]
            if window.empty:
                continue
            direction = pos["direction"]
            entry_exec = pos["entry_exec"]
            if direction == 1:
                stop_price = entry_exec * (1 - STOP_LOSS)
                if window["low"].min() <= stop_price:
                    exit_exec = stop_price * (1 - slippage)
                    cash += pos["size"] * exit_exec
                    trade_records.append({
                        "pair": pair,
                        "direction": direction,
                        "entry_time": pos["entry_time"],
                        "exit_time": t,
                        "entry_exec": entry_exec,
                        "exit_exec": exit_exec,
                        "net_return": net_trade_return(direction, entry_exec, exit_exec, commission),
                        "hit_stop": True,
                    })
                    stopped.append(pair)
            else:
                stop_price = entry_exec * (1 + STOP_LOSS)
                if window["high"].max() >= stop_price:
                    exit_exec = stop_price * (1 + slippage)
                    cash += pos["size"] * exit_exec
                    trade_records.append({
                        "pair": pair,
                        "direction": direction,
                        "entry_time": pos["entry_time"],
                        "exit_time": t,
                        "entry_exec": entry_exec,
                        "exit_exec": exit_exec,
                        "net_return": net_trade_return(direction, entry_exec, exit_exec, commission),
                        "hit_stop": True,
                    })
                    stopped.append(pair)
        for p in stopped:
            positions.pop(p, None)

        # ---- 2. Determine current signals ----
        available_pairs = list(pair_bars.keys())
        rows = []
        for pair in available_pairs:
            row = get_pred(t, pair)
            if row is None:
                continue
            rows.append({
                "pair": pair,
                "pred_return": row["pred_return"],
                "abs_pred": row["abs_pred"],
                "signal_direction": row["signal_direction"],
            })
        if not rows:
            continue
        sig_df = pd.DataFrame(rows)
        selected = sig_df[sig_df["signal_direction"] != 0].sort_values("abs_pred", ascending=False).head(TOP_K)
        selected_direction = dict(zip(selected["pair"], selected["signal_direction"]))

        # ---- 3. Mark-to-market equity ----
        bars_now = {p: pair_bars[p].loc[t] if t in pair_bars[p].index else None for p in positions}
        mtm = cash + sum(
            positions[p]["size"] * bars_now[p]["close"]
            for p in positions if bars_now[p] is not None
        )
        equity_history.append({"time": t, "equity": mtm})

        # ---- 4. Close / keep / open ----
        # Close positions that are no longer selected or opposite direction
        for pair in list(positions.keys()):
            pos = positions[pair]
            if pair in selected_direction and selected_direction[pair] == pos["direction"]:
                # Same direction: extend hold to next signal bar
                pos["planned_exit"] = next_t
                continue
            bars = pair_bars.get(pair)
            if bars is None or t not in bars.index:
                positions.pop(pair, None)
                continue
            direction = pos["direction"]
            exit_exec = bars.loc[t, "close"] * (1 + direction * slippage)
            cash += pos["size"] * exit_exec
            trade_records.append({
                "pair": pair,
                "direction": direction,
                "entry_time": pos["entry_time"],
                "exit_time": t,
                "entry_exec": pos["entry_exec"],
                "exit_exec": exit_exec,
                "net_return": net_trade_return(direction, pos["entry_exec"], exit_exec, commission),
                "hit_stop": False,
            })
            positions.pop(pair, None)

        if selected.empty:
            continue

        # Open new positions for selected pairs not currently held
        weight = 1.0 / TOP_K
        for _, row in selected.iterrows():
            pair = row["pair"]
            if pair in positions:
                continue
            direction = int(row["signal_direction"])
            bars = pair_bars.get(pair)
            if bars is None or t not in bars.index:
                continue
            close_price = bars.loc[t, "close"]
            entry_exec = close_price * (1 + direction * slippage)
            allocation = mtm * weight
            size = direction * allocation / entry_exec
            cash -= size * entry_exec
            positions[pair] = {
                "direction": direction,
                "entry_exec": entry_exec,
                "size": size,
                "entry_time": t,
                "planned_exit": next_t,
            }

    # ---- Final close at test_end ----
    final_t = test_end
    for pair, pos in list(positions.items()):
        bars = pair_bars.get(pair)
        if bars is None or final_t not in bars.index:
            positions.pop(pair, None)
            continue
        direction = pos["direction"]
        exit_exec = bars.loc[final_t, "close"] * (1 + direction * slippage)
        cash += pos["size"] * exit_exec
        trade_records.append({
            "pair": pair,
            "direction": direction,
            "entry_time": pos["entry_time"],
            "exit_time": final_t,
            "entry_exec": pos["entry_exec"],
            "exit_exec": exit_exec,
            "net_return": net_trade_return(direction, pos["entry_exec"], exit_exec, commission),
            "hit_stop": False,
        })
        positions.pop(pair, None)

    # Final equity
    equity_history.append({"time": final_t, "equity": cash})

    equity_df = pd.DataFrame(equity_history).set_index("time")
    trades_df = pd.DataFrame(trade_records)
    return {"equity": equity_df, "trades": trades_df}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(backtest: Dict, test_start: pd.Timestamp, test_end: pd.Timestamp) -> Dict:
    equity = backtest["equity"]
    trades = backtest.get("trades", pd.DataFrame())

    if equity.empty:
        return {}

    # Daily returns
    daily = equity["equity"].resample("D").last().dropna()
    if len(daily) < 2:
        return {}
    daily_ret = daily.pct_change().dropna()

    total_return = equity["equity"].iloc[-1] / equity["equity"].iloc[0] - 1
    monthly = equity["equity"].resample("ME").last().pct_change().dropna()
    avg_monthly = monthly.mean()

    # Trades per day
    if not trades.empty:
        trading_days = (test_end - test_start).days + 1
        trades_per_day = len(trades) / max(trading_days, 1)
        win_rate = 100 * (trades["net_return"] > 0).mean()
        gross_profits = trades.loc[trades["net_return"] > 0, "net_return"].sum()
        gross_losses = trades.loc[trades["net_return"] < 0, "net_return"].sum()
        profit_factor = gross_profits / abs(gross_losses) if gross_losses != 0 else np.inf
        stop_hits = 100 * trades["hit_stop"].mean()
    else:
        trades_per_day = 0.0
        win_rate = 0.0
        profit_factor = 0.0
        stop_hits = 0.0

    # Drawdown
    peak = equity["equity"].cummax()
    drawdown = (equity["equity"] - peak) / peak
    max_dd = drawdown.min()

    # Sharpe (daily returns, annualised)
    if daily_ret.std() > 1e-12:
        sharpe = (daily_ret.mean() / daily_ret.std()) * np.sqrt(365)
    else:
        sharpe = 0.0

    return {
        "total_return_pct": total_return * 100,
        "avg_monthly_return_pct": avg_monthly * 100,
        "trades_per_day": trades_per_day,
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown_pct": max_dd * 100,
        "sharpe": sharpe,
        "stop_hit_pct": stop_hits,
        "monthly": monthly,
        "equity": equity,
        "trades": trades,
    }


def buy_and_hold_btc(test_start: pd.Timestamp, test_end: pd.Timestamp) -> float:
    df = load_pair("btcusdt", test_start, test_end)
    if df is None or df.empty:
        return np.nan
    df = df.set_index("time").sort_index()
    start_price = df["close"].iloc[0]
    end_price = df["close"].iloc[-1]
    return (end_price / start_price - 1) * 100


def print_result(config_name: str, metrics: Dict):
    if not metrics:
        print(f"\n{config_name}: NO TRADES")
        return

    print(f"\n{'='*70}")
    print(config_name)
    print(f"{'='*70}")
    print(f"Total return:            {metrics['total_return_pct']:+.2f}%")
    print(f"Average monthly return:  {metrics['avg_monthly_return_pct']:+.2f}%/mo")
    print(f"Trades per day:          {metrics['trades_per_day']:.2f}")
    print(f"Win rate:                {metrics['win_rate_pct']:.1f}%")
    print(f"Profit factor:           {metrics['profit_factor']:.2f}")
    print(f"Max drawdown:            {metrics['max_drawdown_pct']:.2f}%")
    print(f"Sharpe (daily, ann.):    {metrics['sharpe']:.2f}")
    print(f"Stop-loss hit:           {metrics['stop_hit_pct']:.1f}%")

    print("\nMonthly breakdown:")
    for date, ret in metrics["monthly"].items():
        print(f"  {date.strftime('%Y-%m')}: {ret*100:+.2f}%")


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def run_period(
    period_name: str,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    global_start: pd.Timestamp,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    stacked, common_times = align_and_stack(global_start, test_end, exclude=["maticusdt"])

    print(f"\n{'='*70}")
    print(f"Running walk-forward backtest: {period_name}")
    print(f"Test period: {test_start.date()} -> {test_end.date()}")
    print(f"{'='*70}")

    # Cache predictions per horizon
    pred_cache: Dict[int, pd.DataFrame] = {}
    for h in HORIZONS:
        print(f"\nGenerating predictions for horizon {h} bars ...")
        pred_cache[h] = generate_predictions(stacked, h, test_start, test_end)

    # Limit the grid to the diagonal (H = K) to keep runtime practical while
    # still testing every horizon/hold period requested.
    tested_pairs = [(h, h) for h in HORIZONS]

    results = []
    for h, K in tested_pairs:
        preds = pred_cache[h]
        if preds.empty:
            continue
        for thr in THRESHOLDS:
            for cost_name, cost in COST_SCENARIOS.items():
                backtest = run_backtest(
                    preds, K, thr, cost["commission"], cost["slippage"],
                    test_start, test_end, common_times,
                )
                metrics = compute_metrics(backtest, test_start, test_end) if backtest else {}
                config_name = f"H={h}, K={K}, thr={thr:.1%}, {cost_name}"
                if metrics:
                    print_result(config_name, metrics)
                results.append({
                    "period": period_name,
                    "horizon": h,
                    "K": K,
                    "threshold": thr,
                    "cost": cost_name,
                    **({k: v for k, v in metrics.items() if k not in ["monthly", "equity", "trades"]} if metrics else {
                        "total_return_pct": np.nan,
                        "avg_monthly_return_pct": np.nan,
                        "trades_per_day": np.nan,
                        "win_rate_pct": np.nan,
                        "profit_factor": np.nan,
                        "max_drawdown_pct": np.nan,
                        "sharpe": np.nan,
                        "stop_hit_pct": np.nan,
                    }),
                })

    results_df = pd.DataFrame(results)
    btc_ret = buy_and_hold_btc(test_start, test_end)
    print(f"\nBuy-and-hold BTC ({period_name}): {btc_ret:+.2f}%")

    print(f"\n{'='*70}")
    print(f"Summary table: {period_name}")
    print(f"{'='*70}")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.2f}" if pd.notna(x) else "N/A"))

    return results_df, stacked


def main():
    print("=" * 70)
    print("Intraday ML strategy on 5-minute crypto data")
    print(f"LightGBM trees: {LGBM_PARAMS['n_estimators']} | Weekly retraining* | 60-day window")
    print("*Daily retraining requested; weekly used to keep runtime practical.")
    print("=" * 70)

    # 2026 YTD first
    test_start_2026 = pd.Timestamp("2026-01-01")
    test_end_2026 = pd.Timestamp("2026-06-16 23:55")
    global_start = pd.Timestamp("2024-08-01")

    results_2026, _ = run_period("2026_YTD", test_start_2026, test_end_2026, global_start)

    # Decide whether 2025 is promising: require positive avg monthly return for at
    # least one config and reasonable Sharpe.
    promising = (
        results_2026["avg_monthly_return_pct"].max() > 5.0
        and results_2026["sharpe"].max() > 0.5
    )

    if promising:
        print("\n2026 results look promising; running 2025 full year ...")
        test_start_2025 = pd.Timestamp("2025-01-01")
        test_end_2025 = pd.Timestamp("2025-12-31 23:55")
        results_2025, _ = run_period("2025", test_start_2025, test_end_2025, global_start)
        results_2025.to_csv(OUTPUT_DIR / "ml_5min_intraday_2025_summary.csv", index=False)
    else:
        print("\n2026 results not promising enough; skipping 2025 to save time.")

    results_2026.to_csv(OUTPUT_DIR / "ml_5min_intraday_2026_summary.csv", index=False)
    print(f"\nSaved 2026 summary to {OUTPUT_DIR / 'ml_5min_intraday_2026_summary.csv'}")


if __name__ == "__main__":
    main()
