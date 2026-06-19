#!/usr/bin/env python3
"""
Sideways/Flat market ML strategy for 5-minute crypto data.

Specialized for range-bound markets where price oscillates within a channel.
Uses mean-reversion signals with Bollinger Bands, RSI extremes, and volume patterns.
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

HORIZONS = [12, 24, 48]
TOP_K = 3
STOP_LOSS = 0.015
TAKE_PROFIT = 0.02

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
RETRAIN_FREQ_DAYS = 7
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


def bollinger_bands(prices: pd.Series, window: int = 20, num_std: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
    sma = prices.rolling(window=window, min_periods=window).mean()
    std = prices.rolling(window=window, min_periods=window).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    width = (upper - lower) / sma.replace(0, np.nan)
    pct_b = (prices - lower) / (upper - lower).replace(0, np.nan)
    return sma, upper, lower, width, pct_b


def detect_sideways_regime(df: pd.DataFrame, lookback: int = 96) -> pd.Series:
    """Detect sideways/flat market regime using ADX-like volatility measure."""
    close = df["close"]
    high = df["high"]
    low = df["low"]
    
    # Calculate True Range
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    # ATR
    atr = tr.ewm(alpha=1.0/14, min_periods=14, adjust=False).mean()
    
    # Price change magnitude (trend strength)
    price_change = (close - close.shift(lookback)).abs() / close.shift(lookback)
    
    # Volatility relative to price change
    vol_ratio = atr / close.replace(0, np.nan)
    
    # Sideways: low trend + moderate volatility
    sideways_score = (1 - price_change) * vol_ratio
    
    return sideways_score


def compute_sideways_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute features specialized for sideways/range-bound markets."""
    df = df.copy()
    df = df.set_index("time").sort_index()
    
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    
    # Returns
    for w in [1, 3, 6, 12, 24, 48]:
        df[f"ret_{w}"] = close / close.shift(w) - 1
    
    # RSI - mean reversion signal
    df["rsi_14"] = rsi(close, 14)
    df["rsi_28"] = rsi(close, 28)
    df["rsi_extreme"] = ((df["rsi_14"] < 30) | (df["rsi_14"] > 70)).astype(int)
    
    # Bollinger Bands - mean reversion
    sma, upper, lower, bb_width, pct_b = bollinger_bands(close, 20, 2.0)
    df["bb_width"] = bb_width
    df["bb_pct_b"] = pct_b
    df["bb_squeeze"] = (bb_width < bb_width.rolling(20).median()).astype(int)
    
    # Distance from band edges (mean reversion potential)
    df["dist_to_upper"] = (upper - close) / close.replace(0, np.nan)
    df["dist_to_lower"] = (close - lower) / close.replace(0, np.nan)
    
    # Volatility features
    log_ret = np.log(close / close.shift(1))
    df["vol_12"] = log_ret.rolling(12).std()
    df["vol_48"] = log_ret.rolling(48).std()
    df["vol_ratio"] = df["vol_12"] / df["vol_48"].replace(0, np.nan)
    
    # Range-bound features
    df["range_24"] = (high.rolling(24).max() - low.rolling(24).min()) / close.replace(0, np.nan)
    df["range_48"] = (high.rolling(48).max() - low.rolling(48).min()) / close.replace(0, np.nan)
    
    # Volume patterns
    vol_mean_24 = volume.rolling(24).mean()
    df["volume_ratio"] = volume / vol_mean_24.replace(0, np.nan)
    df["volume_spike"] = (volume > vol_mean_24 * 1.5).astype(int)
    
    # Sideways regime score
    df["sideways_score"] = detect_sideways_regime(df)
    
    # Time features
    df["hour"] = df.index.hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    
    # Targets: mean reversion (predict return to mean)
    for h in HORIZONS:
        # Target: negative of future return (bet on mean reversion)
        df[f"target_{h}"] = -(close.shift(-h) / close - 1)
    
    return df


def align_and_stack(
    start: pd.Timestamp,
    end: pd.Timestamp,
    exclude: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Load all pairs, align to common time grid, add cross-pair features, stack."""
    exclude = set(exclude or [])
    all_pairs = [p for p in get_pairs() if p not in exclude]
    
    print(f"Loading data from {start} to {end} ...")
    per_pair: Dict[str, pd.DataFrame] = {}
    for pair in all_pairs:
        df = load_pair(pair, start, end)
        if df is None:
            continue
        df = compute_sideways_features(df)
        per_pair[pair] = df
        print(f"  {pair}: {len(df)} rows")
    
    if not per_pair:
        raise ValueError("No pairs loaded")
    
    # Common time grid
    common_times = per_pair[next(iter(per_pair))].index
    for df in per_pair.values():
        common_times = common_times.intersection(df.index)
    common_times = pd.DatetimeIndex(sorted(common_times))
    print(f"Common grid: {len(common_times)} bars from {common_times[0]} to {common_times[-1]}")
    
    # Reindex and forward-fill
    aligned: Dict[str, pd.DataFrame] = {}
    for pair, df in per_pair.items():
        df = df.reindex(common_times)
        df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
        df = df.dropna(subset=PRICE_COLS)
        aligned[pair] = df
    
    # Cross-pair features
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
    
    # Keep only numeric feature columns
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
    """Weekly-retrained LightGBM predictions for sideways strategy."""
    cols = feature_columns(stacked)
    target_col = f"target_{horizon}"
    
    model = get_model()
    lgbm_available = True
    try:
        import lightgbm as lgb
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
        # Retrain weekly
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
# Backtest engine with mean-reversion logic
# ---------------------------------------------------------------------------
def net_trade_return(direction: int, entry_exec: float, exit_exec: float, commission: float) -> float:
    gross = direction * (exit_exec / entry_exec - 1)
    return gross * (1 - commission) ** 2


def run_sideways_backtest(
    predictions: pd.DataFrame,
    K: int,
    threshold: float,
    commission: float,
    slippage: float,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    common_times: pd.DatetimeIndex,
) -> Optional[Dict]:
    """Mean-reversion backtest with take-profit and stop-loss."""
    if predictions.empty:
        return None
    
    pred = predictions.copy()
    pred = pred[(pred["time"] >= test_start) & (pred["time"] <= test_end)].copy()
    if pred.empty:
        return None
    
    pred["abs_pred"] = pred["pred_return"].abs()
    # For sideways: positive pred means expect price to drop (short), negative means expect rise (long)
    pred["signal_direction"] = np.where(pred["pred_return"] > threshold, -1,
                                       np.where(pred["pred_return"] < -threshold, 1, 0))
    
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
        
        # Stop-loss and take-profit checks
        closed = []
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
            
            # Check take-profit
            if direction == 1:
                tp_price = entry_exec * (1 + TAKE_PROFIT)
                sl_price = entry_exec * (1 - STOP_LOSS)
                if window["high"].max() >= tp_price:
                    exit_exec = tp_price * (1 - slippage)
                    cash += pos["size"] * exit_exec
                    trade_records.append({
                        "pair": pair,
                        "direction": direction,
                        "entry_time": pos["entry_time"],
                        "exit_time": t,
                        "entry_exec": entry_exec,
                        "exit_exec": exit_exec,
                        "net_return": net_trade_return(direction, entry_exec, exit_exec, commission),
                        "exit_reason": "TP",
                    })
                    closed.append(pair)
                    continue
                if window["low"].min() <= sl_price:
                    exit_exec = sl_price * (1 - slippage)
                    cash += pos["size"] * exit_exec
                    trade_records.append({
                        "pair": pair,
                        "direction": direction,
                        "entry_time": pos["entry_time"],
                        "exit_time": t,
                        "entry_exec": entry_exec,
                        "exit_exec": exit_exec,
                        "net_return": net_trade_return(direction, entry_exec, exit_exec, commission),
                        "exit_reason": "SL",
                    })
                    closed.append(pair)
            else:
                tp_price = entry_exec * (1 - TAKE_PROFIT)
                sl_price = entry_exec * (1 + STOP_LOSS)
                if window["low"].min() <= tp_price:
                    exit_exec = tp_price * (1 + slippage)
                    cash += pos["size"] * exit_exec
                    trade_records.append({
                        "pair": pair,
                        "direction": direction,
                        "entry_time": pos["entry_time"],
                        "exit_time": t,
                        "entry_exec": entry_exec,
                        "exit_exec": exit_exec,
                        "net_return": net_trade_return(direction, entry_exec, exit_exec, commission),
                        "exit_reason": "TP",
                    })
                    closed.append(pair)
                    continue
                if window["high"].max() >= sl_price:
                    exit_exec = sl_price * (1 + slippage)
                    cash += pos["size"] * exit_exec
                    trade_records.append({
                        "pair": pair,
                        "direction": direction,
                        "entry_time": pos["entry_time"],
                        "exit_time": t,
                        "entry_exec": entry_exec,
                        "exit_exec": exit_exec,
                        "net_return": net_trade_return(direction, entry_exec, exit_exec, commission),
                        "exit_reason": "SL",
                    })
                    closed.append(pair)
        
        for p in closed:
            positions.pop(p, None)
        
        # Get current signals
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
        
        # Mark-to-market
        bars_now = {p: pair_bars[p].loc[t] if t in pair_bars[p].index else None for p in positions}
        mtm = cash + sum(
            positions[p]["size"] * bars_now[p]["close"]
            for p in positions if bars_now[p] is not None
        )
        equity_history.append({"time": t, "equity": mtm})
        
        # Close positions not selected or opposite direction
        for pair in list(positions.keys()):
            pos = positions[pair]
            if pair in selected_direction and selected_direction[pair] == pos["direction"]:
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
                "exit_reason": "signal",
            })
            positions.pop(pair, None)
        
        if selected.empty:
            continue
        
        # Open new positions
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
    
    # Final close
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
            "exit_reason": "end",
        })
        positions.pop(pair, None)
    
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
    
    daily = equity["equity"].resample("D").last().dropna()
    if len(daily) < 2:
        return {}
    daily_ret = daily.pct_change().dropna()
    
    total_return = equity["equity"].iloc[-1] / equity["equity"].iloc[0] - 1
    monthly = equity["equity"].resample("ME").last().pct_change().dropna()
    avg_monthly = monthly.mean()
    
    if not trades.empty:
        trading_days = (test_end - test_start).days + 1
        trades_per_day = len(trades) / max(trading_days, 1)
        win_rate = 100 * (trades["net_return"] > 0).mean()
        gross_profits = trades.loc[trades["net_return"] > 0, "net_return"].sum()
        gross_losses = trades.loc[trades["net_return"] < 0, "net_return"].sum()
        profit_factor = gross_profits / abs(gross_losses) if gross_losses != 0 else np.inf
        tp_hits = 100 * (trades["exit_reason"] == "TP").mean()
        sl_hits = 100 * (trades["exit_reason"] == "SL").mean()
    else:
        trades_per_day = 0.0
        win_rate = 0.0
        profit_factor = 0.0
        tp_hits = 0.0
        sl_hits = 0.0
    
    peak = equity["equity"].cummax()
    drawdown = (equity["equity"] - peak) / peak
    max_dd = drawdown.min()
    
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
        "tp_hit_pct": tp_hits,
        "sl_hit_pct": sl_hits,
        "monthly": monthly,
        "equity": equity,
        "trades": trades,
    }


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
    print(f"TP hit rate:             {metrics['tp_hit_pct']:.1f}%")
    print(f"SL hit rate:             {metrics['sl_hit_pct']:.1f}%")
    
    print("\nMonthly breakdown:")
    for date, ret in metrics["monthly"].items():
        print(f"  {date.strftime('%Y-%m')}: {ret*100:+.2f}%")


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("Sideways/Flat Market ML Strategy on 5-minute crypto data")
    print(f"LightGBM trees: {LGBM_PARAMS['n_estimators']} | Weekly retraining | 60-day window")
    print("Mean-reversion signals with Bollinger Bands, RSI extremes")
    print("=" * 70)
    
    # 2025 - sideways year
    test_start = pd.Timestamp("2025-01-01")
    test_end = pd.Timestamp("2025-12-31 23:55")
    global_start = pd.Timestamp("2024-01-01")
    
    print(f"\nRunning sideways strategy for 2025 (known sideways year)...")
    
    stacked, common_times = align_and_stack(global_start, test_end, exclude=["maticusdt"])
    
    pred_cache: Dict[int, pd.DataFrame] = {}
    for h in HORIZONS:
        print(f"\nGenerating predictions for horizon {h} bars ...")
        pred_cache[h] = generate_predictions(stacked, h, test_start, test_end)
    
    results = []
    for h in HORIZONS:
        preds = pred_cache[h]
        if preds.empty:
            continue
        for thr in [0.003, 0.005, 0.007]:
            for cost_name, cost in COST_SCENARIOS.items():
                backtest = run_sideways_backtest(
                    preds, h, thr, cost["commission"], cost["slippage"],
                    test_start, test_end, common_times,
                )
                metrics = compute_metrics(backtest, test_start, test_end) if backtest else {}
                config_name = f"H={h}, thr={thr:.1%}, {cost_name}"
                if metrics:
                    print_result(config_name, metrics)
                results.append({
                    "period": "2025",
                    "horizon": h,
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
                    }),
                })
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "ml_5min_sideways_2025_summary.csv", index=False)
    print(f"\nSaved summary to {OUTPUT_DIR / 'ml_5min_sideways_2025_summary.csv'}")


if __name__ == "__main__":
    main()
