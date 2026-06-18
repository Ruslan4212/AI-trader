#!/usr/bin/env python3
"""
ML long/short trading pipeline for 5-minute crypto data.

Predicts daily regression target (raw return) for crypto pairs using features
built from 5-minute bars, then trades top-K pairs each day with LONG/SHORT
signals. Designed to capture alpha in both bull and bear markets.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")

COMMISSION = 0.001  # 0.1% per trade
SLIPPAGE = 0.001    # 0.1% slippage

DAILY_WINDOWS = [1, 2, 3, 5, 10, 20]
VOL_WINDOWS = [5, 10, 20]
INTRA_WINDOWS_HOURS = [1, 4, 8, 12, 24]

PAIR_COLS = ["open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------
def trade_return(direction, entry_price, exit_price, commission=COMMISSION, slippage=SLIPPAGE):
    """Net return for a single long/short trade after commission + slippage."""
    if direction == 1:
        entry_exec = entry_price * (1 + slippage)
        exit_exec = exit_price * (1 - slippage)
    else:
        entry_exec = entry_price * (1 - slippage)
        exit_exec = exit_price * (1 + slippage)
    gross = (exit_exec - entry_exec) / entry_exec * direction
    return gross * (1 - commission) ** 2


# ---------------------------------------------------------------------------
# Technical helpers
# ---------------------------------------------------------------------------
def rsi(prices, window=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(prices, fast=12, slow=26, signal=9):
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    macd_signal = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line - macd_signal


def atr(df_daily, window=14):
    high = df_daily["high"]
    low = df_daily["low"]
    close = df_daily["close"]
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


def load_5m(pair):
    path = DATA_DIR / f"{pair.lower()}_5m.csv"
    df = pd.read_csv(path, parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True)
    df.columns = [c.lower() for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def build_daily_ohlcv(df_5m):
    """Resample 5m bars to daily OHLCV bars timestamped at 00:00 UTC.

    The daily bar at date D 00:00 aggregates 5m bars from D 00:00 up to
    (but not including) D+1 00:00, i.e. the full calendar day D.
    """
    df = df_5m.set_index("time")
    daily = df.resample("1D").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    })
    daily = daily.dropna(subset=PAIR_COLS)
    return daily


def compute_daily_features(daily):
    feats = pd.DataFrame(index=daily.index)
    for c in PAIR_COLS:
        feats[c] = daily[c]

    # Daily returns / log returns
    for w in DAILY_WINDOWS:
        feats[f"return_{w}d"] = daily["close"].pct_change(w)
        feats[f"log_return_{w}d"] = np.log(daily["close"] / daily["close"].shift(w))

    # Volatility (std of daily log returns)
    log_ret_1d = np.log(daily["close"] / daily["close"].shift(1))
    for w in VOL_WINDOWS:
        feats[f"volatility_{w}d"] = log_ret_1d.rolling(window=w, min_periods=w).std()

    # RSI
    feats["rsi_14"] = rsi(daily["close"], 14)
    feats["rsi_28"] = rsi(daily["close"], 28)

    # MACD histogram
    feats["macd_hist"] = macd(daily["close"], 12, 26, 9)

    # Bollinger Bands
    width, pct_b = bollinger_bands(daily["close"], 20, 2)
    feats["bb_width"] = width
    feats["bb_pct_b"] = pct_b

    # ATR
    feats["atr_14"] = atr(daily, 14)

    # EMA ratios
    ema_9 = daily["close"].ewm(span=9, adjust=False).mean()
    ema_20 = daily["close"].ewm(span=20, adjust=False).mean()
    ema_50 = daily["close"].ewm(span=50, adjust=False).mean()
    ema_200 = daily["close"].ewm(span=200, adjust=False).mean()
    feats["close_ema_9"] = daily["close"] / ema_9.replace(0, np.nan)
    feats["close_ema_20"] = daily["close"] / ema_20.replace(0, np.nan)
    feats["ema_9_20"] = ema_9 / ema_20.replace(0, np.nan)
    feats["ema_20_50"] = ema_20 / ema_50.replace(0, np.nan)
    feats["ema_50_200"] = ema_50 / ema_200.replace(0, np.nan)

    # Volume ratio
    vol_sma_20 = daily["volume"].rolling(window=20, min_periods=20).mean()
    feats["volume_ratio_20"] = daily["volume"] / vol_sma_20.replace(0, np.nan)

    # Price position in day range
    feats["price_position"] = (daily["close"] - daily["low"]) / (daily["high"] - daily["low"]).replace(0, np.nan)

    # Overnight / gap
    feats["gap"] = daily["open"] / daily["close"].shift(1).replace(0, np.nan) - 1

    # Intraday return
    feats["intraday_return"] = daily["close"] / daily["open"].replace(0, np.nan) - 1

    return feats


def compute_intraday_features(df_5m, daily_index):
    """Compute features from the last 24h of 5m data ending at each daily close."""
    df = df_5m.set_index("time").sort_index()
    close = df["close"]
    volume = df["volume"]

    feats = pd.DataFrame(index=daily_index)

    # 5m bars per hour = 12
    bars_per_hour = 12
    for h in INTRA_WINDOWS_HOURS:
        feats[f"intra_return_{h}h"] = (
            (close / close.shift(h * bars_per_hour) - 1)
            .resample("1D").last()
            .reindex(daily_index)
        )

    # 24h volatility on 5m log returns
    log_ret_5m = np.log(close / close.shift(1))
    feats["intra_vol_24h"] = (
        log_ret_5m.rolling(window=24 * bars_per_hour, min_periods=24 * bars_per_hour).std()
        .resample("1D").last()
        .reindex(daily_index)
    )

    # Max/min position over last 24h
    high_24h = df["high"].rolling(window=24 * bars_per_hour, min_periods=24 * bars_per_hour).max()
    low_24h = df["low"].rolling(window=24 * bars_per_hour, min_periods=24 * bars_per_hour).min()
    high_resampled = high_24h.resample("1D").last().reindex(daily_index)
    low_resampled = low_24h.resample("1D").last().reindex(daily_index)
    day_close = close.resample("1D").last().reindex(daily_index)
    range_size = (high_resampled - low_resampled).replace(0, np.nan)
    feats["intra_max_pos"] = (day_close - low_resampled) / range_size
    feats["intra_min_pos"] = (high_resampled - day_close) / range_size

    # VWAP deviation
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical * volume
    daily_pv = pv.resample("1D").sum().reindex(daily_index)
    daily_volume = volume.resample("1D").sum().replace(0, np.nan).reindex(daily_index)
    daily_vwap = daily_pv / daily_volume
    feats["vwap_deviation"] = day_close / daily_vwap.replace(0, np.nan) - 1

    # Overnight return: close 00:00 vs previous day close 00:00 is just daily return.
    # Here we define overnight as first 5m of the day vs last close of prior day.
    first_5m_open = df["open"].resample("1D").first().reindex(daily_index)
    prev_close = close.resample("1D").last().shift(1).reindex(daily_index)
    feats["overnight_return"] = first_5m_open / prev_close.replace(0, np.nan) - 1

    return feats


def build_pair_features(pair):
    """Build feature DataFrame for a single pair."""
    df_5m = load_5m(pair)
    daily = build_daily_ohlcv(df_5m)
    feats = compute_daily_features(daily)
    intra = compute_intraday_features(df_5m, daily.index)
    feats = feats.join(intra)
    return feats


def prepare_all_features():
    files = sorted(DATA_DIR.glob("*_5m.csv"))
    pairs = [f.stem.replace("_5m", "") for f in files]
    print(f"Found {len(pairs)} pairs: {pairs}")

    all_feats = {}
    for pair in pairs:
        try:
            feats = build_pair_features(pair)
            if len(feats) > 200:
                all_feats[pair] = feats
                print(f"  {pair}: {len(feats)} daily rows, {len(feats.columns)} features")
            else:
                print(f"  {pair}: skipped, only {len(feats)} rows")
        except Exception as e:
            print(f"  {pair}: error building features: {e}")

    return all_feats


# ---------------------------------------------------------------------------
# Cross-pair / market features
# ---------------------------------------------------------------------------
def add_market_features(all_feats, btc_col="btcusdt"):
    """Add BTC and average market features to each pair's feature frame."""
    dates = sorted(set().union(*[df.index for df in all_feats.values()]))
    market_index = pd.DatetimeIndex(dates)

    # BTC features
    btc_returns = {}
    if btc_col in all_feats:
        btc = all_feats[btc_col]
        for w in [1, 3, 5]:
            btc_returns[f"btc_return_{w}d"] = btc["close"].pct_change(w).reindex(market_index)
        for w in [5, 10]:
            btc_returns[f"btc_volatility_{w}d"] = (
                np.log(btc["close"] / btc["close"].shift(1))
                .rolling(w, min_periods=w)
                .std()
                .reindex(market_index)
            )

    # Market returns
    pair_returns_1d = pd.DataFrame(index=market_index)
    pair_returns_5d = pd.DataFrame(index=market_index)
    for pair, df in all_feats.items():
        pair_returns_1d[pair] = df["close"].pct_change(1).reindex(market_index)
        pair_returns_5d[pair] = df["close"].pct_change(5).reindex(market_index)

    market_mean_1d = pair_returns_1d.mean(axis=1)
    market_mean_5d = pair_returns_5d.mean(axis=1)
    num_up_1d = (pair_returns_1d > 0).sum(axis=1)
    num_down_1d = (pair_returns_1d < 0).sum(axis=1)
    num_valid_1d = pair_returns_1d.notna().sum(axis=1).replace(0, np.nan)
    pct_up_1d = num_up_1d / num_valid_1d

    result = {}
    for pair, df in all_feats.items():
        f = df.copy()
        # BTC features
        for k, v in btc_returns.items():
            f[k] = v.reindex(f.index)
        # Relative strength
        f["relative_strength_1d"] = f["return_1d"] - f["btc_return_1d"]
        f["relative_strength_5d"] = f["return_5d"] - f["btc_return_5d"]
        # Market features
        f["market_return_1d"] = market_mean_1d.reindex(f.index)
        f["market_return_5d"] = market_mean_5d.reindex(f.index)
        f["market_pct_up_1d"] = pct_up_1d.reindex(f.index)
        result[pair] = f

    return result


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def get_model(n_estimators=200):
    """Return a LightGBM regressor (fallback to GradientBoostingRegressor)."""
    try:
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            objective="regression",
            n_estimators=n_estimators,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=16,
            subsample=0.7,
            colsample_bytree=0.7,
            random_state=42,
            # n_jobs=-1 is requested, but on this machine all-core parallelism
            # severely slows LightGBM 4.6.0.  A small thread pool is faster.
            n_jobs=4,
            reg_alpha=0.5,
            reg_lambda=1.0,
            verbose=-1,
        )
    except Exception:
        from sklearn.ensemble import GradientBoostingRegressor
        print("LightGBM unavailable, falling back to GradientBoostingRegressor")
        return GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
        )


def feature_columns(df):
    exclude = set(PAIR_COLS) | {
        "target", "future_return", "future_open", "future_close",
        "pair", "pred_return", "direction", "abs_pred",
    }
    cols = [c for c in df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    return cols


# ---------------------------------------------------------------------------
# Walk-forward backtest
# ---------------------------------------------------------------------------
def run_walkforward_backtest(all_feats, min_train_days=90, start_date="2026-01-01",
                             end_date="2026-12-31", n_estimators=200,
                             train_lookback_days=252):
    """Daily-retrained walk-forward predictions (shared across configs).

    Training uses a rolling lookback window (default 252 days) ending the
    day before the trade date.  A rolling window lets the model adapt to
    regime changes (e.g., the 2026 bear market) and avoids the strong
    bull-market bias of an ever-growing training set.
    """
    pairs = sorted(all_feats.keys())

    # Prepare per-pair frames with target and future return
    pair_frames = {}
    for pair in pairs:
        df = all_feats[pair].copy()
        df["target"] = df["close"].shift(-1) / df["close"] - 1
        df["future_return"] = df["target"]
        df["future_open"] = df["open"].shift(-1)
        df["future_close"] = df["close"].shift(-1)
        df["pair"] = pair
        pair_frames[pair] = df

    full_index = pd.DatetimeIndex(sorted(set().union(*[df.index for df in pair_frames.values()])))
    trade_dates = pd.date_range(start=start_date, end=end_date, freq="D")
    trade_dates = [d for d in trade_dates if d in full_index]

    cols = feature_columns(pair_frames[pairs[0]])

    predictions = []
    feature_importance = None
    model_uses = 0

    for i, trade_date in enumerate(trade_dates):
        signal_date = trade_date - pd.Timedelta(days=1)
        train_end = signal_date
        train_start = train_end - pd.Timedelta(days=train_lookback_days)

        # Training set: rolling lookback window ending at signal_date
        train_rows = []
        for pair in pairs:
            df = pair_frames[pair]
            train = df.loc[(df.index >= train_start) & (df.index <= train_end)]
            train = train.dropna(subset=cols + ["target"])
            if len(train) >= 30:
                train_rows.append(train)

        if not train_rows:
            continue
        train_df = pd.concat(train_rows)
        if len(train_df) < min_train_days:
            continue

        X_train = train_df[cols].fillna(0).values
        y_train = train_df["target"].astype(float).values

        # Skip if no variation in target
        if np.std(y_train) < 1e-12:
            continue

        if i == 0 or (i + 1) % 30 == 0:
            print(f"  [{i+1}/{len(trade_dates)}] Training for {trade_date.strftime('%Y-%m-%d')} on {len(train_df):,} samples...")

        model = get_model(n_estimators=n_estimators)
        model.fit(X_train, y_train)

        try:
            imp = model.feature_importances_
            if feature_importance is None:
                feature_importance = np.zeros(len(cols))
            feature_importance += imp
            model_uses += 1
        except Exception:
            pass

        # Prediction rows: features at signal_date
        predict_rows = []
        for pair in pairs:
            pframe = pair_frames[pair]
            pred = pframe.loc[pframe.index == signal_date]
            if not pred.empty:
                predict_rows.append(pred)
        if not predict_rows:
            continue
        predict_df = pd.concat(predict_rows)
        X_pred = predict_df[cols].fillna(0).values
        pred_returns = model.predict(X_pred)

        for idx, (_, row) in enumerate(predict_df.iterrows()):
            pair_name = row["pair"]
            pf = pair_frames[pair_name]
            price_row = pf.loc[pf.index == trade_date, ["future_open", "future_close"]]
            if price_row.empty:
                continue
            predictions.append({
                "date": trade_date,
                "pair": pair_name,
                "pred_return": pred_returns[idx],
                "open": price_row["future_open"].iloc[0],
                "close": price_row["future_close"].iloc[0],
            })

    pred_df = pd.DataFrame(predictions)
    if not pred_df.empty:
        pred_df = pred_df.set_index(["date", "pair"])

    if feature_importance is not None and model_uses > 0:
        feature_importance = feature_importance / model_uses
        imp_series = pd.Series(feature_importance, index=cols).sort_values(ascending=False)
    else:
        imp_series = None

    return pred_df, imp_series


def evaluate_predictions(pred_df, top_k=3, threshold=0.005, leverage=1.0):
    """Turn predictions into daily portfolio returns with long/short signals."""
    if pred_df.empty:
        return None

    pred_df = pred_df.reset_index()
    daily_results = []

    for date, group in pred_df.groupby("date"):
        group = group.dropna(subset=["open", "close", "pred_return"])
        if group.empty:
            daily_results.append(_empty_day(date))
            continue

        # Select top-K by absolute predicted return
        group["abs_pred"] = group["pred_return"].abs()
        selected = group.sort_values("abs_pred", ascending=False).head(top_k)

        # Apply threshold
        selected = selected[selected["abs_pred"] >= threshold]

        if selected.empty:
            daily_results.append(_empty_day(date))
            continue

        weight = 1.0 / len(selected)
        day_ret = 0.0
        gross_pnl = 0.0
        long_trades = 0
        short_trades = 0
        win_trades = 0
        loss_trades = 0
        trade_pnls = []

        for _, row in selected.iterrows():
            direction = 1 if row["pred_return"] > 0 else -1
            net_ret = trade_return(direction, row["open"], row["close"])
            trade_pnl = net_ret  # net_ret is raw return after costs

            if direction == 1:
                long_trades += 1
            else:
                short_trades += 1

            if trade_pnl > 0:
                win_trades += 1
            elif trade_pnl < 0:
                loss_trades += 1

            day_ret += weight * net_ret
            gross_pnl += trade_pnl
            trade_pnls.append({
                "pair": row["pair"],
                "direction": "LONG" if direction == 1 else "SHORT",
                "pred": row["pred_return"],
                "pnl": trade_pnl,
            })

        # Apply leverage to the raw portfolio return
        day_ret = leverage * day_ret
        daily_results.append({
            "date": date,
            "return": day_ret,
            "trades": len(selected),
            "long_trades": long_trades,
            "short_trades": short_trades,
            "win_trades": win_trades,
            "loss_trades": loss_trades,
            "gross_pnl": gross_pnl,
            "selected_pairs": ",".join(f"{t['pair']}({t['direction']})" for t in trade_pnls),
        })

    result_df = pd.DataFrame(daily_results).set_index("date")
    result_df["cum_return"] = (1 + result_df["return"]).cumprod()
    result_df["peak"] = result_df["cum_return"].cummax()
    result_df["drawdown"] = (result_df["cum_return"] - result_df["peak"]) / result_df["peak"]
    return result_df


def _empty_day(date):
    return {
        "date": date,
        "return": 0.0,
        "trades": 0,
        "long_trades": 0,
        "short_trades": 0,
        "win_trades": 0,
        "loss_trades": 0,
        "gross_pnl": 0.0,
        "selected_pairs": "",
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(result):
    if result is None:
        return {}
    df = result["daily"]
    if df.empty:
        return {}

    total_return = df["cum_return"].iloc[-1] - 1.0
    monthly = df["return"].resample("ME").apply(lambda x: (1 + x).prod() - 1)
    avg_monthly = monthly.mean()
    avg_trades = df["trades"].mean()

    long_total = int(df["long_trades"].sum())
    short_total = int(df["short_trades"].sum())
    win_total = int(df["win_trades"].sum())
    loss_total = int(df["loss_trades"].sum())
    total_signed = long_total + short_total
    win_rate = 100 * win_total / total_signed if total_signed > 0 else 0

    # Profit factor from individual trade PnLs approximation
    day_wins = df[df["gross_pnl"] > 0]["gross_pnl"]
    day_losses = df[df["gross_pnl"] < 0]["gross_pnl"]
    profit_factor = (
        day_wins.sum() / abs(day_losses.sum())
        if not day_losses.empty and day_losses.sum() != 0 else np.inf
    )

    max_dd = 100 * df["drawdown"].min()
    monthly_sharpe = (
        monthly.mean() / monthly.std() * np.sqrt(12)
        if monthly.std() > 0 and not np.isnan(monthly.std()) else 0
    )

    return {
        "total_return_pct": total_return * 100,
        "avg_monthly_return_pct": avg_monthly * 100,
        "avg_trades_per_day": avg_trades,
        "long_trades": long_total,
        "short_trades": short_total,
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown_pct": max_dd,
        "sharpe_monthly": monthly_sharpe,
        "monthly": monthly,
    }


def print_result(name, result):
    metrics = compute_metrics(result)
    if not metrics:
        print(f"\n{name}: NO TRADES")
        return

    print(f"\n{'='*70}")
    print(name)
    print(f"{'='*70}")
    print(f"Total return 2026:        {metrics['total_return_pct']:.2f}%")
    print(f"Average monthly return:   {metrics['avg_monthly_return_pct']:.2f}%/mo")
    print(f"Average trades per day:   {metrics['avg_trades_per_day']:.2f}")
    print(f"Long trades / Short trades: {metrics['long_trades']} / {metrics['short_trades']}")
    print(f"Win rate:                 {metrics['win_rate_pct']:.1f}%")
    print(f"Profit factor:            {metrics['profit_factor']:.2f}")
    print(f"Max drawdown:             {metrics['max_drawdown_pct']:.2f}%")
    print(f"Sharpe ratio (monthly):   {metrics['sharpe_monthly']:.2f}")

    if result["importance"] is not None:
        print("\nTop 20 feature importances:")
        imp = result["importance"]
        total = imp.sum()
        if total > 0:
            imp = imp / total
        for feat, val in imp.head(20).items():
            print(f"  {feat:35s} {val*100:6.2f}%")

    print("\nMonthly breakdown:")
    monthly = metrics["monthly"]
    for date, ret in monthly.items():
        print(f"  {date.strftime('%Y-%m')}: {ret*100:8.2f}%")


# ---------------------------------------------------------------------------
# Baseline computations
# ---------------------------------------------------------------------------
def compute_baselines(all_feats, start_date="2026-01-01", end_date="2026-12-31"):
    """Compute buy-and-hold returns for BTC and equal-weight portfolio."""
    pairs = sorted(all_feats.keys())
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    btc_return = np.nan
    if "btcusdt" in all_feats:
        btc = all_feats["btcusdt"]
        btc_start = btc.loc[btc.index >= start_ts, "close"]
        btc_end = btc.loc[btc.index <= end_ts, "close"]
        if not btc_start.empty and not btc_end.empty:
            btc_return = btc_end.iloc[-1] / btc_start.iloc[0] - 1

    # Equal-weight portfolio buy-and-hold
    individual_rets = []
    for pair in pairs:
        df = all_feats[pair]
        start_prices = df.loc[df.index >= start_ts, "close"]
        end_prices = df.loc[df.index <= end_ts, "close"]
        if not start_prices.empty and not end_prices.empty:
            individual_rets.append(end_prices.iloc[-1] / start_prices.iloc[0] - 1)
    eq_return = np.mean(individual_rets) if individual_rets else np.nan

    return btc_return * 100, eq_return * 100


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    N_ESTIMATORS = 200

    print("=" * 70)
    print("ML 5-minute LONG/SHORT daily crypto pipeline")
    print(f"Daily retraining | LightGBM regressor trees: {N_ESTIMATORS}")
    print("=" * 70)

    print("Building features...")
    all_feats = prepare_all_features()
    all_feats = add_market_features(all_feats, btc_col="btcusdt")
    print(f"\nTotal pairs after market feature merge: {len(all_feats)}")

    print("\nRunning daily-retrained walk-forward predictions (shared across configs)...")
    pred_df, imp_series = run_walkforward_backtest(
        all_feats,
        n_estimators=N_ESTIMATORS,
    )

    configs = [
        ("Top-3 pairs, threshold 0.5%", {"top_k": 3, "threshold": 0.005, "leverage": 1.0}),
        ("Top-3 pairs, threshold 0.3%", {"top_k": 3, "threshold": 0.003, "leverage": 1.0}),
        ("Top-5 pairs, threshold 0.5%", {"top_k": 5, "threshold": 0.005, "leverage": 1.0}),
        ("Top-3 pairs, threshold 1.0%", {"top_k": 3, "threshold": 0.010, "leverage": 1.0}),
        ("Top-3 pairs, threshold 0.5%, leverage 2x", {"top_k": 3, "threshold": 0.005, "leverage": 2.0}),
        ("Top-1 pair, threshold 0.5%", {"top_k": 1, "threshold": 0.005, "leverage": 1.0}),
    ]

    for name, cfg in configs:
        print(f"\n{'#'*70}")
        print(f"Configuration: {name}")
        print(f"{'#'*70}")
        daily = evaluate_predictions(
            pred_df,
            top_k=cfg["top_k"],
            threshold=cfg["threshold"],
            leverage=cfg["leverage"],
        )
        result = {
            "daily": daily,
            "importance": imp_series,
            "params": cfg,
        }
        print_result(name, result)

    # Baselines
    btc_pct, eq_pct = compute_baselines(all_feats)
    print(f"\n{'='*70}")
    print("Baseline comparisons (buy-and-hold 2026)")
    print(f"{'='*70}")
    print(f"Buy-and-hold BTC:              {btc_pct:+.2f}%")
    print(f"Buy-and-hold equal-weight:     {eq_pct:+.2f}%")


if __name__ == "__main__":
    main()
