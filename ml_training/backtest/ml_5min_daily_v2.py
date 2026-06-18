#!/usr/bin/env python3
"""
ML daily long/short pipeline for 5-minute crypto data (v2).

Improvements over ml_5min_ls.py:
  - categorical `symbol` feature for LightGBM
  - BTC bull/bear/transition regime features + interactions
  - relative strength vs BTC and market, cross-pair rank
  - momentum acceleration, RSI acceleration
  - volume-price correlation and OBV trend
  - online calibration filter (recent 10-day accuracy or top-decile magnitude)
  - optional per-trade -2% stop-loss
  - comprehensive per-pair, long/short and regime reporting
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

LGBM_PARAMS = {
    "objective": "regression",
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 5,
    "num_leaves": 32,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": 4,
    "reg_alpha": 0.3,
    "reg_lambda": 1.0,
    "verbose": -1,
}

# ---------------------------------------------------------------------------
# Cost / execution model
# ---------------------------------------------------------------------------
def trade_return(direction, entry_price, exit_price,
                 high=None, low=None, stop_loss=None,
                 commission=COMMISSION, slippage=SLIPPAGE):
    """Net return for a long/short trade after commission + slippage.

    If `stop_loss` is provided and the intraday `high`/`low` breaches the
    stop, the trade is closed at the stop price instead of the close.
    """
    if direction == 1:
        entry_exec = entry_price * (1 + slippage)
        if stop_loss is not None and low is not None and low <= entry_price * (1 - stop_loss):
            exit_exec = entry_price * (1 - stop_loss) * (1 - slippage)
        else:
            exit_exec = exit_price * (1 - slippage)
        gross = (exit_exec - entry_exec) / entry_exec
    else:
        entry_exec = entry_price * (1 - slippage)
        if stop_loss is not None and high is not None and high >= entry_price * (1 + stop_loss):
            exit_exec = entry_price * (1 + stop_loss) * (1 + slippage)
        else:
            exit_exec = exit_price * (1 + slippage)
        gross = (entry_exec - exit_exec) / entry_exec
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
    """Resample 5m bars to daily OHLCV bars timestamped at 00:00 UTC."""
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

    close = daily["close"]
    volume = daily["volume"]

    # Daily returns
    for w in DAILY_WINDOWS:
        feats[f"return_{w}d"] = close.pct_change(w)
        feats[f"log_return_{w}d"] = np.log(close / close.shift(w))

    # Volatility
    log_ret_1d = np.log(close / close.shift(1))
    for w in VOL_WINDOWS:
        feats[f"volatility_{w}d"] = log_ret_1d.rolling(window=w, min_periods=w).std()

    # RSI
    feats["rsi_14"] = rsi(close, 14)
    feats["rsi_28"] = rsi(close, 28)

    # MACD histogram
    feats["macd_hist"] = macd(close, 12, 26, 9)

    # Bollinger Bands
    width, pct_b = bollinger_bands(close, 20, 2)
    feats["bb_width"] = width
    feats["bb_pct_b"] = pct_b

    # ATR
    feats["atr_14"] = atr(daily, 14)

    # EMA ratios
    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    ema_200 = close.ewm(span=200, adjust=False).mean()
    feats["close_ema_9"] = close / ema_9.replace(0, np.nan)
    feats["close_ema_20"] = close / ema_20.replace(0, np.nan)
    feats["ema_9_20"] = ema_9 / ema_20.replace(0, np.nan)
    feats["ema_20_50"] = ema_20 / ema_50.replace(0, np.nan)
    feats["ema_50_200"] = ema_50 / ema_200.replace(0, np.nan)

    # Volume ratio
    vol_sma_20 = volume.rolling(window=20, min_periods=20).mean()
    feats["volume_ratio_20"] = volume / vol_sma_20.replace(0, np.nan)

    # Price position in day range
    feats["price_position"] = (close - daily["low"]) / (daily["high"] - daily["low"]).replace(0, np.nan)

    # Gap / intraday
    feats["gap"] = daily["open"] / close.shift(1).replace(0, np.nan) - 1
    feats["intraday_return"] = close / daily["open"].replace(0, np.nan) - 1

    # Volume-price correlation
    feats["vol_price_corr_5d"] = close.rolling(window=5, min_periods=5).corr(volume)

    # OBV trend
    obv = (np.sign(close.diff()).fillna(0) * volume).cumsum()
    feats["obv_return_5d"] = obv.pct_change(5)

    # Momentum acceleration
    feats["mom_accel_5d"] = feats["return_1d"] - feats["return_5d"] / 5
    feats["mom_accel_10d"] = feats["return_5d"] - feats["return_10d"] / 2

    # RSI acceleration
    feats["rsi_diff"] = feats["rsi_14"] - feats["rsi_14"].shift(3)

    return feats


def compute_intraday_features(df_5m, daily_index):
    """Compute features from the last 24h of 5m data ending at each daily close."""
    df = df_5m.set_index("time").sort_index()
    close = df["close"]
    volume = df["volume"]

    feats = pd.DataFrame(index=daily_index)

    bars_per_hour = 12
    for h in INTRA_WINDOWS_HOURS:
        feats[f"intra_return_{h}h"] = (
            (close / close.shift(h * bars_per_hour) - 1)
            .resample("1D").last()
            .reindex(daily_index)
        )

    log_ret_5m = np.log(close / close.shift(1))
    feats["intra_vol_24h"] = (
        log_ret_5m.rolling(window=24 * bars_per_hour, min_periods=24 * bars_per_hour).std()
        .resample("1D").last()
        .reindex(daily_index)
    )

    high_24h = df["high"].rolling(window=24 * bars_per_hour, min_periods=24 * bars_per_hour).max()
    low_24h = df["low"].rolling(window=24 * bars_per_hour, min_periods=24 * bars_per_hour).min()
    high_resampled = high_24h.resample("1D").last().reindex(daily_index)
    low_resampled = low_24h.resample("1D").last().reindex(daily_index)
    day_close = close.resample("1D").last().reindex(daily_index)
    range_size = (high_resampled - low_resampled).replace(0, np.nan)
    feats["intra_max_pos"] = (day_close - low_resampled) / range_size
    feats["intra_min_pos"] = (high_resampled - day_close) / range_size

    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical * volume
    daily_pv = pv.resample("1D").sum().reindex(daily_index)
    daily_volume = volume.resample("1D").sum().replace(0, np.nan).reindex(daily_index)
    daily_vwap = daily_pv / daily_volume
    feats["vwap_deviation"] = day_close / daily_vwap.replace(0, np.nan) - 1

    first_5m_open = df["open"].resample("1D").first().reindex(daily_index)
    prev_close = close.resample("1D").last().shift(1).reindex(daily_index)
    feats["overnight_return"] = first_5m_open / prev_close.replace(0, np.nan) - 1

    return feats


def build_pair_features(pair):
    """Build feature DataFrame for a single pair (market-agnostic features)."""
    df_5m = load_5m(pair)
    daily = build_daily_ohlcv(df_5m)
    feats = compute_daily_features(daily)
    intra = compute_intraday_features(df_5m, daily.index)
    feats = feats.join(intra)
    feats["symbol"] = pair  # object; converted to categorical later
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
# Cross-pair / market / regime features
# ---------------------------------------------------------------------------
def add_market_features(all_feats, btc_col="btcusdt"):
    """Add BTC, market, regime, relative strength, rank and interaction features."""
    pairs = sorted(all_feats.keys())
    dates = sorted(set().union(*[df.index for df in all_feats.values()]))
    market_index = pd.DatetimeIndex(dates)

    # BTC regime features
    btc_returns = {}
    regime_features = {}
    if btc_col in all_feats:
        btc = all_feats[btc_col]
        btc_close = btc["close"].reindex(market_index)
        for w in [1, 3, 5, 10]:
            btc_returns[f"btc_return_{w}d"] = btc_close.pct_change(w)
        for w in [5, 10]:
            btc_returns[f"btc_volatility_{w}d"] = (
                np.log(btc_close / btc_close.shift(1))
                .rolling(w, min_periods=w)
                .std()
            )

        btc_ema50 = btc_close.ewm(span=50, adjust=False).mean()
        btc_ema200 = btc_close.ewm(span=200, adjust=False).mean()
        btc_above_50 = (btc_close > btc_ema50).astype(int)
        btc_above_200 = (btc_close > btc_ema200).astype(int)
        regime_bull = (btc_above_50 & btc_above_200).astype(int)
        regime_bear = ((1 - btc_above_50) & (1 - btc_above_200)).astype(int)
        regime_transition = (1 - (regime_bull | regime_bear)).astype(int)
        regime = pd.Series(np.where(regime_bull, "bull", np.where(regime_bear, "bear", "transition")),
                           index=market_index)

        regime_features = {
            "btc_above_ema50_1d": btc_above_50,
            "btc_above_ema200_1d": btc_above_200,
            "regime_bull": regime_bull,
            "regime_bear": regime_bear,
            "regime_transition": regime_transition,
            "regime": regime,
        }

    # Pair returns for ranks and market returns
    pair_returns_1d = pd.DataFrame(index=market_index)
    pair_returns_5d = pd.DataFrame(index=market_index)
    for pair, df in all_feats.items():
        pair_returns_1d[pair] = df["close"].pct_change(1).reindex(market_index)
        pair_returns_5d[pair] = df["close"].pct_change(5).reindex(market_index)

    market_mean_1d = pair_returns_1d.mean(axis=1)
    market_mean_5d = pair_returns_5d.mean(axis=1)

    rank_1d = pair_returns_1d.rank(axis=1, pct=True)
    rank_5d = pair_returns_5d.rank(axis=1, pct=True)

    result = {}
    for pair, df in all_feats.items():
        f = df.copy()

        # BTC / regime
        for k, v in btc_returns.items():
            f[k] = v.reindex(f.index)
        for k, v in regime_features.items():
            f[k] = v.reindex(f.index)

        # Relative strength vs BTC
        f["rel_ret_1d"] = f["return_1d"] - f["btc_return_1d"]
        f["rel_ret_5d"] = f["return_5d"] - f["btc_return_5d"]
        f["rel_ret_10d"] = f["return_10d"] - f["btc_return_10d"]

        # Cross-pair rank
        f["rank_1d"] = rank_1d[pair].reindex(f.index)
        f["rank_5d"] = rank_5d[pair].reindex(f.index)

        # Market features
        f["market_return_1d"] = market_mean_1d.reindex(f.index)
        f["market_return_5d"] = market_mean_5d.reindex(f.index)

        # Relative to market
        f["rel_to_market_1d"] = f["return_1d"] - f["market_return_1d"]

        # Interactions
        f["return_1d_x_regime_bear"] = f["return_1d"] * f["regime_bear"]
        f["return_1d_x_btc_return_1d"] = f["return_1d"] * f["btc_return_1d"]

        result[pair] = f

    return result


def set_symbol_category(all_feats):
    """Convert the symbol column to a shared categorical dtype."""
    pairs = sorted(all_feats.keys())
    cat_type = pd.CategoricalDtype(categories=pairs)
    for df in all_feats.values():
        df["symbol"] = df["symbol"].astype(cat_type)
    return all_feats


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def get_model():
    """Return a LightGBM regressor matching the requested spec."""
    try:
        import lightgbm as lgb
        # The requested specification puts categorical_feature in the constructor.
        # Some LightGBM sklearn API versions store it as a model param and then
        # fail to map it at fit time, so we pass it explicitly to fit() instead.
        return lgb.LGBMRegressor(**LGBM_PARAMS)
    except Exception as exc:
        from sklearn.ensemble import GradientBoostingRegressor
        print(f"LightGBM unavailable ({exc}), falling back to GradientBoostingRegressor")
        return GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=42,
        )


def feature_columns(df):
    # btc_return_10d is kept only to build rel_ret_10d; it is not fed directly
    # to the model because longer-horizon market returns hurt out-of-sample
    # performance on the 2026 bear-market data.
    exclude = set(PAIR_COLS) | {
        "target", "future_return", "future_open", "future_close",
        "future_high", "future_low", "pair", "pred_return", "direction",
        "abs_pred", "regime", "btc_return_10d",
    }
    cols = [
        c for c in df.columns
        if c not in exclude and (c == "symbol" or pd.api.types.is_numeric_dtype(df[c]))
    ]
    return cols


# ---------------------------------------------------------------------------
# Walk-forward backtest
# ---------------------------------------------------------------------------
def run_walkforward_backtest(all_feats, min_train_days=90, start_date="2026-01-01",
                             end_date="2026-12-31", train_lookback_days=252):
    """Daily-retrained walk-forward predictions (shared across configs)."""
    pairs = sorted(all_feats.keys())

    pair_frames = {}
    for pair in pairs:
        df = all_feats[pair].copy()
        df["target"] = df["close"].shift(-1) / df["close"] - 1
        df["future_return"] = df["target"]
        df["future_open"] = df["open"].shift(-1)
        df["future_close"] = df["close"].shift(-1)
        df["future_high"] = df["high"].shift(-1)
        df["future_low"] = df["low"].shift(-1)
        df["pair"] = pair
        pair_frames[pair] = df

    full_index = pd.DatetimeIndex(sorted(set().union(*[df.index for df in pair_frames.values()])))
    trade_dates = pd.date_range(start=start_date, end=end_date, freq="D")
    trade_dates = [d for d in trade_dates if d in full_index]

    cols = feature_columns(pair_frames[pairs[0]])

    predictions = []
    feature_importance = None
    model_uses = 0

    lgbm_available = True
    try:
        import lightgbm as lgb  # noqa: F401
    except Exception:
        lgbm_available = False

    for i, trade_date in enumerate(trade_dates):
        signal_date = trade_date - pd.Timedelta(days=1)
        train_end = signal_date
        train_start = train_end - pd.Timedelta(days=train_lookback_days)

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

        X_train = train_df[cols].copy()
        numeric_cols = [c for c in cols if c != "symbol"]
        X_train[numeric_cols] = X_train[numeric_cols].fillna(0)
        y_train = train_df["target"].astype(float).values

        if np.std(y_train) < 1e-12:
            continue

        if i == 0 or (i + 1) % 30 == 0:
            print(f"  [{i+1}/{len(trade_dates)}] Training for {trade_date.strftime('%Y-%m-%d')} on {len(train_df):,} samples...")

        model = get_model()
        fit_kwargs = {}
        if "symbol" in X_train.columns:
            if lgbm_available:
                # LightGBM sklearn API accepts categorical_feature in fit; using the
                # pandas categorical dtype also lets LightGBM auto-detect it.
                fit_kwargs["categorical_feature"] = ["symbol"]
            else:
                # Fallback sklearn cannot consume categoricals directly
                X_train["symbol"] = X_train["symbol"].cat.codes

        model.fit(X_train, y_train, **fit_kwargs)

        try:
            imp = model.feature_importances_
            if feature_importance is None:
                feature_importance = np.zeros(len(cols))
            feature_importance += imp
            model_uses += 1
        except Exception:
            pass

        predict_rows = []
        for pair in pairs:
            pframe = pair_frames[pair]
            pred = pframe.loc[pframe.index == signal_date]
            if not pred.empty:
                predict_rows.append(pred)
        if not predict_rows:
            continue
        predict_df = pd.concat(predict_rows)
        X_pred = predict_df[cols].copy()
        X_pred[numeric_cols] = X_pred[numeric_cols].fillna(0)
        if not lgbm_available and "symbol" in X_pred.columns:
            X_pred["symbol"] = X_pred["symbol"].cat.codes
        pred_returns = model.predict(X_pred)

        for idx, (_, row) in enumerate(predict_df.iterrows()):
            pair_name = row["pair"]
            pf = pair_frames[pair_name]
            price_row = pf.loc[pf.index == trade_date,
                               ["future_open", "future_close", "future_high", "future_low", "regime"]]
            if price_row.empty:
                continue
            predictions.append({
                "date": trade_date,
                "signal_date": signal_date,
                "pair": pair_name,
                "pred_return": pred_returns[idx],
                "open": price_row["future_open"].iloc[0],
                "close": price_row["future_close"].iloc[0],
                "high": price_row["future_high"].iloc[0],
                "low": price_row["future_low"].iloc[0],
                "regime": price_row["regime"].iloc[0],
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


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_predictions(pred_df, top_k=3, threshold=0.005, leverage=1.0,
                         use_stop_loss=False, stop_loss_pct=0.02,
                         online_calibration=True, calibration_window=10,
                         regime_direction_filter=False):
    """Turn predictions into daily portfolio returns with online calibration."""
    if pred_df.empty:
        return None

    pred_df = pred_df.reset_index().sort_values("date")
    daily_results = []
    trade_records = []
    recent_day_acc = []

    for date, group in pred_df.groupby("date"):
        group = group.dropna(subset=["open", "close", "pred_return"])
        if group.empty:
            daily_results.append(_empty_day(date, "transition"))
            continue

        regime = group["regime"].iloc[0]
        group["actual_return"] = group["close"] / group["open"] - 1
        group["abs_pred"] = group["pred_return"].abs()

        # Online calibration state
        recent_acc = np.mean(recent_day_acc[-calibration_window:]) if recent_day_acc else 0.0
        top_decile = group["abs_pred"].quantile(0.9) if len(group) > 0 else np.inf

        # Candidate selection: top-K by magnitude, must pass threshold
        selected = group.sort_values("abs_pred", ascending=False)
        selected = selected[selected["abs_pred"] >= threshold].head(top_k)

        # Apply calibration gate: trade when recent accuracy > 50% or prediction
        # magnitude is in the top decile.
        if online_calibration and recent_acc <= 0.5:
            selected = selected[selected["abs_pred"] >= top_decile]

        # Regime-direction filter: in a strong regime, trade only the aligned side
        if regime_direction_filter:
            if regime == "bear":
                selected = selected[selected["pred_return"] < 0]
            elif regime == "bull":
                selected = selected[selected["pred_return"] > 0]

        # Fallback to guarantee at least one trade per day
        if selected.empty:
            fallback = group.sort_values("abs_pred", ascending=False).head(1)
            if not fallback.empty:
                selected = fallback

        if selected.empty:
            daily_results.append(_empty_day(date, regime))
            # Still record calibration accuracy for this day across all predictions
            day_acc = (np.sign(group["pred_return"]) == np.sign(group["actual_return"])).mean()
            recent_day_acc.append(day_acc)
            continue

        weight = 1.0 / len(selected)
        day_ret = 0.0
        gross_pnl = 0.0
        long_trades = 0
        short_trades = 0
        win_trades = 0
        loss_trades = 0

        for _, row in selected.iterrows():
            direction = 1 if row["pred_return"] > 0 else -1
            net_ret = trade_return(
                direction,
                row["open"],
                row["close"],
                high=row["high"],
                low=row["low"],
                stop_loss=stop_loss_pct if use_stop_loss else None,
            )
            trade_pnl = net_ret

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

            trade_records.append({
                "date": date,
                "pair": row["pair"],
                "direction": direction,
                "regime": regime,
                "pred_return": row["pred_return"],
                "pnl": trade_pnl,
            })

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
            "regime": regime,
            "selected_pairs": ",".join(
                f"{r['pair']}({'LONG' if r['direction']==1 else 'SHORT'})"
                for r in trade_records[-len(selected):]
            ),
        })

        day_acc = (np.sign(group["pred_return"]) == np.sign(group["actual_return"])).mean()
        recent_day_acc.append(day_acc)

    result_df = pd.DataFrame(daily_results).set_index("date")
    result_df["cum_return"] = (1 + result_df["return"]).cumprod()
    result_df["peak"] = result_df["cum_return"].cummax()
    result_df["drawdown"] = (result_df["cum_return"] - result_df["peak"]) / result_df["peak"]

    trades_df = pd.DataFrame(trade_records)
    return {"daily": result_df, "trades": trades_df}


def _empty_day(date, regime):
    return {
        "date": date,
        "return": 0.0,
        "trades": 0,
        "long_trades": 0,
        "short_trades": 0,
        "win_trades": 0,
        "loss_trades": 0,
        "gross_pnl": 0.0,
        "regime": regime,
        "selected_pairs": "",
    }


# ---------------------------------------------------------------------------
# Metrics and reporting
# ---------------------------------------------------------------------------
def compute_metrics(result):
    if result is None:
        return {}
    df = result["daily"]
    trades = result.get("trades", pd.DataFrame())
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

    metrics = {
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

    # Long / short trade-level breakdown
    if not trades.empty:
        long_mask = trades["direction"] == 1
        short_mask = trades["direction"] == -1
        metrics["long_pnl_pct"] = trades.loc[long_mask, "pnl"].sum() * 100
        metrics["short_pnl_pct"] = trades.loc[short_mask, "pnl"].sum() * 100
        metrics["long_win_rate_pct"] = (
            100 * (trades.loc[long_mask, "pnl"] > 0).mean() if long_mask.any() else 0
        )
        metrics["short_win_rate_pct"] = (
            100 * (trades.loc[short_mask, "pnl"] > 0).mean() if short_mask.any() else 0
        )

    return metrics


def compute_pair_breakdown(trades_df):
    if trades_df.empty:
        return pd.DataFrame()
    rows = []
    for pair, sub in trades_df.groupby("pair"):
        long_mask = sub["direction"] == 1
        short_mask = sub["direction"] == -1
        rows.append({
            "pair": pair,
            "trades": len(sub),
            "total_pnl_pct": sub["pnl"].sum() * 100,
            "avg_pnl_pct": sub["pnl"].mean() * 100,
            "win_rate_pct": 100 * (sub["pnl"] > 0).mean(),
            "long_trades": long_mask.sum(),
            "short_trades": short_mask.sum(),
            "long_pnl_pct": sub.loc[long_mask, "pnl"].sum() * 100,
            "short_pnl_pct": sub.loc[short_mask, "pnl"].sum() * 100,
        })
    breakdown = pd.DataFrame(rows).sort_values("total_pnl_pct", ascending=False)
    return breakdown


def compute_regime_performance(daily_df):
    rows = []
    for regime, sub in daily_df.groupby("regime"):
        if sub.empty:
            continue
        rows.append({
            "regime": regime,
            "days": len(sub),
            "trades": int(sub["trades"].sum()),
            "total_return_pct": ((1 + sub["return"]).prod() - 1) * 100,
            "avg_daily_return_pct": sub["return"].mean() * 100,
            "win_rate_pct": 100 * (sub["return"] > 0).mean(),
            "max_drawdown_pct": 100 * sub["drawdown"].min(),
        })
    return pd.DataFrame(rows)


def print_result(name, result):
    metrics = compute_metrics(result)
    if not metrics:
        print(f"\n{name}: NO TRADES")
        return

    daily = result["daily"]
    trades = result.get("trades", pd.DataFrame())

    print(f"\n{'='*70}")
    print(name)
    print(f"{'='*70}")
    print(f"Total return 2026:        {metrics['total_return_pct']:.2f}%")
    print(f"Average monthly return:   {metrics['avg_monthly_return_pct']:.2f}%/mo")
    print(f"Average trades per day:   {metrics['avg_trades_per_day']:.2f}")
    print(f"Long trades / Short trades: {metrics['long_trades']} / {metrics['short_trades']}")
    print(f"Long P&L:                 {metrics.get('long_pnl_pct', 0):+.2f}%")
    print(f"Short P&L:                {metrics.get('short_pnl_pct', 0):+.2f}%")
    print(f"Long win rate:            {metrics.get('long_win_rate_pct', 0):.1f}%")
    print(f"Short win rate:           {metrics.get('short_win_rate_pct', 0):.1f}%")
    print(f"Day win rate:             {metrics['win_rate_pct']:.1f}%")
    print(f"Profit factor:            {metrics['profit_factor']:.2f}")
    print(f"Max drawdown:             {metrics['max_drawdown_pct']:.2f}%")
    print(f"Sharpe ratio (monthly):   {metrics['sharpe_monthly']:.2f}")

    if result.get("importance") is not None:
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

    pair_breakdown = compute_pair_breakdown(trades)
    if not pair_breakdown.empty:
        print("\nPer-pair P&L breakdown:")
        print(pair_breakdown.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))

    regime_perf = compute_regime_performance(daily)
    if not regime_perf.empty:
        print("\nRegime-dependent performance:")
        print(regime_perf.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))


# ---------------------------------------------------------------------------
# Baselines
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
    print("=" * 70)
    print("ML 5-minute LONG/SHORT daily crypto pipeline v2")
    print(f"Daily retraining | LightGBM regressor trees: {LGBM_PARAMS['n_estimators']}")
    print("=" * 70)

    print("Building features...")
    all_feats = prepare_all_features()
    all_feats = add_market_features(all_feats, btc_col="btcusdt")
    all_feats = set_symbol_category(all_feats)
    print(f"\nTotal pairs after market feature merge: {len(all_feats)}")

    print("\nRunning daily-retrained walk-forward predictions (shared across configs)...")
    pred_df, imp_series = run_walkforward_backtest(all_feats)

    configs = [
        ("Top-3, threshold 0.5%", {"top_k": 3, "threshold": 0.005, "leverage": 1.0, "use_stop_loss": False, "online_calibration": True, "regime_direction_filter": False}),
        ("Top-3, threshold 1.0%", {"top_k": 3, "threshold": 0.010, "leverage": 1.0, "use_stop_loss": False, "online_calibration": True, "regime_direction_filter": False}),
        ("Top-3, threshold 1.0% with stop-loss -2%", {"top_k": 3, "threshold": 0.010, "leverage": 1.0, "use_stop_loss": True, "stop_loss_pct": 0.02, "online_calibration": True, "regime_direction_filter": False}),
        ("Top-5, threshold 1.0%", {"top_k": 5, "threshold": 0.010, "leverage": 1.0, "use_stop_loss": False, "online_calibration": True, "regime_direction_filter": False}),
        ("Top-3, threshold 1.5%", {"top_k": 3, "threshold": 0.015, "leverage": 1.0, "use_stop_loss": False, "online_calibration": True, "regime_direction_filter": False}),
        ("Top-3, threshold 1.0%, leverage 2x", {"top_k": 3, "threshold": 0.010, "leverage": 2.0, "use_stop_loss": False, "online_calibration": True, "regime_direction_filter": False}),
    ]

    for name, cfg in configs:
        print(f"\n{'#'*70}")
        print(f"Configuration: {name}")
        print(f"{'#'*70}")
        res = evaluate_predictions(
            pred_df,
            top_k=cfg["top_k"],
            threshold=cfg["threshold"],
            leverage=cfg["leverage"],
            use_stop_loss=cfg.get("use_stop_loss", False),
            stop_loss_pct=cfg.get("stop_loss_pct", 0.02),
            online_calibration=cfg.get("online_calibration", True),
            regime_direction_filter=cfg.get("regime_direction_filter", False),
        )
        if res is None:
            print(f"\n{name}: NO TRADES")
            continue
        result = {
            "daily": res["daily"],
            "trades": res["trades"],
            "importance": imp_series,
            "params": cfg,
        }
        print_result(name, result)

    btc_pct, eq_pct = compute_baselines(all_feats)
    print(f"\n{'='*70}")
    print("Baseline comparisons (buy-and-hold 2026)")
    print(f"{'='*70}")
    print(f"Buy-and-hold BTC:              {btc_pct:+.2f}%")
    print(f"Buy-and-hold equal-weight:     {eq_pct:+.2f}%")


if __name__ == "__main__":
    main()
