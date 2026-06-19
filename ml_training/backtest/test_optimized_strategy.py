#!/usr/bin/env python3
"""Unit tests for optimized_strategy.py pure functions."""

import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "/home/rus/AIprojectFree")
from ml_training.backtest.optimized_strategy import (
    rsi,
    macd_hist,
    atr,
    bollinger_bands,
    compute_regime,
    compute_pair_features,
    get_dynamic_leverage,
    get_regime_tp,
    get_atr_sl,
    simulate_trade_with_tp_sl_trailing,
    CONFIDENCE_THRESHOLD,
    MIN_LEVERAGE,
    MAX_LEVERAGE,
    LEVERAGE_MID,
    TP_BULL,
    TP_BEAR,
    TP_TRANSITION,
    ATR_SL_MIN,
    ATR_SL_MAX,
    ATR_SL_MULTIPLIER,
    TRAILING_LOCK,
    STOP_LOSS_BASE,
    REGIME_EMA_FAST,
    REGIME_EMA_SLOW,
    HORIZON_5M,
    HORIZON_15M,
)


def _make_price_series(n=200, start=100.0, seed=42):
    rng = np.random.RandomState(seed)
    returns = rng.normal(0.001, 0.02, n)
    prices = start * np.cumprod(1 + returns)
    return pd.Series(prices)


def _make_ohlcv(n=200, seed=42):
    rng = np.random.RandomState(seed)
    close = _make_price_series(n, seed=seed)
    high = close * (1 + rng.uniform(0.001, 0.02, n))
    low = close * (1 - rng.uniform(0.001, 0.02, n))
    opn = low + (high - low) * rng.uniform(0.2, 0.8, n)
    volume = rng.uniform(100, 10000, n)
    times = pd.date_range("2025-01-01", periods=n, freq="5min")
    df = pd.DataFrame({
        "time": times, "open": opn, "high": high, "low": low,
        "close": close, "volume": volume,
    })
    return df


# ── rsi ──────────────────────────────────────────────────────────────────────

class TestRsi:
    def test_output_length(self):
        prices = _make_price_series(100)
        result = rsi(prices, 14)
        assert len(result) == 100

    def test_bounded_0_100(self):
        prices = _make_price_series(200)
        result = rsi(prices, 14)
        valid = result.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_strong_uptrend_high_rsi(self):
        rng = np.random.RandomState(0)
        base = np.linspace(100, 200, 200)
        noise = rng.normal(0, 0.5, 200)
        prices = pd.Series(base + noise)
        result = rsi(prices, 14)
        valid = result.dropna()
        assert valid.iloc[-1] > 70

    def test_strong_downtrend_low_rsi(self):
        prices = pd.Series(np.linspace(200, 100, 100))
        result = rsi(prices, 14)
        assert result.iloc[-1] < 30

    def test_flat_prices(self):
        prices = pd.Series([100.0] * 50)
        result = rsi(prices, 14)
        valid = result.dropna()
        assert (valid == 50.0).all() or valid.isna().all() or len(valid) == 0

    def test_custom_window(self):
        prices = _make_price_series(100)
        r14 = rsi(prices, 14)
        r28 = rsi(prices, 28)
        assert r14.iloc[-1] != r28.iloc[-1]


# ── macd_hist ────────────────────────────────────────────────────────────────

class TestMacdHist:
    def test_output_length(self):
        prices = _make_price_series(100)
        result = macd_hist(prices)
        assert len(result) == 100

    def test_uptrend_positive(self):
        prices = pd.Series(np.linspace(100, 200, 100))
        result = macd_hist(prices)
        assert result.iloc[-1] > 0

    def test_downtrend_negative(self):
        prices = pd.Series(np.linspace(200, 100, 100))
        result = macd_hist(prices)
        assert result.iloc[-1] < 0

    def test_flat_near_zero(self):
        prices = pd.Series([100.0] * 100)
        result = macd_hist(prices)
        assert abs(result.iloc[-1]) < 1e-6


# ── atr ──────────────────────────────────────────────────────────────────────

class TestAtr:
    def test_output_length(self):
        df = _make_ohlcv(100)
        df = df.set_index("time")
        result = atr(df, 14)
        assert len(result) == 100

    def test_positive_values(self):
        df = _make_ohlcv(100)
        df = df.set_index("time")
        result = atr(df, 14)
        valid = result.dropna()
        assert (valid > 0).all()

    def test_higher_volatility_higher_atr(self):
        df_calm = _make_ohlcv(200, seed=1)
        df_calm["high"] = df_calm["close"] * 1.001
        df_calm["low"] = df_calm["close"] * 0.999
        df_calm = df_calm.set_index("time")

        df_wild = _make_ohlcv(200, seed=1)
        df_wild["high"] = df_wild["close"] * 1.05
        df_wild["low"] = df_wild["close"] * 0.95
        df_wild = df_wild.set_index("time")

        atr_calm = atr(df_calm, 14).iloc[-1]
        atr_wild = atr(df_wild, 14).iloc[-1]
        assert atr_wild > atr_calm


# ── bollinger_bands ──────────────────────────────────────────────────────────

class TestBollingerBands:
    def test_output_lengths(self):
        prices = _make_price_series(100)
        width, pct_b = bollinger_bands(prices, 20, 2)
        assert len(width) == 100
        assert len(pct_b) == 100

    def test_width_positive(self):
        prices = _make_price_series(100)
        width, _ = bollinger_bands(prices, 20, 2)
        valid = width.dropna()
        assert (valid > 0).all()

    def test_pct_b_near_middle(self):
        prices = _make_price_series(200)
        _, pct_b = bollinger_bands(prices, 20, 2)
        valid = pct_b.dropna()
        assert valid.mean() > 0.2 and valid.mean() < 0.8


# ── compute_regime ───────────────────────────────────────────────────────────

class TestComputeRegime:
    def _make_btc_df(self, n=300, trend="up"):
        if trend == "up":
            close = np.linspace(100, 300, n)
        elif trend == "down":
            close = np.linspace(300, 100, n)
        else:
            rng = np.random.RandomState(42)
            close = 100 + np.cumsum(rng.normal(0, 1, n))
        times = pd.date_range("2025-01-01", periods=n, freq="5min")
        df = pd.DataFrame({"close": close}, index=times)
        return df

    def test_returns_four_outputs(self):
        df = self._make_btc_df()
        result = compute_regime(df)
        assert len(result) == 4

    def test_strong_uptrend_bull(self):
        df = self._make_btc_df(300, "up")
        regime, rb, rbr, rt = compute_regime(df)
        assert regime.iloc[-1] == "bull"

    def test_strong_downtrend_bear(self):
        df = self._make_btc_df(300, "down")
        regime, rb, rbr, rt = compute_regime(df)
        assert regime.iloc[-1] == "bear"

    def test_regime_values_valid(self):
        df = self._make_btc_df(300)
        regime, _, _, _ = compute_regime(df)
        assert set(regime.unique()).issubset({"bull", "bear", "transition"})

    def test_bull_bear_transition_sum_to_one(self):
        df = self._make_btc_df(300)
        _, rb, rbr, rt = compute_regime(df)
        total = rb + rbr + rt
        assert (total == 1).all()


# ── compute_pair_features ────────────────────────────────────────────────────

class TestComputePairFeatures:
    def test_basic_features_created(self):
        df = _make_ohlcv(200)
        result = compute_pair_features(df)
        expected_cols = ["ret_1", "ret_3", "ret_6", "ret_12", "rsi_14",
                         "macd_hist", "bb_width", "bb_pct_b", "atr_14",
                         "vol_12", "vol_48", "vol_96", "volume_ratio"]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_target_columns(self):
        df = _make_ohlcv(200)
        result = compute_pair_features(df)
        assert f"target_{HORIZON_5M}" in result.columns
        assert f"target_{HORIZON_15M}" in result.columns

    def test_with_regime_features(self):
        df = _make_ohlcv(200)
        n = len(df)
        times = pd.date_range("2025-01-01", periods=n, freq="5min")
        rb = pd.Series(np.ones(n), index=times)
        rbr = pd.Series(np.zeros(n), index=times)
        rt = pd.Series(np.zeros(n), index=times)
        result = compute_pair_features(df, rb, rbr, rt)
        assert "regime_bull" in result.columns
        assert "regime_bear" in result.columns
        assert "regime_transition" in result.columns
        assert "ret_1_x_regime_bear" in result.columns

    def test_index_is_time(self):
        df = _make_ohlcv(200)
        result = compute_pair_features(df)
        assert result.index.name == "time"

    def test_return_columns_exist(self):
        df = _make_ohlcv(200)
        result = compute_pair_features(df)
        for w in [1, 3, 6, 12, 24, 48, 96]:
            assert f"ret_{w}" in result.columns


# ── get_dynamic_leverage ─────────────────────────────────────────────────────

class TestGetDynamicLeverage:
    def test_high_confidence_max_leverage(self):
        assert get_dynamic_leverage(0.025) == MAX_LEVERAGE

    def test_at_max_boundary(self):
        assert get_dynamic_leverage(0.020) == MAX_LEVERAGE

    def test_mid_confidence(self):
        assert get_dynamic_leverage(0.017) == LEVERAGE_MID

    def test_at_mid_boundary(self):
        assert get_dynamic_leverage(0.015) == LEVERAGE_MID

    def test_low_confidence_min_leverage(self):
        assert get_dynamic_leverage(0.013) == MIN_LEVERAGE

    def test_at_threshold_boundary(self):
        assert get_dynamic_leverage(CONFIDENCE_THRESHOLD) == MIN_LEVERAGE

    def test_below_threshold_zero(self):
        assert get_dynamic_leverage(0.005) == 0.0

    def test_zero_prediction(self):
        assert get_dynamic_leverage(0.0) == 0.0

    def test_just_below_max_boundary(self):
        assert get_dynamic_leverage(0.0199) == LEVERAGE_MID

    def test_just_below_mid_boundary(self):
        assert get_dynamic_leverage(0.0149) == MIN_LEVERAGE

    def test_just_below_threshold(self):
        assert get_dynamic_leverage(0.0119) == 0.0


# ── get_regime_tp ────────────────────────────────────────────────────────────

class TestGetRegimeTp:
    def test_bull(self):
        assert get_regime_tp("bull") == TP_BULL

    def test_bear(self):
        assert get_regime_tp("bear") == TP_BEAR

    def test_transition(self):
        assert get_regime_tp("transition") == TP_TRANSITION

    def test_unknown_defaults_to_transition(self):
        assert get_regime_tp("unknown") == TP_TRANSITION

    def test_bull_greater_than_bear(self):
        assert get_regime_tp("bull") > get_regime_tp("bear")


# ── get_atr_sl ───────────────────────────────────────────────────────────────

class TestGetAtrSl:
    def test_normal_atr(self):
        result = get_atr_sl(1.5, 100.0)
        expected = ATR_SL_MULTIPLIER * (1.5 / 100.0)
        assert abs(result - expected) < 1e-9

    def test_clamped_to_min(self):
        result = get_atr_sl(0.0001, 100.0)
        assert result == ATR_SL_MIN

    def test_clamped_to_max(self):
        result = get_atr_sl(50.0, 100.0)
        assert result == ATR_SL_MAX

    def test_nan_atr_returns_base(self):
        result = get_atr_sl(np.nan, 100.0)
        assert result == STOP_LOSS_BASE

    def test_zero_price_returns_base(self):
        result = get_atr_sl(1.5, 0)
        assert result == STOP_LOSS_BASE

    def test_within_bounds(self):
        result = get_atr_sl(1.0, 100.0)
        assert ATR_SL_MIN <= result <= ATR_SL_MAX


# ── simulate_trade_with_tp_sl_trailing ───────────────────────────────────────

class TestSimulateTrade:
    def _cost(self):
        return {"commission": 0.001, "slippage": 0.001}

    def test_take_profit_long(self):
        entry = 100.0
        prices = [101, 102, 103, 103.5, 104]
        pnl, reason = simulate_trade_with_tp_sl_trailing(
            entry, 1, prices, 1.0, self._cost(),
            take_profit=0.035, stop_loss=0.015,
        )
        assert reason == "take_profit"

    def test_take_profit_short(self):
        entry = 100.0
        prices = [99, 98, 97, 96.5, 96]
        pnl, reason = simulate_trade_with_tp_sl_trailing(
            entry, -1, prices, 1.0, self._cost(),
            take_profit=0.035, stop_loss=0.015,
        )
        assert reason == "take_profit"

    def test_stop_loss_long(self):
        entry = 100.0
        prices = [99.5, 99.0, 98.5, 98.0]
        pnl, reason = simulate_trade_with_tp_sl_trailing(
            entry, 1, prices, 1.0, self._cost(),
            take_profit=0.035, stop_loss=0.015,
        )
        assert reason == "stop_loss"
        assert pnl < 0

    def test_stop_loss_short(self):
        entry = 100.0
        prices = [101, 101.5, 102, 102.5]
        pnl, reason = simulate_trade_with_tp_sl_trailing(
            entry, -1, prices, 1.0, self._cost(),
            take_profit=0.035, stop_loss=0.015,
        )
        assert reason == "stop_loss"
        assert pnl < 0

    def test_trailing_stop(self):
        entry = 100.0
        prices = [101, 102, 103, 101.5, 100.5]
        pnl, reason = simulate_trade_with_tp_sl_trailing(
            entry, 1, prices, 1.0, self._cost(),
            take_profit=0.05, stop_loss=0.015,
        )
        assert reason == "trailing_stop"

    def test_timeout(self):
        entry = 100.0
        prices = [100.1, 100.2, 100.05]
        pnl, reason = simulate_trade_with_tp_sl_trailing(
            entry, 1, prices, 1.0, self._cost(),
            take_profit=0.05, stop_loss=0.05,
        )
        assert reason == "timeout"

    def test_leverage_amplifies_pnl(self):
        entry = 100.0
        prices = [101, 102, 103]
        pnl_1x, _ = simulate_trade_with_tp_sl_trailing(
            entry, 1, prices, 1.0, self._cost(),
            take_profit=0.05, stop_loss=0.05,
        )
        pnl_2x, _ = simulate_trade_with_tp_sl_trailing(
            entry, 1, prices, 2.0, self._cost(),
            take_profit=0.05, stop_loss=0.05,
        )
        assert pnl_2x > pnl_1x

    def test_atr_sl_overrides_default(self):
        entry = 100.0
        prices = [99.0, 98.0]
        pnl_default, reason_default = simulate_trade_with_tp_sl_trailing(
            entry, 1, prices, 1.0, self._cost(),
            take_profit=0.05, stop_loss=0.015,
        )
        pnl_atr, reason_atr = simulate_trade_with_tp_sl_trailing(
            entry, 1, prices, 1.0, self._cost(),
            take_profit=0.05, stop_loss=0.015, atr_sl=0.005,
        )
        assert reason_atr == "stop_loss"
        assert reason_default == "stop_loss"
        assert pnl_atr > pnl_default

    def test_empty_prices_timeout(self):
        entry = 100.0
        pnl, reason = simulate_trade_with_tp_sl_trailing(
            entry, 1, [], 1.0, self._cost(),
            take_profit=0.05, stop_loss=0.015,
        )
        assert reason == "timeout"

    def test_commission_reduces_pnl(self):
        entry = 100.0
        prices = [101, 102, 103]
        cost_low = {"commission": 0.0001, "slippage": 0.0001}
        cost_high = {"commission": 0.005, "slippage": 0.005}
        pnl_low, _ = simulate_trade_with_tp_sl_trailing(
            entry, 1, prices, 1.0, cost_low,
            take_profit=0.05, stop_loss=0.05,
        )
        pnl_high, _ = simulate_trade_with_tp_sl_trailing(
            entry, 1, prices, 1.0, cost_high,
            take_profit=0.05, stop_loss=0.05,
        )
        assert pnl_low > pnl_high

    def test_trailing_locks_profit(self):
        entry = 100.0
        prices = [101, 102, 103, 101.9]
        pnl, reason = simulate_trade_with_tp_sl_trailing(
            entry, 1, prices, 1.0, self._cost(),
            take_profit=0.10, stop_loss=0.50,
        )
        assert reason == "trailing_stop"


# ── constants sanity ─────────────────────────────────────────────────────────

class TestConstants:
    def test_leverage_ordering(self):
        assert MIN_LEVERAGE < LEVERAGE_MID < MAX_LEVERAGE

    def test_tp_ordering(self):
        assert TP_BEAR < TP_TRANSITION < TP_BULL

    def test_atr_bounds(self):
        assert ATR_SL_MIN < ATR_SL_MAX

    def test_confidence_threshold_positive(self):
        assert CONFIDENCE_THRESHOLD > 0

    def test_trailing_lock_positive(self):
        assert TRAILING_LOCK > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
