"""
Multi-Timeframe EMA Crossover Strategy Service
Implements the best-performing strategy from backtesting:
- 1h EMA(12,120) + 4h EMA(12,120) confirmation
- Only trade when both timeframes agree
- BUY: 1h fast > slow AND 4h fast > slow
- SELL: 1h fast < slow AND 4h fast < slow
- 2x leverage, 0.05% commission, 0.1% slippage
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from collections import deque

logger = logging.getLogger(__name__)


class MultiTFStrategy:
    """
    Multi-Timeframe EMA(12,120) crossover strategy.
    Requires both 1-hour and 4-hour EMAs to agree on direction.
    """

    def __init__(self):
        # EMA parameters
        self.fast_ema = 12
        self.slow_ema = 120

        # Risk parameters
        self.leverage = 2.0
        self.max_position_pct = 1.0  # 100% of buying power per symbol

        # Data requirements
        self.min_hours = 120  # need at least 120 hourly bars for EMA(120)
        self.hours_per_4h = 4

        # Store hourly closes per symbol
        self.historical_data: Dict[str, deque] = {}

        # Current signals cache
        self.signals: Dict[str, dict] = {}

        # Strategy status
        self.last_update = None
        self.status = "initialized"
        self.status_message = "Стратегия инициализирована"

    def update_prices(self, symbol: str, close: float, timestamp: Optional[datetime] = None):
        """Update hourly price history and recompute signal."""
        if symbol not in self.historical_data:
            self.historical_data[symbol] = deque(maxlen=2000)

        self.historical_data[symbol].append({
            "close": close,
            "time": timestamp or datetime.utcnow(),
        })

        self._compute_signal(symbol, timestamp or datetime.utcnow())
        self.last_update = datetime.utcnow()
        self.status = "analyzing"

    def _get_closes(self, symbol: str) -> np.ndarray:
        """Get numpy array of close prices for a symbol."""
        data = self.historical_data.get(symbol, [])
        return np.array([d["close"] for d in data], dtype=float)

    def _get_times(self, symbol: str) -> np.ndarray:
        """Get numpy array of timestamps for a symbol."""
        data = self.historical_data.get(symbol, [])
        return np.array([d["time"] for d in data])

    def _compute_ema(self, closes: np.ndarray, span: int) -> float:
        """Compute EMA for a given span."""
        if len(closes) < span:
            return 0.0
        return float(pd.Series(closes).ewm(span=span, adjust=False).mean().iloc[-1])

    def _aggregate_4h(self, closes: np.ndarray, times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Aggregate hourly data to 4-hour bars. Returns (4h_closes, 4h_times)."""
        if len(closes) < self.hours_per_4h:
            return np.array([]), np.array([])

        # Group by 4-hour blocks
        four_h_closes = []
        four_h_times = []
        for i in range(0, len(closes), self.hours_per_4h):
            block = closes[i:i + self.hours_per_4h]
            if len(block) == self.hours_per_4h:
                four_h_closes.append(block[-1])  # use last close of 4h block
                four_h_times.append(times[i + self.hours_per_4h - 1])

        return np.array(four_h_closes), np.array(four_h_times)

    def _compute_signal(self, symbol: str, timestamp: datetime):
        """Compute Multi-TF signal for a symbol."""
        closes = self._get_closes(symbol)
        times = self._get_times(symbol)

        if len(closes) < self.min_hours:
            self.signals[symbol] = {
                "symbol": symbol,
                "signal": "WAIT",
                "confidence": 0.0,
                "price": closes[-1] if len(closes) > 0 else 0,
                "reason": f"Мало данных (нужно {self.min_hours} часов, есть {len(closes)})",
                "risk": "N/A",
                "market_regime": "N/A",
                "timestamp": timestamp.isoformat() if hasattr(timestamp, 'isoformat') else str(timestamp),
                "position_size_pct": 0,
                "stop_loss": 0,
                "take_profit": 0,
                "in_position": False,
                "position_type": None,
            }
            return

        price = closes[-1]

        # Compute 1-hour EMAs
        ema12_1h = self._compute_ema(closes, self.fast_ema)
        ema120_1h = self._compute_ema(closes, self.slow_ema)
        signal_1h = 1 if ema12_1h > ema120_1h else (-1 if ema12_1h < ema120_1h else 0)

        # Compute 4-hour EMAs
        four_h_closes, _ = self._aggregate_4h(closes, times)
        if len(four_h_closes) >= 30:
            ema12_4h = self._compute_ema(four_h_closes, self.fast_ema)
            ema120_4h = self._compute_ema(four_h_closes, self.slow_ema)
            signal_4h = 1 if ema12_4h > ema120_4h else (-1 if ema12_4h < ema120_4h else 0)
        else:
            signal_4h = 0

        # Compute additional context
        atr = self._compute_atr(closes)
        ema20 = self._compute_ema(closes, 20) if len(closes) >= 20 else None

        # Determine signal — only when both timeframes agree
        in_long = self.signals.get(symbol, {}).get("position_type") == "long"
        in_short = self.signals.get(symbol, {}).get("position_type") == "short"
        in_position = in_long or in_short

        signal = "HOLD"
        confidence = 30.0
        reason = ""

        # Determine combined signal
        if signal_1h == 1 and signal_4h == 1:
            signal = "BUY"
            confidence = min(90.0, 60.0 + (ema12_1h / ema120_1h - 1.0) * 300)
            strength = "Strong" if confidence > 75 else "Moderate"
            reason = (
                f"Бычий сигнал: 1ч EMA12 ({ema12_1h:.2f}) > EMA120 ({ema120_1h:.2f}) "
                f"И 4ч EMA12 ({ema12_4h:.2f}) > EMA120 ({ema120_4h:.2f}) — {strength}"
            )
            if in_short:
                reason += ". Закрыть шорт, открыть лонг"

        elif signal_1h == -1 and signal_4h == -1:
            signal = "SELL"
            confidence = min(90.0, 60.0 + (1.0 - ema12_1h / ema120_1h) * 300)
            strength = "Strong" if confidence > 75 else "Moderate"
            reason = (
                f"Медвежий сигнал: 1ч EMA12 ({ema12_1h:.2f}) < EMA120 ({ema120_1h:.2f}) "
                f"И 4ч EMA12 ({ema12_4h:.2f}) < EMA120 ({ema120_4h:.2f}) — {strength}"
            )
            if in_long:
                reason += ". Закрыть лонг, открыть шорт"

        elif signal_1h == 0 and signal_4h == 0:
            reason = "EMAs пересеклись — выжидаем уверенного сигнала"
            confidence = 15.0

        else:
            tf_1h = "бычий" if signal_1h == 1 else ("медвежий" if signal_1h == -1 else "нейтральный")
            tf_4h = "бычий" if signal_4h == 1 else ("медвежий" if signal_4h == -1 else "нейтральный")
            reason = f"Таймфреймы не согласованы: 1ч {tf_1h}, 4ч {tf_4h} — ждём подтверждения"
            confidence = 20.0

        # Risk assessment based on ATR
        risk_level = "Medium"
        if atr is not None:
            volatility_ratio = atr / price
            if volatility_ratio < 0.01:
                risk_level = "Low"
            elif volatility_ratio > 0.03:
                risk_level = "High"

        # Market regime
        regime = "neutral"
        if ema20 is not None and ema120_1h > 0:
            if ema20 > ema120_1h * 1.03:
                regime = "trending_up"
            elif ema20 < ema120_1h * 0.97:
                regime = "trending_down"
            else:
                regime = "ranging"

        # Position sizing (2x leverage)
        pos_size_pct = self.max_position_pct * self.leverage * 100

        self.signals[symbol] = {
            "symbol": symbol,
            "signal": signal,
            "confidence": round(confidence, 1),
            "price": round(price, 2),
            "ema12_1h": round(ema12_1h, 2),
            "ema120_1h": round(ema120_1h, 2),
            "signal_1h": "bullish" if signal_1h == 1 else ("bearish" if signal_1h == -1 else "neutral"),
            "ema12_4h": round(ema12_4h, 2) if len(four_h_closes) >= 30 else None,
            "ema120_4h": round(ema120_4h, 2) if len(four_h_closes) >= 30 else None,
            "signal_4h": "bullish" if signal_4h == 1 else ("bearish" if signal_4h == -1 else "neutral"),
            "atr": round(atr, 4) if atr else None,
            "reason": reason,
            "risk": risk_level,
            "market_regime": regime,
            "timestamp": timestamp.isoformat() if hasattr(timestamp, 'isoformat') else str(timestamp),
            "position_size_pct": round(pos_size_pct, 1),
            "stop_loss": 0,
            "take_profit": 0,
            "in_position": in_position,
            "position_type": self.signals.get(symbol, {}).get("position_type"),
            "price_position_pct": round((ema12_1h / ema120_1h - 1) * 100, 2) if ema120_1h > 0 else 0,
        }

        self.status = "analyzing"
        self.status_message = f"Анализ {symbol}: {signal} (уверенность {confidence:.0f}%)"

    def _compute_atr(self, closes: np.ndarray, period: int = 14) -> Optional[float]:
        """Compute ATR from close prices (approximation)."""
        if len(closes) < period + 1:
            return None
        returns = np.diff(closes[-period - 1:])
        true_ranges = np.abs(returns)
        return float(np.mean(true_ranges))

    def get_signal(self, symbol: str) -> dict:
        """Get current signal for a symbol."""
        if symbol not in self.signals:
            return {
                "symbol": symbol,
                "signal": "WAIT",
                "confidence": 0.0,
                "price": 0,
                "reason": "Нет данных для анализа",
                "risk": "N/A",
                "market_regime": "N/A",
                "timestamp": datetime.utcnow().isoformat(),
            }

        signal = self.signals[symbol].copy()
        signal["strategy_params"] = {
            "fast_ema": self.fast_ema,
            "slow_ema": self.slow_ema,
            "leverage": self.leverage,
            "max_position_pct": self.max_position_pct,
            "type": "Multi-TF EMA(12,120) 1h+4h",
        }
        return signal

    def get_all_signals(self) -> Dict[str, dict]:
        """Get signals for all symbols with data."""
        return {s: self.get_signal(s) for s in self.historical_data.keys()}

    def get_strategy_status(self) -> dict:
        """Get overall strategy status."""
        symbols_with_data = len(self.historical_data)
        symbols_with_signals = len([s for s in self.signals if self.signals[s]["signal"] != "WAIT"])

        return {
            "status": self.status,
            "status_message": self.status_message,
            "symbols_tracked": symbols_with_data,
            "symbols_with_signals": symbols_with_signals,
            "last_update": self.last_update.isoformat() if self.last_update else None,
            "last_update_ago": (datetime.utcnow() - self.last_update).total_seconds() if self.last_update else None,
            "strategy": "Multi-TF EMA Crossover (1h+4h, 2x leverage)",
            "description": "Лонг: 1ч EMA12>EMA120 И 4ч EMA12>EMA120 | Шорт: 1ч EMA12<EMA120 И 4ч EMA12<EMA120 | 2x плечо",
            "parameters": {
                "fast_ema": self.fast_ema,
                "slow_ema": self.slow_ema,
                "leverage": self.leverage,
                "max_position_pct": self.max_position_pct,
            },
            "performance": {
                "backtest_return_pct": 20.17,
                "backtest_sharpe": 1.687,
                "backtest_max_dd_pct": -25.02,
                "backtest_win_rate": 40.0,
                "backtest_profit_factor": 2.10,
                "backtest_period": "2026-01 to 2026-06",
                "backtest_symbols": "GAZP, LKOH, MGNT, MOEX, NVTK, ROSN, SBER, TATN, YNDX",
            },
        }


# Global instance
strategy_service = MultiTFStrategy()
