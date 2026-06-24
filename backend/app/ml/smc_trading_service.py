"""
SMC Trading Service — live SMC POI_RTO + ML signals.
Wraps SMCStrategy for production use alongside UniversalSoldier.
"""

import logging, pickle, json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from collections import deque, defaultdict
import numpy as np
import pandas as pd

from app.ml.smc_strategy import SMCStrategy, POISignal
from app.ml.production_strategy import StrategySignal
from app.market_data.moex_client import MOEX_SYMBOLS

logger = logging.getLogger(__name__)

MAX_BARS = 500

SMC_MODEL_PATH = Path(__file__).parent.parent.parent / 'data' / 'moex' / 'results' / 'smc_xgb_model.pkl'

# Symbols actively traded by the baseline v1 SMC model (crypto + MOEX).
SMC_SYMBOLS = {
    'ADAUSDT', 'ATOMUSDT', 'DOGEUSDT', 'DOTUSDT',
    'ICPUSDT', 'OPUSDT', 'TRXUSDT', 'XRPUSDT',
    *{s.upper() for s in MOEX_SYMBOLS},
}


class SMCService:
    def __init__(self):
        self.strategy: Optional[SMCStrategy] = None
        self.bars_5m: Dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_BARS))
        self.bars: Dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_BARS))
        self.pairs: List[str] = []
        self.model_version = 'not_loaded'

        self._load()

    def _load(self):
        if not SMC_MODEL_PATH.exists():
            logger.warning(f'SMC model not found at {SMC_MODEL_PATH}')
            return
        try:
            self.strategy = SMCStrategy()
            if self.strategy.model_data:
                self.model_version = self.strategy.model_data.get('version', 'unknown')
                logger.info(f'SMC model loaded: {self.model_version}')
        except Exception as e:
            logger.error(f'Failed to load SMC model: {e}')

    def update_kline(self, symbol: str, time: datetime,
                     open_: float, high: float, low: float, close: float, volume: float):
        if symbol.upper() not in SMC_SYMBOLS:
            return
        # Store 5m bar
        self.bars_5m[symbol].append({
            'time': time, 'open': open_, 'high': high,
            'low': low, 'close': close, 'volume': volume,
        })
        # Resample to 1h
        bars = list(self.bars_5m[symbol])
        if len(bars) < 12:
            return
        # Group by hour
        groups = {}
        for b in bars:
            t = b['time']
            key = t.replace(minute=0, second=0, microsecond=0)
            if key not in groups:
                groups[key] = []
            groups[key].append(b)
        # Update 1h bars
        new_bars = []
        for key in sorted(groups.keys()):
            g = groups[key]
            new_bars.append({
                'time': key,
                'open': g[0]['open'],
                'high': max(b['high'] for b in g),
                'low': min(b['low'] for b in g),
                'close': g[-1]['close'],
                'volume': sum(b['volume'] for b in g),
            })
        self.bars[symbol] = deque(new_bars, maxlen=MAX_BARS)

    def update_1h_bar(self, symbol: str, time: datetime,
                      open_: float, high: float, low: float, close: float, volume: float):
        """Feed a ready 1h bar directly (used for MOEX)."""
        if symbol.upper() not in SMC_SYMBOLS:
            return
        if symbol not in self.bars:
            self.bars[symbol] = deque(maxlen=MAX_BARS)
        self.bars[symbol].append({
            'time': time, 'open': open_, 'high': high,
            'low': low, 'close': close, 'volume': volume,
        })

    def get_df(self, symbol: str) -> Optional[pd.DataFrame]:
        bars = list(self.bars.get(symbol, []))
        if len(bars) < 200:
            return None
        df = pd.DataFrame(bars)
        df['time'] = pd.to_datetime(df['time'])
        df = df.sort_values('time').reset_index(drop=True)
        return df

    def predict(self, symbol: str) -> Optional[StrategySignal]:
        if self.strategy is None:
            return None
        df = self.get_df(symbol)
        if df is None:
            return None
        try:
            signals = self.strategy.scan(df, symbol)
            if not signals:
                return None
            # Only trade fresh signals from the most recent 10 bars
            last_idx = len(df) - 1
            recent_signals = [s for s in signals if s.entry_idx >= last_idx - 9]
            if not recent_signals:
                return None
            sig = recent_signals[-1]
            return StrategySignal(
                symbol=symbol,
                direction=sig.direction,
                confidence=sig.confidence,
                entry_price=sig.entry_price,
                sl_adaptive=sig.sl,
                regime='smc_poi',
                adx=0.0,
                timestamp=datetime.now(),
                model_version=self.model_version,
            )
        except Exception as e:
            logger.error(f'SMC predict error {symbol}: {e}')
            return None

    def get_best_signal(self) -> Optional[StrategySignal]:
        signals = []
        for symbol in list(self.bars.keys()):
            sig = self.predict(symbol)
            if sig is not None:
                signals.append(sig)
        if not signals:
            return None
        signals.sort(key=lambda s: s.confidence, reverse=True)
        return signals[0]

    def status(self) -> dict:
        return {
            'model_loaded': self.strategy is not None and self.strategy.model_data is not None,
            'version': self.model_version,
            'symbols_tracked': len(self.bars),
        }
