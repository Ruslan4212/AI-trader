"""
Universal Soldier — production ML strategy for crypto trading.
15-min candles, LogisticRegression, adaptive SL, staged trailing TP.

Loads the trained model from saved_models/crypto_production_model_lr.pkl
and provides real-time trading signals via Binance kline data.
"""

import pickle, logging, json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from collections import deque, defaultdict
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)

# --- Constants (mirror backtest) ---
SL_BASE = 0.015
SL_CLAMP_MIN = 0.013
SL_CLAMP_MAX = 0.025
TRAIL_LEVELS = [0.025, 0.03, 0.04, 0.05]
TP_CAP = 0.05
ADX_PERIOD = 14
TOP_K = 1
COMMISSION = 0.0004
SLIPPAGE = 0.0004

EXCLUDED_PAIRS = {'trxusdt', 'ltcusdt'}

MODEL_PATH = Path(__file__).parent / 'saved_models' / 'crypto_production_model_lr.pkl'


@dataclass
class StrategySignal:
    symbol: str
    direction: int       # 1 = long, -1 = short
    confidence: float     # 0..1
    entry_price: float
    sl_adaptive: float    # adaptive stop-loss level
    regime: str           # bull/bear/sideways
    adx: float
    timestamp: datetime
    model_version: str


class FeatureEngine15min:
    """Computes 30 features from 15-min OHLCV data (same as backtest)."""

    def __init__(self, max_bars: int = 600):
        self.max_bars = max_bars
        # Store OHLCV bars per symbol: list of dicts {time, open, high, low, close, volume}
        self.bars: Dict[str, deque] = defaultdict(lambda: deque(maxlen=max_bars))

    def add_bar(self, symbol: str, time: datetime, o: float, h: float, l: float, c: float, v: float):
        self.bars[symbol].append({
            'time': time, 'open': o, 'high': h, 'low': l, 'close': c, 'volume': v
        })

    def has_min_bars(self, symbol: str, min_bars: int = 100) -> bool:
        return len(self.bars.get(symbol, [])) >= min_bars

    @staticmethod
    def _rsi(p: np.ndarray, w: int = 14) -> float:
        if len(p) < w + 1: return 50.0
        d = np.diff(p[-(w+1):])
        g = np.where(d > 0, d, 0).mean() if len(d) > 0 else 0
        l = np.where(d < 0, -d, 0).mean() if len(d) > 0 else 0
        if l == 0: return 100.0
        return 100 - 100 / (1 + g / l)

    @staticmethod
    def _ema(arr: np.ndarray, span: int) -> float:
        if len(arr) < span: return float(arr[-1]) if len(arr) > 0 else 0.0
        s = pd.Series(arr)
        return float(s.ewm(span=span, adjust=False).mean().iloc[-1])

    @staticmethod
    def _atr(bars_list: list, p: int = 14) -> float:
        if len(bars_list) < p + 1: return 0.0
        closes = np.array([b['close'] for b in bars_list])
        highs = np.array([b['high'] for b in bars_list])
        lows = np.array([b['low'] for b in bars_list])
        tr = np.maximum(highs[1:] - lows[1:],
             np.maximum(np.abs(highs[1:] - closes[:-1]),
                        np.abs(lows[1:] - closes[:-1])))
        return float(pd.Series(tr).ewm(alpha=1/p, adjust=False).mean().iloc[-1]) if len(tr) > 0 else 0.0

    @staticmethod
    def _adx(bars_list: list, p: int = 14) -> float:
        if len(bars_list) < p * 2: return 0.0
        highs = np.array([b['high'] for b in bars_list])
        lows = np.array([b['low'] for b in bars_list])
        closes = np.array([b['close'] for b in bars_list])
        up = np.diff(highs)
        down = np.diff(lows) * -1
        pdm = np.where((up > down) & (up > 0), up, 0)
        ndm = np.where((down > up) & (down > 0), down, 0)
        tr = np.maximum(highs[1:] - lows[1:],
             np.maximum(np.abs(highs[1:] - closes[:-1]),
                        np.abs(lows[1:] - closes[:-1])))
        atr_s = pd.Series(tr).ewm(alpha=1/p, adjust=False).mean().values
        if len(atr_s) == 0: return 0.0
        pdi = 100 * pd.Series(pdm).ewm(alpha=1/p, adjust=False).mean().values[-1] / max(atr_s[-1], 1e-10)
        ndi = 100 * pd.Series(ndm).ewm(alpha=1/p, adjust=False).mean().values[-1] / max(atr_s[-1], 1e-10)
        dx = 100 * abs(pdi - ndi) / max(pdi + ndi, 1e-10)
        return float(dx)

    def compute(self, symbol: str) -> Optional[Dict[str, float]]:
        bars = list(self.bars.get(symbol, []))
        if len(bars) < 100: return None

        c = np.array([b['close'] for b in bars])
        h = np.array([b['high'] for b in bars])
        l = np.array([b['low'] for b in bars])
        v = np.array([b['volume'] for b in bars])
        o = np.array([b['open'] for b in bars])

        f = {}

        f['ret_1'] = float(c[-1] / c[-2] - 1) if len(c) >= 2 else 0
        f['ret_2'] = float(c[-1] / c[-3] - 1) if len(c) >= 3 else 0
        f['ret_4'] = float(c[-1] / c[-5] - 1) if len(c) >= 5 else 0
        f['ret_8'] = float(c[-1] / c[-9] - 1) if len(c) >= 9 else 0
        f['ret_16'] = float(c[-1] / c[-17] - 1) if len(c) >= 17 else 0
        f['ret_32'] = float(c[-1] / c[-33] - 1) if len(c) >= 33 else 0
        f['ret_64'] = float(c[-1] / c[-65] - 1) if len(c) >= 65 else 0

        f['rsi_14'] = self._rsi(c, 14)
        f['rsi_28'] = self._rsi(c, 28)

        e12 = self._ema(c, 12)
        e26 = self._ema(c, 26)
        e48 = self._ema(c, 48)
        f['macd'] = e12 - e26
        # macd_sig needs 9-period ema of macd
        macd_vals = []
        for i in range(max(26, len(c)-35), len(c)):
            s = pd.Series(c[:i+1])
            if len(s) >= 26:
                ema12 = s.ewm(span=12, adjust=False).mean().iloc[-1]
                ema26 = s.ewm(span=26, adjust=False).mean().iloc[-1]
                macd_vals.append(ema12 - ema26)
        f['macd_sig'] = float(pd.Series(macd_vals).ewm(span=9, adjust=False).mean().iloc[-1]) if len(macd_vals) >= 9 else 0
        f['close_ema12'] = float(c[-1] / max(e12, 1e-10))
        f['close_ema48'] = float(c[-1] / max(e48, 1e-10))
        f['ema_12_48'] = float(e12 / max(e48, 1e-10))

        s20 = float(np.mean(c[-20:])) if len(c) >= 20 else 0
        sd20 = float(np.std(c[-20:])) if len(c) >= 20 else 0
        f['bb_width'] = (4 * sd20) / max(s20, 1e-10) if s20 > 0 else 0
        f['bb_pctb'] = float((c[-1] - s20 + 2 * sd20) / max(4 * sd20, 1e-10)) if sd20 > 0 else 0.5

        atr_val = self._atr(bars, 14)
        f['atr_pct'] = atr_val / max(c[-1], 1e-10)
        f['adx'] = self._adx(bars, ADX_PERIOD)

        lr = np.diff(np.log(c + 1e-10))
        f['vol_12'] = float(np.std(lr[-12:])) if len(lr) >= 12 else 0
        f['vol_48'] = float(np.std(lr[-48:])) if len(lr) >= 48 else 0

        vol_ma24 = float(np.mean(v[-24:])) if len(v) >= 24 else 0
        f['vol_ratio'] = float(v[-1] / max(vol_ma24, 1e-10))

        f['range_24'] = float((np.max(h[-24:]) - np.min(l[-24:])) / max(c[-1], 1e-10)) if len(h) >= 24 else 0

        for w in [8, 16, 32]:
            if len(c) >= w + 96:
                ret_w = c[-1] / c[-w-1] - 1
                rets = np.array([c[i] / c[i-w] - 1 for i in range(-96, 0)])
                rm = np.mean(rets)
                rs = np.std(rets)
                f[f'zret_{w}'] = float((ret_w - rm) / max(rs, 1e-10))
            else:
                f[f'zret_{w}'] = 0.0

        f['price_pos'] = float((c[-1] - np.min(l[-48:])) / max(np.max(h[-48:]) - np.min(l[-48:]), 1e-10))

        vol_ma48 = float(np.mean(v[-48:])) if len(v) >= 48 else 0
        vol_std48 = float(np.std(v[-48:])) if len(v) >= 48 else 0
        f['vol_z'] = float((v[-1] - vol_ma48) / max(vol_std48, 1e-10))

        ema20 = self._ema(c, 20)
        ema50 = self._ema(c, 50)
        f['ema_cross'] = float(ema20 / max(ema50, 1e-10)) - 1 if ema50 > 0 else 0
        f['price_vs_ema50'] = float(c[-1] / max(ema50, 1e-10)) - 1 if ema50 > 0 else 0
        f['ret_40'] = float(c[-1] / c[-41] - 1) if len(c) >= 41 else 0
        f['ret_80'] = float(c[-1] / c[-81] - 1) if len(c) >= 81 else 0

        return f


class UniversalSoldierStrategy:
    """
    Production strategy: LogisticRegression + adaptive SL + staged trailing.
    """

    def __init__(self):
        self.model: Optional[LogisticRegression] = None
        self.feature_names: List[str] = []
        self.pairs: List[str] = []
        self.pair_median_atr: Dict[str, float] = {}
        self.model_version = 'not_loaded'
        self.feature_engine = FeatureEngine15min()
        self.symbols_to_track: List[str] = []

        self._load_model()

    def _load_model(self):
        if not MODEL_PATH.exists():
            logger.warning(f'Model not found at {MODEL_PATH}')
            return
        try:
            with open(MODEL_PATH, 'rb') as f:
                data = pickle.load(f)
            self.model = data['model']
            self.feature_names = data['feature_names']
            self.pairs = data['pairs']
            self.pair_median_atr = data.get('pair_median_atr', {})
            self.model_version = data.get('version', 'unknown')
            self.symbols_to_track = self.pairs
            logger.info(f'✅ Loaded model: {self.model_version}, '
                        f'{len(self.feature_names)} features, {len(self.pairs)} pairs')
        except Exception as e:
            logger.error(f'Failed to load model: {e}')
            import traceback
            traceback.print_exc()

    def update_kline(self, symbol: str, time: datetime,
                     open_: float, high: float, low: float, close: float, volume: float):
        """Feed a 5-min kline from Binance WebSocket."""
        self.feature_engine.add_bar(symbol, time, open_, high, low, close, volume)

    def resample_to_15min(self):
        """
        Resample 5-min bars to 15-min in-place.
        Should be called every 15 minutes.
        """
        for symbol in self.feature_engine.bars:
            bars = list(self.feature_engine.bars[symbol])
            if len(bars) < 3: continue

            # Group by 15-min buckets
            groups = {}
            for b in bars:
                t = b['time']
                # Round down to 15-min
                key = t.replace(minute=(t.minute // 15) * 15, second=0, microsecond=0)
                if key not in groups:
                    groups[key] = []
                groups[key].append(b)

            # Aggregate each group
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

            # Replace with resampled bars
            self.feature_engine.bars[symbol] = deque(new_bars, maxlen=self.feature_engine.max_bars)

    def get_adaptive_sl(self, symbol: str, atr_pct: float) -> float:
        median_atr = self.pair_median_atr.get(symbol.lower(), 0.003)
        ratio = atr_pct / max(median_atr, 0.001)
        return np.clip(SL_BASE * ratio, SL_CLAMP_MIN, SL_CLAMP_MAX)

    def detect_regime(self, symbol: str) -> Tuple[str, float, float]:
        """Detect market regime: bull/bear/sideways."""
        bars = list(self.feature_engine.bars.get(symbol, []))
        if len(bars) < 50:
            return ('unknown', 0.0, 0.0)

        c = np.array([b['close'] for b in bars])
        adx = self.feature_engine._adx(bars, ADX_PERIOD)

        ema20 = self.feature_engine._ema(c, 20)
        ema50 = self.feature_engine._ema(c, 50)
        ema_cross = ema20 / max(ema50, 1e-10) - 1
        ret_40 = c[-1] / c[-41] - 1 if len(c) >= 41 else 0
        ret_80 = c[-1] / c[-81] - 1 if len(c) >= 81 else 0

        # Score: positive = bull, negative = bear
        score = 0.0
        if ema_cross > 0: score += 1.0
        else: score -= 1.0
        if ret_40 > 0: score += 0.5
        else: score -= 0.5
        if ret_80 > 0: score += 0.5
        else: score -= 0.5

        if adx < 22 or abs(score) < 0.5:
            regime = 'sideways'
        elif score > 0:
            regime = 'bull'
        else:
            regime = 'bear'

        return (regime, min(1.0, adx / 50), adx)

    def predict(self, symbol: str) -> Optional[StrategySignal]:
        """Generate a trading signal for a symbol."""
        if self.model is None:
            logger.warning('Model not loaded')
            return None

        if not self.feature_engine.has_min_bars(symbol, 100):
            return None

        features = self.feature_engine.compute(symbol)
        if features is None:
            return None

        # Build feature vector
        X = np.array([features.get(f, 0.0) for f in self.feature_names]).reshape(1, -1)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        # Predict
        proba = self.model.predict_proba(X)[0]
        idx_1 = list(self.model.classes_).index(1) if 1 in self.model.classes_ else 1
        pred = self.model.classes_[np.argmax(proba)]
        conf = float(np.abs(proba[idx_1] - 0.5) * 2)

        # Direction
        direction = 1 if pred > 0 else -1

        # ADX filter
        adx_val = features.get('adx', 0)
        if adx_val < 20:
            return None

        # Adaptive SL
        atr_pct = features.get('atr_pct', SL_BASE)
        sl_adaptive = self.get_adaptive_sl(symbol, atr_pct)

        # Regime
        regime, regime_conf, adx = self.detect_regime(symbol)

        # Current price
        bars = list(self.feature_engine.bars.get(symbol, []))
        entry_price = bars[-1]['close'] if bars else 0.0

        return StrategySignal(
            symbol=symbol,
            direction=direction,
            confidence=conf,
            entry_price=entry_price,
            sl_adaptive=sl_adaptive,
            regime=regime,
            adx=adx,
            timestamp=datetime.utcnow(),
            model_version=self.model_version,
        )

    def get_best_signal(self, symbols: Optional[List[str]] = None) -> Optional[StrategySignal]:
        """Get the highest-confidence signal from all tracked symbols (TOP_K=1)."""
        if self.model is None:
            return None

        targets = symbols or self.symbols_to_track
        signals = []
        for sym in targets:
            sig = self.predict(sym)
            if sig is not None:
                signals.append(sig)

        if not signals:
            return None

        # Sort by confidence, return best
        signals.sort(key=lambda x: x.confidence, reverse=True)
        return signals[0]

    def get_all_signals(self) -> List[StrategySignal]:
        """Get signals for all tracked symbols."""
        if self.model is None:
            return []
        signals = []
        for sym in self.symbols_to_track:
            sig = self.predict(sym)
            if sig is not None:
                signals.append(sig)
        return signals

    def status(self) -> Dict:
        return {
            'model_loaded': self.model is not None,
            'model_version': self.model_version,
            'pairs_count': len(self.pairs),
            'symbols_tracked': len(self.feature_engine.bars),
            'features_count': len(self.feature_names),
        }


# Global instance
strategy = UniversalSoldierStrategy()
