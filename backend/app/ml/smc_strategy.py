"""
SMC POI_RTO Strategy — Smart Money Concepts + XGBoost confirmation.
Использует свинг-уровни как POI: снятие ликвидности → возврат → вход с ML.
Множественные входы на одном уровне.
"""

import pickle
import logging
from pathlib import Path
from typing import Optional, List, Tuple
from dataclasses import dataclass
from datetime import datetime
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ML_THRESHOLD = 0.3
SCORE_THRESHOLD = 0.25
MAX_TRADES_PER_LEVEL = 3
LOOKAHEAD_BARS = 100
SWING_FILTER_PCT = 0.002
RISK_PCT = 0.015
MAX_LEVERAGE = 3

MODEL_PATHS = {
    'stocks': Path(__file__).parent.parent.parent / 'data' / 'moex' / 'results' / 'smc_xgb_model.pkl',
    'futures': Path(__file__).parent.parent.parent / 'data' / 'moex' / 'results' / 'smc_futures_xgb_model.pkl',
}


@dataclass
class POISignal:
    symbol: str
    direction: int
    entry_price: float
    sl: float
    tp: float
    confidence: float
    entry_idx: int
    level_price: float
    level_type: str


class SMCStrategy:
    def __init__(self, model_type: str = 'stocks'):
        self.model_type = model_type
        self.model_data: Optional[dict] = None
        self._load_model()

    def _load_model(self):
        model_path = MODEL_PATHS.get(self.model_type)
        if model_path is None or not model_path.exists():
            logger.warning(f'SMC {self.model_type} model not found at {model_path}')
            return
        with open(model_path, 'rb') as f:
            self.model_data = pickle.load(f)
        logger.info(f'SMC {self.model_type} v{self.model_data.get("version", "?")} loaded, '
                    f'{len(self.model_data.get("feature_names", []))} features')

    def _precompute_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Возвращает (features, preds, conf)."""
        feature_names = self.model_data['feature_names']
        fmap = {n: i for i, n in enumerate(feature_names)}
        n = len(df)
        feat = np.zeros((n, len(feature_names)))
        c = df['close'].values.astype(float)
        h = df['high'].values.astype(float)
        l_vals = df['low'].values.astype(float)
        o = df['open'].values.astype(float)
        v = df['volume'].values.astype(float)

        def fi(name):
            return fmap.get(name)

        idx = fi('ret_1')
        if idx is not None:
            feat[1:, idx] = c[1:] / c[:-1] - 1
        for name, period in [('ret_3', 3), ('ret_5', 5), ('ret_10', 10)]:
            idx = fi(name)
            if idx is not None and n > period:
                feat[period:, idx] = c[period:] / c[:-period] - 1

        lr = np.zeros(n)
        lr[1:] = np.log(c[1:] / c[:-1])
        for name, p in [('vol_5', 5), ('vol_10', 10)]:
            idx = fi(name)
            if idx is not None:
                feat[:, idx] = np.nan_to_num(pd.Series(lr).rolling(p).std().values)

        cr = h - l_vals
        cr_safe = np.where(cr > 0, cr, np.nan)
        for name, calc in [('candle_range_ratio', lambda: cr_safe / np.where(c > 0, c, np.nan)),
                           ('body_ratio', lambda: np.abs(c - o) / cr_safe),
                           ('upper_wick', lambda: (h - np.maximum(o, c)) / cr_safe),
                           ('lower_wick', lambda: (np.minimum(o, c) - l_vals) / cr_safe)]:
            idx = fi(name)
            if idx is not None:
                feat[:, idx] = np.nan_to_num(calc())

        idx = fi('is_bear')
        if idx is not None:
            feat[:, idx] = (c < o).astype(float)

        for name, p in [('vol_ratio_5', 5), ('vol_ratio_20', 20)]:
            idx = fi(name)
            if idx is not None:
                ma = pd.Series(v).rolling(p, min_periods=1).mean().values
                feat[:, idx] = v / np.where(ma > 0, ma, np.nan)
                feat[:, idx] = np.nan_to_num(feat[:, idx], nan=1.0)

        idx = fi('vol_trend')
        if idx is not None:
            v5 = pd.Series(v).rolling(5, min_periods=1).mean().values
            v20 = pd.Series(v).rolling(20, min_periods=1).mean().values
            feat[:, idx] = v5 / np.where(v20 > 0, v20, np.nan)
            feat[:, idx] = np.nan_to_num(feat[:, idx], nan=1.0)

        idx = fi('atr_ratio')
        if idx is not None:
            tr = np.maximum(np.maximum(np.abs(h - l_vals),
                                       np.abs(h - np.roll(c, 1))),
                            np.abs(l_vals - np.roll(c, 1)))
            tr[0] = np.nan
            feat[:, idx] = np.nan_to_num(
                pd.Series(tr).rolling(14, min_periods=1).mean().values / np.where(c > 0, c, np.nan))

        idx = fi('rsi')
        if idx is not None:
            delta = c - np.roll(c, 1)
            gain = np.where(delta > 0, delta, 0)
            loss = np.where(delta < 0, -delta, 0)
            ag = pd.Series(gain).ewm(alpha=1/14, adjust=False).mean().values
            al = pd.Series(loss).ewm(alpha=1/14, adjust=False).mean().values
            feat[:, idx] = np.nan_to_num(100 - 100 / (1 + ag / np.where(al > 0, al, np.nan)), nan=50.0)

        idx = fi('price_position_20')
        if idx is not None:
            h20 = pd.Series(h).rolling(20, min_periods=1).max().values
            l20 = pd.Series(l_vals).rolling(20, min_periods=1).min().values
            rng = h20 - l20
            feat[:, idx] = np.where(rng > 0, (c - l20) / rng, 0.5)

        idx = fi('hour')
        if idx is not None:
            if hasattr(df.index, 'hour'):
                feat[:, idx] = df.index.hour.astype(float)
            elif 'time' in df.columns:
                feat[:, idx] = pd.to_datetime(df['time']).dt.hour.astype(float)

        feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

        # ML predictions
        if self.model_data is None:
            return feat, np.zeros(n), np.zeros(n)
        model = self.model_data['model']
        threshold = self.model_data.get('threshold', ML_THRESHOLD)
        st = self.model_data.get('score_threshold', SCORE_THRESHOLD)
        model_type = self.model_data.get('model_type', 'classification')
        preds = np.zeros(n, dtype=int)
        conf = np.zeros(n)

        if model_type == 'regression':
            predicted = model.predict(feat)
            preds = (predicted > threshold).astype(int)
            conf = np.abs(predicted)
        else:
            proba = model.predict_proba(feat)
            ci = 1
            # Use raw proba as confidence for ranking
            conf = proba[:, ci]
            preds = np.ones(n, dtype=int)  # accept all for ranking
        return feat, preds, conf

    def find_swing_levels(self, high: np.ndarray, low: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Находит значимые свинг-хаи/лоу (локальные экстремумы) без заглядывания в будущее.
           Свинг на баре i подтверждается только через SWING_LB баров."""
        n = len(high)
        lb = self.model_data.get('swing_lb', 3) if self.model_data else 3
        sh = np.zeros(n, dtype=bool)
        sl = np.zeros(n, dtype=bool)
        for i in range(lb, n - lb):
            if high[i] == max(high[i - lb:i + lb + 1]):
                sh[i] = True
            if low[i] == min(low[i - lb:i + lb + 1]):
                sl[i] = True
        for arr, vals in [(sh, high), (sl, low)]:
            idxs = np.where(arr)[0]
            if len(idxs) > 1:
                kept = [idxs[0]]
                for idx in idxs[1:]:
                    if abs(vals[idx] - vals[kept[-1]]) / max(vals[kept[-1]], 0.001) > SWING_FILTER_PCT:
                        kept.append(idx)
                arr[:] = False
                arr[kept] = True
        return sh, sl

    def _confirmed_swings_before(self, sh_idx: list, sl_idx: list, current_bar: int, lb: int = 3) -> tuple:
        """Возвращает только те свинги, которые подтверждены (известны) на current_bar.
           Свинг на баре x подтверждается на баре x+lb."""
        valid_sh = [x for x in sh_idx if x + lb < current_bar]
        valid_sl = [x for x in sl_idx if x + lb < current_bar]
        return valid_sh, valid_sl

    def scan(self, df: pd.DataFrame, symbol: str = '') -> List[POISignal]:
        """
        Сканирует: свинг-уровни → снятие ликвидности → возврат → ML вход.
        Множественные входы на одном уровне.
        """
        n = len(df)
        if n < 100:
            return []

        ohcl = df[['open', 'high', 'low', 'close']].values
        high = df['high'].values.astype(float)
        low = df['low'].values.astype(float)
        close = df['close'].values.astype(float)

        # 1. Свинг-уровни
        swings_high, swings_low = self.find_swing_levels(high, low)
        sh_idx = list(np.where(swings_high)[0])
        sl_idx = list(np.where(swings_low)[0])

        # 2. ML предсказания
        _, preds, conf = self._precompute_features(df)

        # 3. Сканируем бары, ищем sweep → return → entry
        signals = []
        active_levels = {}

        WARMUP = 100

        for i in range(WARMUP, n):
            # Только подтверждённые свинги (без заглядывания в будущее)
            curr_sh, curr_sl = self._confirmed_swings_before(sh_idx, sl_idx, i, lb=3)

            # Проверяем LONG: цена пробила свинг-лоу (BSL sweep) → вернулась → вход
            if curr_sl:
                last_sl = curr_sl[-1]
                for lookback in range(1, 11):
                    if i - lookback < last_sl:
                        break
                    if low[i - lookback] <= low[last_sl]:
                        sweep_idx = i - lookback
                        sweep_price = low[last_sl]
                        if ohcl[i][3] >= sweep_price and ohcl[i][0] < sweep_price * 1.005:
                            key = (sweep_price, 1)
                            cnt = active_levels.get(key, 0)
                            if cnt < MAX_TRADES_PER_LEVEL and preds[i] == 1:
                                sl_price = min(low[last_sl], sweep_price) * 0.995
                                tp_price = ohcl[i][3] + (ohcl[i][3] - sl_price) * 3.0
                                signals.append(POISignal(
                                    symbol=symbol, direction=1,
                                    entry_price=ohcl[i][3], sl=sl_price, tp=tp_price,
                                    confidence=conf[i], entry_idx=i,
                                    level_price=sweep_price, level_type='BSL'))
                                active_levels[key] = cnt + 1
                            break

            if curr_sh:
                last_sh = curr_sh[-1]
                for lookback in range(1, 11):
                    if i - lookback < last_sh:
                        break
                    if high[i - lookback] >= high[last_sh]:
                        sweep_idx = i - lookback
                        sweep_price = high[last_sh]
                        if ohcl[i][3] <= sweep_price and ohcl[i][0] > sweep_price * 0.995:
                            key = (sweep_price, -1)
                            cnt = active_levels.get(key, 0)
                            if cnt < MAX_TRADES_PER_LEVEL and preds[i] == 1:
                                sl_price = max(high[last_sh], sweep_price) * 1.005
                                tp_price = ohcl[i][3] - (sl_price - ohcl[i][3]) * 3.0
                                signals.append(POISignal(
                                    symbol=symbol, direction=-1,
                                    entry_price=ohcl[i][3], sl=sl_price, tp=tp_price,
                                    confidence=conf[i], entry_idx=i,
                                    level_price=sweep_price, level_type='SSL'))
                                active_levels[key] = cnt + 1
                            break

        return signals

    def status(self) -> dict:
        return {
            'model_type': self.model_type,
            'model_loaded': self.model_data is not None,
            'version': self.model_data.get('version', '?') if self.model_data else 'N/A',
            'features': len(self.model_data.get('feature_names', [])) if self.model_data else 0,
        }
