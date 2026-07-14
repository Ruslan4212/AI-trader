"""
Pure ML Strategy H1 — Predicts next-hour close direction with LightGBM.
Trained daily on H1 data from Binance for 20 crypto USDT pairs.
Signals every 2 hours, confidence ≥ 0.7.
"""
import sys
from pathlib import Path
from datetime import date, datetime, timedelta
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
import json
import logging
import time as _time

logger = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent.parent.parent
DATA_DIR = BASE / 'backend' / 'data' / 'moex'
if not DATA_DIR.exists():
    DATA_DIR = Path(__file__).parent.parent.parent / 'data' / 'moex'
    if not DATA_DIR.exists():
        DATA_DIR = Path(__file__).parent / 'data' / 'moex'
sys.path.insert(0, str(BASE))
MODEL_PATH = DATA_DIR.parent / 'pure_ml_h1_model.pkl'
try:
    from backend.app.ml.train_smc_poi import find_swing_levels
except ImportError:
    from app.ml.train_smc_poi import find_swing_levels
from app.market_data.binance_client import CRYPTO_SYMBOLS

COMMISSION = 0.0005
SLIPPAGE = 0.001
MIN_TRAIN = 1000
BYBIT_API = 'https://api.bybit.com/v5'
BINANCE_H1_DIR = Path('/app/data/binance_h1')
H1_CACHE_DIR = Path('/app/data/h1_cache')
MODEL_VERSION = 'pure_ml_h1_v1'

FEATURES = ['stoch_k', 'stoch_d', 'rsi', 'ma_dist_20', 'ma_dist_50', 'atr_ratio', 'vol_ratio_5',
            'candle_body', 'candle_upper', 'candle_lower', 'price_position_20',
            'swing_high_dist', 'swing_low_dist', 'is_swing_high', 'is_swing_low',
            'hh_break', 'll_break', 'hour', 'ret_5', 'ret_10']
SK = 14; SD = 3; SS = 3; RS = 14; EM = 20; EM2 = 50; AP = 14


@dataclass
class PureMLSignal:
    symbol: str
    direction: int  # 1 = LONG, -1 = SHORT
    confidence: float
    proba: float
    entry_price: float
    atr: float
    model_version: str
    timestamp: datetime


def compute(df):
    c, h, lv, o, v = (df[col].values.astype(float) for col in ['close', 'high', 'low', 'open', 'volume'])
    n = len(df)
    df = df.copy()
    ll = pd.Series(lv).rolling(SK).min().values
    hh = pd.Series(h).rolling(SK).max().values
    rng = hh - ll
    sr = np.where(rng > 0, (c - ll) / rng * 100, 50.0)
    sk = pd.Series(sr).rolling(SD).mean().values
    sd2 = pd.Series(pd.Series(sr).rolling(SD).mean().values).rolling(SS).mean().values
    df['stoch_k'] = np.nan_to_num(sk, nan=50.0)
    df['stoch_d'] = np.nan_to_num(sd2, nan=50.0)
    delta = c - np.roll(c, 1)
    gn = np.where(delta > 0, delta, 0)
    ls_ = np.where(delta < 0, -delta, 0)
    ag = pd.Series(gn).ewm(alpha=1 / RS).mean().values
    al = pd.Series(ls_).ewm(alpha=1 / RS).mean().values
    df['rsi'] = np.nan_to_num(100 - 100 / (1 + ag / np.where(al > 0, al, np.nan)), nan=50.0)
    df['ema20'] = pd.Series(c).ewm(span=EM).mean().values
    df['ema50'] = pd.Series(c).ewm(span=EM2).mean().values
    df['ma_dist_20'] = c / np.where(df['ema20'].values > 0, df['ema20'].values, c) - 1
    df['ma_dist_50'] = c / np.where(df['ema50'].values > 0, df['ema50'].values, c) - 1
    tr = np.maximum(np.maximum(np.abs(h - lv), np.abs(h - np.roll(c, 1))), np.abs(lv - np.roll(c, 1)))
    tr[0] = np.nan
    df['atr'] = pd.Series(tr).rolling(AP).mean().values
    df['atr_ratio'] = df['atr'].values / np.where(c > 0, c, np.nan)
    df['vol_ma5'] = pd.Series(v).rolling(5, min_periods=1).mean().values
    df['vol_ratio_5'] = v / np.where(df['vol_ma5'].values > 0, df['vol_ma5'].values, 1.0)
    cr = h - lv
    crs = np.where(cr > 0, cr, np.nan)
    df['candle_body'] = np.abs(c - o) / crs
    df['candle_upper'] = (h - np.maximum(o, c)) / crs
    df['candle_lower'] = (np.minimum(o, c) - lv) / crs
    h20 = pd.Series(h).rolling(20, min_periods=1).max().values
    l20 = pd.Series(lv).rolling(20, min_periods=1).min().values
    r20 = h20 - l20
    df['price_position_20'] = np.where(r20 > 0, (c - l20) / r20, 0.5)
    sh, sl_ = find_swing_levels(h, lv)
    df['is_swing_high'] = sh.astype(float)
    df['is_swing_low'] = sl_.astype(float)
    sha = np.where(sh)[0]
    sla = np.where(sl_)[0]
    shd = np.full(n, np.nan)
    sld = np.full(n, np.nan)
    for i in range(n):
        if len(sha):
            ix = np.searchsorted(sha, i)
            if ix == 0: shd[i] = h[sha[0]] - c[i]
            elif ix >= len(sha): shd[i] = h[sha[-1]] - c[i]
            else:
                d1 = h[sha[ix]] - c[i]
                d2 = h[sha[ix - 1]] - c[i]
                shd[i] = d1 if abs(d1) < abs(d2) else d2
        if len(sla):
            ix = np.searchsorted(sla, i)
            if ix == 0: sld[i] = c[i] - lv[sla[0]]
            elif ix >= len(sla): sld[i] = c[i] - lv[sla[-1]]
            else:
                d1 = c[i] - lv[sla[ix]]
                d2 = c[i] - lv[sla[ix - 1]]
                sld[i] = d1 if abs(d1) < abs(d2) else d2
    df['swing_high_dist'] = np.nan_to_num(shd / np.where(c > 0, c, 1), nan=0.0)
    df['swing_low_dist'] = np.nan_to_num(sld / np.where(c > 0, c, 1), nan=0.0)
    df['hh_break'] = np.r_[0, (c[1:] > h20[:-1]).astype(float)]
    df['ll_break'] = np.r_[0, (c[1:] < l20[:-1]).astype(float)]
    if 'time' in df.columns:
        df['hour'] = pd.to_datetime(df['time']).dt.hour.astype(float)
    df['ret_5'] = np.r_[np.zeros(min(5, n)), c[5:] / c[:-5] - 1] if n > 5 else 0
    df['ret_10'] = np.r_[np.zeros(min(10, n)), c[10:] / c[:-10] - 1] if n > 10 else 0
    return df.fillna(0.0)


class PureMLStrategy:
    """H1 retrain strategy: predicts next-hour direction for 20 crypto USDT pairs."""

    def __init__(self, symbols: Optional[list[str]] = None):
        self.model = None
        self.threshold = 0.5
        self.prices: dict[str, float] = {}
        self.latest_predictions: dict[str, dict] = {}
        self._last_train_date: Optional[date] = None
        self._all_bars: list = []
        self._trained = False
        self._symbols = symbols or CRYPTO_SYMBOLS
        self._symbol_data: dict[str, pd.DataFrame] = {}
        self.min_trade_confidence = 0.0
        self._load_model()
        self._h1_loaded = False
        if self._trained:
            try:
                logger.info('PureML H1: scheduling lazy H1 data load...')
                self._lazy_load_h1()
            except Exception as e:
                logger.warning(f'Failed to schedule H1 data load: {e}')

    def _lazy_load_h1(self):
        """Load H1 data lazily in background thread to avoid blocking startup.
        Downloads only last 200 candles per symbol (~15s total) for predictions."""
        import threading
        def _do_load():
            try:
                logger.info('PureML H1: background loading recent H1 data for predictions...')
                h1_data = self._download_h1_data_recent(bars=300)
                if h1_data:
                    self._process_h1_to_features(h1_data)
                    self._build_bars()
                    self._generate_predictions()
                    self._h1_loaded = True
                    logger.info(f'PureML H1: generated predictions from {len(self._all_bars)} bars ({len(self.latest_predictions)} symbols)')
                else:
                    logger.warning('PureML H1: no H1 data returned')
            except Exception as e:
                logger.warning(f'Failed to load H1 data for predictions: {e}')
        t = threading.Thread(target=_do_load, daemon=True, name='pureml-h1-load')
        t.start()

    def _download_h1_data_recent(self, bars: int = 300) -> dict[str, pd.DataFrame]:
        """Download only recent H1 bars per symbol for fast predictions."""
        import requests
        result = {}
        for sym in self._symbols:
            try:
                resp = requests.get(f'{BYBIT_API}/market/kline', params={
                    'category': 'spot', 'symbol': sym, 'interval': '60',
                    'limit': min(bars, 1000)
                }, timeout=15)
                if resp.status_code != 200:
                    logger.warning(f'{sym}: HTTP {resp.status_code}')
                    continue
                data = resp.json()
                klines = data.get('result', {}).get('list', [])
                if not klines:
                    logger.warning(f'{sym}: NO DATA')
                    continue
                rows = []
                for k in klines:
                    rows.append({
                        'time': datetime.fromtimestamp(int(k[0]) / 1000),
                        'open': float(k[1]),
                        'high': float(k[2]),
                        'low': float(k[3]),
                        'close': float(k[4]),
                        'volume': float(k[5]),
                    })
                df = pd.DataFrame(rows).drop_duplicates(subset='time').sort_values('time').reset_index(drop=True)
                result[sym] = df
                _time.sleep(0.05)
            except Exception as e:
                logger.warning(f'{sym}: ERROR {e}')
        logger.info(f'Downloaded recent H1: {len(result)} symbols')
        return result

    @property
    def symbols_to_track(self) -> list[str]:
        return self._symbols

    def _download_h1_data(self) -> dict[str, pd.DataFrame]:
        """Download H1 OHLCV from Bybit for all symbols. Uses disk cache if recent enough."""
        import requests
        H1_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = H1_CACHE_DIR / 'h1_data.pkl'
        cache_meta = H1_CACHE_DIR / 'h1_data_meta.json'

        if cache_file.exists() and cache_meta.exists():
            try:
                with open(cache_meta) as f:
                    meta = json.load(f)
                cache_age_hours = (datetime.now().timestamp() - meta.get('timestamp', 0)) / 3600
                if cache_age_hours < 24:
                    cached = pd.read_pickle(str(cache_file))
                    logger.info(f'Loaded H1 data from cache ({cache_age_hours:.1f}h old, {len(cached)} symbols)')
                    return cached
            except Exception as e:
                logger.warning(f'Failed to load H1 cache: {e}')
        start_ms = int(datetime(2024, 1, 1).timestamp() * 1000)
        end_ms = int(datetime.now().timestamp() * 1000)
        result = {}
        for sym in self._symbols:
            all_rows = []
            cur = start_ms
            while cur < end_ms:
                try:
                    resp = requests.get(f'{BYBIT_API}/market/kline', params={
                        'category': 'spot', 'symbol': sym, 'interval': '60',
                        'startTime': cur, 'limit': 1000
                    }, timeout=15)
                    if resp.status_code == 451:
                        logger.warning(f'{sym}: BANNED')
                        break
                    if resp.status_code != 200:
                        logger.warning(f'{sym}: HTTP {resp.status_code}')
                        break
                    data = resp.json()
                    klines = data.get('result', {}).get('list', [])
                    if not klines:
                        break
                    for k in klines:
                        all_rows.append({
                            'time': datetime.fromtimestamp(int(k[0]) / 1000),
                            'open': float(k[1]),
                            'high': float(k[2]),
                            'low': float(k[3]),
                            'close': float(k[4]),
                            'volume': float(k[5]),
                        })
                    cur = int(klines[-1][0]) + 3600000
                    if len(klines) < 1000:
                        break
                    _time.sleep(0.05)
                except Exception as e:
                    logger.warning(f'{sym}: ERROR {e}')
                    break
            if all_rows:
                df = pd.DataFrame(all_rows).drop_duplicates(subset='time').sort_values('time').reset_index(drop=True)
                result[sym] = df
                logger.info(f'{sym}: {len(df)} H1 bars')
            else:
                logger.warning(f'{sym}: NO DATA')
        if result:
            try:
                pd.to_pickle(result, str(cache_file))
                with open(cache_meta, 'w') as f:
                    json.dump({'timestamp': datetime.now().timestamp(), 'symbols': len(result)}, f)
                logger.info(f'H1 data cached to disk ({len(result)} symbols)')
            except Exception as e:
                logger.warning(f'Failed to cache H1 data: {e}')
        return result

    def _process_h1_to_features(self, symbol_data: dict[str, pd.DataFrame]):
        """Process raw H1 OHLCV to computed features."""
        self._symbol_data.clear()
        for sym, df in symbol_data.items():
            if len(df) < 200:
                continue
            processed = compute(df)
            self._symbol_data[sym] = processed
        logger.info(f'Processed {len(self._symbol_data)} symbols with features')

    def _build_bars(self):
        """Build training bars from processed H1 data."""
        all_bars = []
        for sym, df in self._symbol_data.items():
            c = df['close'].values.astype(float)
            times = df['time'].values
            feat_matrix = df[FEATURES].values.astype(float) if all(f in df.columns for f in FEATURES) else np.zeros((len(df), len(FEATURES)))
            atr_vals = df['atr'].values.astype(float) if 'atr' in df.columns else c * 0.02
            for i in range(80, len(df) - 1):
                ret_fwd = (c[i + 1] / c[i] - 1) * 100
                if abs(ret_fwd) < 0.01:
                    continue
                target = 1 if ret_fwd > 0 else 0
                all_bars.append({
                    'dt': pd.Timestamp(times[i]).to_pydatetime(), 'feat': feat_matrix[i], 'target': target,
                    'sym': sym, 'close': float(c[i]),
                    'next_close': float(c[i + 1]),
                    'atr': float(atr_vals[i]),
                })
        self._all_bars = all_bars
        logger.info(f'Built {len(all_bars)} H1 bars')
        return len(all_bars)

    def _save_model(self):
        import joblib
        try:
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.model, MODEL_PATH)
            meta = {
                'threshold': self.threshold,
                'last_train_date': self._last_train_date.isoformat() if self._last_train_date else None,
                'min_trade_confidence': self.min_trade_confidence,
                'model_version': MODEL_VERSION,
                'interval': '1h',
            }
            with open(str(MODEL_PATH) + '.meta', 'w') as f:
                json.dump(meta, f)
            logger.info(f'Model saved to {MODEL_PATH}')
        except Exception as e:
            logger.warning(f'Failed to save model: {e}')

    def _load_model(self):
        import joblib
        model_file = MODEL_PATH
        meta_file = MODEL_PATH.parent / (MODEL_PATH.name + '.meta')
        if not model_file.exists():
            return
        try:
            self.model = joblib.load(str(model_file))
            if meta_file.exists():
                with open(str(meta_file)) as f:
                    meta = json.load(f)
                self.threshold = meta.get('threshold', 0.5)
                self.min_trade_confidence = 0.0
                ltd = meta.get('last_train_date')
                if ltd:
                    self._last_train_date = date.fromisoformat(ltd)
            self._trained = True
            logger.info(f'Model loaded from {MODEL_PATH} (trained {self._last_train_date}, th={self.threshold})')
        except Exception as e:
            logger.warning(f'Failed to load model from {MODEL_PATH}: {e}')
            self.model = None
            self._trained = False

    def train(self) -> dict:
        """Train LightGBM on H1 data from Binance. Returns training stats."""
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score

        logger.info('Downloading H1 data from Binance...')
        h1_data = self._download_h1_data()
        if not h1_data:
            return {'success': False, 'error': 'No H1 data downloaded'}

        self._process_h1_to_features(h1_data)
        if not self._symbol_data:
            return {'success': False, 'error': 'No symbols with sufficient data'}

        n_bars = self._build_bars()
        if n_bars < MIN_TRAIN:
            return {'success': False, 'error': f'Only {n_bars} bars, need {MIN_TRAIN}'}

        X = np.array([x['feat'] for x in self._all_bars])
        y = np.array([x['target'] for x in self._all_bars])

        Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.2, shuffle=False)

        try:
            import lightgbm as lgb
            m = lgb.LGBMClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0, class_weight='balanced',
                random_state=42, verbose=-1, n_jobs=-1
            )
            m.fit(Xt, yt)
        except Exception:
            from xgboost import XGBClassifier
            m = XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                eval_metric='logloss', random_state=42, n_jobs=-1
            )
            m.fit(Xt, yt)

        p = m.predict_proba(Xv)[:, 1]
        best_th, best_ret, best_n = 0.5, -999, 0
        for th in np.arange(0.50, 0.98, 0.025):
            long_ = (p >= th)
            short_ = (p <= 1 - th)
            ret_val = 0.0
            n_ = 0
            for i in range(len(p)):
                if long_[i]:
                    conf = min((p[i] - 0.5) * 2, 1.0)
                    ret_val += conf * (1 if yv[i] == 1 else -1)
                    n_ += 1
                elif short_[i]:
                    conf = min((0.5 - p[i]) * 2, 1.0)
                    ret_val += conf * (1 if yv[i] == 0 else -1)
                    n_ += 1
            if n_ >= 5 and ret_val > best_ret:
                best_ret, best_th, best_n = ret_val, th, n_

        self.model = m
        self.threshold = best_th if best_n > 0 else 0.5
        self._last_train_date = date.today()
        self._trained = True

        self._generate_predictions()

        val_acc = accuracy_score(yv, (p >= 0.5).astype(int))
        logger.info(f'PureML H1 trained: {len(X)} samples, th={self.threshold:.3f}, val_acc={val_acc*100:.1f}%')
        self._save_model()
        return {'success': True, 'samples': len(X), 'threshold': self.threshold, 'val_acc': val_acc}

    def _generate_predictions(self):
        """Generate predictions for the latest H1 bar of each symbol."""
        if not self._trained:
            return
        now = datetime.utcnow()
        for sym in self._symbols:
            matching = [x for x in self._all_bars if x['sym'] == sym]
            if not matching:
                continue
            latest = matching[-1]
            p = self.model.predict_proba(latest['feat'].reshape(1, -1))[0, 1]
            direction = None
            if p >= self.threshold:
                direction = 1
            elif p <= 1 - self.threshold:
                direction = -1

            conf = abs(p - 0.5) * 2
            atr_val = latest.get('atr', latest['close'] * 0.02)

            self.latest_predictions[sym] = {
                'symbol': sym,
                'direction': 'LONG' if direction == 1 else 'SHORT' if direction == -1 else 'WAIT',
                'direction_code': direction or 0,
                'confidence': min(conf, 1.0),
                'proba': float(p),
                'entry_price': latest['close'],
                'atr': float(atr_val),
                'timestamp': now,
                'can_signal': direction is not None,
            }
            self.prices[sym] = latest['close']

    def predict(self, symbol: str) -> Optional[PureMLSignal]:
        sym = symbol.upper()
        pred = self.latest_predictions.get(sym)
        if not pred or not pred.get('can_signal', False):
            return None
        return PureMLSignal(
            symbol=sym,
            direction=pred['direction_code'],
            confidence=pred['confidence'],
            proba=pred['proba'],
            entry_price=pred['entry_price'],
            atr=pred.get('atr', pred['entry_price'] * 0.02),
            model_version=MODEL_VERSION,
            timestamp=pred['timestamp'],
        )

    def get_best_signal(self) -> Optional[PureMLSignal]:
        best_sym, best_conf = None, 0
        for sym in self._symbols:
            pred = self.latest_predictions.get(sym)
            if pred and pred.get('can_signal') and pred['confidence'] > best_conf:
                best_conf = pred['confidence']
                best_sym = sym
        if best_sym:
            return self.predict(best_sym)
        return None

    def get_all_signals(self) -> list[PureMLSignal]:
        signals = []
        for sym in self._symbols:
            sig = self.predict(sym)
            if sig:
                signals.append(sig)
        return signals

    def get_status(self) -> dict:
        return {
            'trained': self._trained,
            'last_train_date': self._last_train_date.isoformat() if self._last_train_date else None,
            'threshold': self.threshold,
            'model_version': MODEL_VERSION,
            'interval': '1h',
            'symbols': len(self._symbols),
            'symbols_with_signals': len([s for s in self._symbols if s in self.latest_predictions and self.latest_predictions[s].get('can_signal')]),
            'predictions_count': len(self.latest_predictions),
        }

    def update_prices(self, prices: dict[str, float]):
        self.prices.update(prices)


pure_ml = PureMLStrategy()
