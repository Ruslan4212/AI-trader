#!/usr/bin/env python3
"""
Daily (D1) Stoch+MA+RSI + SMC + ML Filter
===========================================
1h данные ресемплятся в D1. Сигналы по Stochastic + MA + RSI + SMC структуре.
ML (LightGBM) ежедневно фильтрует ложные сигналы.
Риск 1.5% на сделку (вместо 3.5% на 1h), SL = 1.5× ATR(14) дневной.
"""

import sys, warnings
from pathlib import Path
from datetime import date
from collections import defaultdict
from typing import Optional, List, Tuple
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

BASE = Path(__file__).parent
DATA_DIR = BASE / 'backend' / 'data' / 'moex'
sys.path.insert(0, str(BASE))
from backend.app.ml.train_smc_poi import find_swing_levels, COMMISSION_PCT, SLIPPAGE_PCT

# Daily risk params (lower than 1h)
RISK_PCT = 0.015  # 1.5% risk per trade on daily
MAX_LEVERAGE = 5
INITIAL_CAPITAL = 20_000.0
START_DATE = date(2024, 1, 1)
END_DATE = date.today()
MIN_TRADES_FOR_TRAIN = 20

FEATURE_NAMES = [
    'stoch_k', 'stoch_d', 'rsi',
    'ma_dist_20', 'ma_dist_50',
    'atr_ratio', 'vol_ratio_5',
    'candle_body', 'candle_upper', 'candle_lower',
    'price_position_20',
    'swing_high_dist', 'swing_low_dist',
    'is_swing_high', 'is_swing_low',
    'hh_break', 'll_break', 'hour',
    'ret_5', 'ret_10',
]

STOCH_K = 14; STOCH_D = 3; STOCH_SMOOTH = 3
RSI_PERIOD = 14; EMA_FAST = 20; EMA_SLOW = 50
ATR_PERIOD = 14; RR_RATIO = 3.0; TRAIL_MULT = 1.5
STOCH_OVERSOLD = 20; STOCH_OVERBOUGHT = 80
MIN_SIGNAL_GAP = 3  # bars between signals on same symbol


def resample_daily(df: pd.DataFrame) -> pd.DataFrame:
    df = df.set_index('time').resample('D').agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum',
    }).dropna().reset_index()
    return df


def compute_indicators(df: pd.DataFrame):
    c, h, l_vals, o, v = (df[c].values.astype(float) for c in ['close', 'high', 'low', 'open', 'volume'])
    n = len(df)
    df = df.copy()

    # Stochastic
    ll = pd.Series(l_vals).rolling(STOCH_K).min().values
    hh = pd.Series(h).rolling(STOCH_K).max().values
    rng = hh - ll
    stoch_raw = np.where(rng > 0, (c - ll) / rng * 100, 50.0)
    stoch_k = pd.Series(stoch_raw).rolling(STOCH_D).mean().values
    stoch_d = pd.Series(stoch_k).rolling(STOCH_SMOOTH).mean().values
    df['stoch_k'] = np.nan_to_num(stoch_k, nan=50.0)
    df['stoch_d'] = np.nan_to_num(stoch_d, nan=50.0)

    # RSI
    delta = c - np.roll(c, 1)
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_g = pd.Series(gain).ewm(alpha=1/RSI_PERIOD, adjust=False).mean().values
    avg_l = pd.Series(loss).ewm(alpha=1/RSI_PERIOD, adjust=False).mean().values
    df['rsi'] = np.nan_to_num(100 - 100 / (1 + avg_g / np.where(avg_l > 0, avg_l, np.nan)), nan=50.0)

    # EMA
    df['ema20'] = pd.Series(c).ewm(span=EMA_FAST).mean().values
    df['ema50'] = pd.Series(c).ewm(span=EMA_SLOW).mean().values
    df['ma_dist_20'] = c / np.where(df['ema20'].values > 0, df['ema20'].values, c) - 1
    df['ma_dist_50'] = c / np.where(df['ema50'].values > 0, df['ema50'].values, c) - 1

    # ATR
    tr = np.maximum(np.maximum(np.abs(h - l_vals), np.abs(h - np.roll(c, 1))), np.abs(l_vals - np.roll(c, 1)))
    tr[0] = np.nan
    df['atr'] = pd.Series(tr).rolling(ATR_PERIOD).mean().values
    df['atr_ratio'] = df['atr'].values / np.where(c > 0, c, np.nan)

    # Volume
    df['vol_ma5'] = pd.Series(v).rolling(5, min_periods=1).mean().values
    df['vol_ratio_5'] = v / np.where(df['vol_ma5'].values > 0, df['vol_ma5'].values, 1.0)

    # Candle
    cr = h - l_vals
    cr_safe = np.where(cr > 0, cr, np.nan)
    df['candle_body'] = np.abs(c - o) / cr_safe
    df['candle_upper'] = (h - np.maximum(o, c)) / cr_safe
    df['candle_lower'] = (np.minimum(o, c) - l_vals) / cr_safe

    # Price position
    h20 = pd.Series(h).rolling(20, min_periods=1).max().values
    l20 = pd.Series(l_vals).rolling(20, min_periods=1).min().values
    rng20 = h20 - l20
    df['price_position_20'] = np.where(rng20 > 0, (c - l20) / rng20, 0.5)

    # Swing levels
    swings_high, swings_low = find_swing_levels(h, l_vals)
    df['is_swing_high'] = swings_high.astype(float)
    df['is_swing_low'] = swings_low.astype(float)

    sh_arr = np.where(swings_high)[0]
    sl_arr = np.where(swings_low)[0]
    sh_dist = np.full(n, np.nan)
    sl_dist = np.full(n, np.nan)
    for i in range(n):
        if len(sh_arr) > 0:
            idx = np.searchsorted(sh_arr, i)
            if idx == 0:
                sh_dist[i] = h[sh_arr[0]] - c[i]
            elif idx >= len(sh_arr):
                sh_dist[i] = h[sh_arr[-1]] - c[i]
            else:
                d1 = h[sh_arr[idx]] - c[i]; d2 = h[sh_arr[idx-1]] - c[i]
                sh_dist[i] = d1 if abs(d1) < abs(d2) else d2
        if len(sl_arr) > 0:
            idx = np.searchsorted(sl_arr, i)
            if idx == 0:
                sl_dist[i] = c[i] - l_vals[sl_arr[0]]
            elif idx >= len(sl_arr):
                sl_dist[i] = c[i] - l_vals[sl_arr[-1]]
            else:
                d1 = c[i] - l_vals[sl_arr[idx]]; d2 = c[i] - l_vals[sl_arr[idx-1]]
                sl_dist[i] = d1 if abs(d1) < abs(d2) else d2
    df['swing_high_dist'] = np.nan_to_num(sh_dist / np.where(c > 0, c, 1), nan=0.0)
    df['swing_low_dist'] = np.nan_to_num(sl_dist / np.where(c > 0, c, 1), nan=0.0)

    df['hh_break'] = np.r_[0, (c[1:] > h20[:-1]).astype(float)]
    df['ll_break'] = np.r_[0, (c[1:] < l20[:-1]).astype(float)]

    if 'time' in df.columns:
        df['hour'] = pd.to_datetime(df['time']).dt.hour.astype(float)

    df['ret_5'] = np.r_[np.zeros(min(5, n)), c[5:] / c[:-5] - 1] if n > 5 else 0
    df['ret_10'] = np.r_[np.zeros(min(10, n)), c[10:] / c[:-10] - 1] if n > 10 else 0

    return df.fillna(0.0)


def generate_signals(df: pd.DataFrame) -> List[dict]:
    signals = []
    WARMUP = 60
    n = len(df)
    last_signal_idx = defaultdict(int)

    for i in range(WARMUP, n):
        sk = df.iloc[i]['stoch_k']; sd = df.iloc[i]['stoch_d']
        skp = df.iloc[i-1]['stoch_k']; sdp = df.iloc[i-1]['stoch_d']
        rsi = df.iloc[i]['rsi']; close = df.iloc[i]['close']
        ema50 = df.iloc[i]['ema50']; atr = df.iloc[i]['atr']
        ema20 = df.iloc[i]['ema20']

        direction = 0

        # LONG: Stoch crossover oversold + price > EMA50 + RSI > 40
        if (skp < sdp and sk >= sd and sk < STOCH_OVERSOLD * 1.2 and
            close > ema50 * 0.97 and rsi > 35):
            direction = 1
        # SHORT: Stoch crossover overbought + price < EMA50 + RSI < 60
        elif (skp > sdp and sk <= sd and sk > STOCH_OVERBOUGHT * 0.8 and
              close < ema50 * 1.03 and rsi < 65):
            direction = -1

        if direction == 0:
            continue

        # Min gap between signals
        sym = 'dummy'
        if i - last_signal_idx.get(sym, -100) < MIN_SIGNAL_GAP:
            continue
        last_signal_idx[sym] = i

        sl_pct = max(atr * 1.5 / close, 0.005)
        if direction == 1:
            sl_price = close * (1 - sl_pct)
            tp_price = close * (1 + sl_pct * RR_RATIO)
        else:
            sl_price = close * (1 + sl_pct)
            tp_price = close * (1 - sl_pct * RR_RATIO)

        fmap = {name: i for i, name in enumerate(FEATURE_NAMES)}
        feat = np.zeros(len(FEATURE_NAMES))
        for col in FEATURE_NAMES:
            if col in df.columns:
                feat[fmap[col]] = float(df.iloc[i][col])

        signals.append({
            'idx': i, 'time': df.iloc[i]['time'],
            'direction': direction,
            'sl_price': sl_price, 'tp_price': tp_price,
            'sl_pct': sl_pct, 'entry_price': close,
            'features': feat,
        })

    return signals


def simulate_trade(df: pd.DataFrame, sig: dict) -> float:
    entry_idx = sig['idx']; direction = sig['direction']
    sl_price = sig['sl_price']; tp_price = sig['tp_price']
    sl_pct = sig['sl_pct']

    if sl_pct <= 0:
        return 0.0
    position_mult = min(RISK_PCT / sl_pct, MAX_LEVERAGE)

    entry = float(df.iloc[entry_idx]['close'])
    entry_price = entry * (1 + SLIPPAGE_PCT) if direction == 1 else entry * (1 - SLIPPAGE_PCT)

    max_lookahead = min(entry_idx + 60, len(df))  # max 60 days hold
    if entry_idx + 1 >= max_lookahead:
        return 0.0

    ohlc = df[['open', 'high', 'low', 'close']].values
    exit_price = None
    trail_activated = False
    best_price = entry_price
    sl = float(sl_price)
    reversal_count = 0
    risk_r = abs(entry - sl_price)

    for j in range(entry_idx + 1, max_lookahead):
        high, low, close = float(ohlc[j][1]), float(ohlc[j][2]), float(ohlc[j][3])

        if direction == 1:
            if high > best_price:
                best_price = high
            if not trail_activated and (best_price - entry_price) >= TRAIL_MULT * risk_r:
                trail_activated = True
                sl = max(sl, entry_price)
            if trail_activated:
                sl = max(sl, best_price - TRAIL_MULT * risk_r)
            if low <= sl:
                exit_price = sl; break
            if high >= tp_price:
                exit_price = tp_price; break
            if not trail_activated:
                if close < entry_price:
                    reversal_count += 1
                    if reversal_count >= 2:
                        exit_price = close; break
                else:
                    reversal_count = 0
        else:
            if low < best_price:
                best_price = low
            if not trail_activated and (entry_price - best_price) >= TRAIL_MULT * risk_r:
                trail_activated = True
                sl = min(sl, entry_price)
            if trail_activated:
                sl = min(sl, best_price + TRAIL_MULT * risk_r)
            if high >= sl:
                exit_price = sl; break
            if low <= tp_price:
                exit_price = tp_price; break
            if not trail_activated:
                if close > entry_price:
                    reversal_count += 1
                    if reversal_count >= 2:
                        exit_price = close; break
                else:
                    reversal_count = 0

    if exit_price is None:
        exit_price = ohlc[min(entry_idx + 1, len(df) - 1)][3]

    move = (exit_price / entry_price - 1) * direction
    cost_pct = position_mult * (COMMISSION_PCT * 2 + SLIPPAGE_PCT)
    return move * position_mult - cost_pct


class Filter:
    def __init__(self):
        self.model = None; self.threshold = 0.5
        self._X, self._y = [], []

    def add(self, feat, outcome):
        self._X.append(feat.copy()); self._y.append(outcome)

    @property
    def n(self):
        return len(self._y)

    def retrain(self):
        if len(self._y) < MIN_TRADES_FOR_TRAIN:
            return {'status': 'insufficient', 'samples': len(self._y)}
        X = np.array(self._X); y = np.array(self._y)
        split = int(len(X) * 0.8)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        try:
            import lightgbm as lgb
            model = lgb.LGBMClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0, class_weight='balanced',
                random_state=42, verbose=-1, n_jobs=-1,
            )
            model.fit(X_train, y_train)
        except Exception:
            from xgboost import XGBClassifier
            model = XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0,
                eval_metric='logloss', random_state=42, n_jobs=-1,
            )
            model.fit(X_train, y_train)

        proba = model.predict_proba(X_val)[:, 1]
        best_thresh, best_prec = 0.5, 0.0
        for thresh in np.arange(0.35, 0.90, 0.025):
            preds = (proba >= thresh).astype(int)
            tp = (preds == 1) & (y_val == 1)
            fp = (preds == 1) & (y_val == 0)
            fn = (preds == 0) & (y_val == 1)
            prec = tp.sum() / max(tp.sum() + fp.sum(), 1)
            rec = tp.sum() / max(tp.sum() + fn.sum(), 1)
            if prec >= 0.50 and rec >= 0.03 and (preds == 1).sum() >= 3 and prec > best_prec:
                best_prec, best_thresh = prec, thresh

        self.model = model; self.threshold = best_thresh
        return {'status': 'ok', 'samples': len(y), 'threshold': best_thresh, 'val_precision': best_prec}

    def predict(self, feat) -> Tuple[bool, float]:
        if self.model is None:
            return True, 0.5
        p = self.model.predict_proba(feat.reshape(1, -1))[0, 1]
        return bool(p >= self.threshold), float(p)


def run(symbol_subset=None):
    print('=' * 66)
    print('  DAILY D1 STRATEGY — Stoch+MA+RSI+SMC + ML FILTER')
    print(f'  Period: {START_DATE} to {END_DATE}')
    print('=' * 66)

    print('\n[1] Loading & resampling to D1...')
    files = sorted(DATA_DIR.glob('*_1h.parquet')) or sorted(DATA_DIR.glob('*.parquet'))
    symbols = {}
    for f in files:
        try:
            df = pd.read_parquet(f)
            if 'time' not in df.columns: continue
            df['time'] = pd.to_datetime(df['time'])
            df = df.sort_values('time').reset_index(drop=True)
            cols = {c: c for c in ['open', 'high', 'low', 'close', 'volume'] if c in df.columns}
            if any(k not in cols for k in ['open', 'high', 'low', 'close']): continue
            df = df[['time'] + list(cols.keys())]
            if len(df) < 300: continue
            sym = f.stem
            if 'USDT' not in sym: continue
            if symbol_subset and sym not in symbol_subset: continue
            df_daily = resample_daily(df)
            if len(df_daily) < 200: continue
            symbols[sym] = df_daily
        except Exception as e:
            print(f'  Error {f.name}: {e}')
    print(f'  Symbols: {len(symbols)}')

    print('\n[2] Computing indicators & signals (D1)...')
    all_sigs = []
    for sym, df in symbols.items():
        try:
            df_i = compute_indicators(df)
            sigs = generate_signals(df_i)
            for s in sigs:
                s['symbol'] = sym; s['df'] = df
            all_sigs.extend(sigs)
        except Exception as e:
            print(f'  Error {sym}: {e}')
    all_sigs.sort(key=lambda x: x['time'])
    start_ts = pd.Timestamp(START_DATE)
    end_ts = pd.Timestamp(END_DATE) + pd.Timedelta(days=1)
    all_sigs = [s for s in all_sigs if start_ts <= s['time'] <= end_ts]
    print(f'  Signals: {len(all_sigs)}')

    if not all_sigs:
        print('  No signals!'); return

    print('\n[3] Walk-forward...')
    daily = defaultdict(list)
    for s in all_sigs:
        daily[s['time'].date()].append(s)
    days = sorted(daily)
    print(f'  Days: {len(days)}')

    filt = Filter()
    approved = []; unfiltered = []
    equity = INITIAL_CAPITAL; peak = equity
    monthly = defaultdict(float)
    trained = []

    for di, day in enumerate(days):
        sigs = daily[day]

        if di > 0 and filt.n >= MIN_TRADES_FOR_TRAIN and (not trained or di - trained[-1] > 1):
            st = filt.retrain()
            if st['status'] == 'ok':
                trained.append(di)

        for sig in sigs:
            pnl = simulate_trade(sig['df'], sig)
            outcome = 1 if pnl > 0 else 0
            unfiltered.append({'outcome': outcome})

            ok, proba = filt.predict(sig['features'])
            if not ok:
                continue

            pnl_val = equity * pnl
            equity += pnl_val
            peak = max(peak, equity)
            approved.append({'outcome': outcome, 'pnl_value': pnl_val, 'pnl_ratio': pnl})
            monthly[f'{day.year}-{day.month:02d}'] += pnl_val
            filt.add(sig['features'], outcome)
            if 'df' in sig:
                del sig['df']

        if (di + 1) % 30 == 0 or di == 0:
            ret = (equity - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
            dd = (equity - peak) / peak * 100
            print(f'  {day}  Eq:{equity:>8.0f}  Ret:{ret:>+6.2f}%  '
                  f'Trades:{len(approved):>3d}  DD:{dd:>5.2f}%  '
                  f'Retr:{len(trained)}', flush=True)

    n_a, n_u = len(approved), len(unfiltered)
    w_a = sum(1 for t in approved if t['outcome'] == 1)
    w_u = sum(1 for t in unfiltered if t['outcome'] == 1)
    wr_a = w_a / max(n_a, 1) * 100
    wr_u = w_u / max(n_u, 1) * 100

    pk2 = INITIAL_CAPITAL; eq2 = INITIAL_CAPITAL; mdd = 0.0
    for t in approved:
        eq2 += t['pnl_value']
        pk2 = max(pk2, eq2)
        mdd = min(mdd, (eq2 - pk2) / pk2)

    tr = (equity - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    gw = sum(t['pnl_value'] for t in approved if t['outcome'] == 1) or 0
    gl = abs(sum(t['pnl_value'] for t in approved if t['outcome'] == 0)) or 1
    pf = gw / gl
    ap = sum(t['pnl_value'] for t in approved) / max(n_a, 1)
    aw = gw / max(w_a, 1)
    al = gl / max(n_a - w_a, 1)
    ma = max(sum(1 for v in monthly.values() if v != 0), 1)
    amp = sum(monthly.values()) / max(len(monthly), 1) / INITIAL_CAPITAL * 100

    print(f'''
  {"="*54}
  RESULTS
  {"="*54}
  {"Metric":<22} {"Unfiltered":>12} {"ML-Filtered":>12}
  {"-"*46}
  Trades            {n_u:>12d} {n_a:>12d}
  Win Rate          {wr_u:>11.1f}% {wr_a:>11.1f}%
  Wins              {w_u:>12d} {w_a:>12d}
  Losses            {n_u-w_u:>12d} {n_a-w_a:>12d}
  Return: {tr:+.2f}%  Final: {equity:,.0f}  DD: {mdd*100:.2f}%  PF: {pf:.2f}
  Avg: {ap:+.2f}  Win: {aw:.2f}  Loss: {al:.2f}  W/L: {abs(aw)/max(abs(al),1):.2f}
  Monthly: {amp:+.2f}%  T/M: {n_a/ma:.1f}  ProfMo: {sum(1 for v in monthly.values() if v > 0)}/{ma}
''')
    for mo in sorted(monthly):
        print(f'  {mo}: {monthly[mo]:+,.0f} ({monthly[mo]/INITIAL_CAPITAL*100:+.2f}%)')
    print(f'  Model threshold: {filt.threshold:.3f}')


if __name__ == '__main__':
    run(['BTCUSDT_1h', 'ETHUSDT_1h', 'SOLUSDT_1h'])
