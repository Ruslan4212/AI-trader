#!/usr/bin/env python3
"""
Stochastic + MA + RSI + SMC + ML Signal Filter
===============================================
Сигналы: Stochastic crossover + MA trend + RSI confirmation + SMC структура.
ML (LightGBM) ежедневно фильтрует ложные сигналы.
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
from backend.app.ml.train_smc_poi import find_swing_levels, COMMISSION_PCT, SLIPPAGE_PCT, RISK_PCT, MAX_LEVERAGE

INITIAL_CAPITAL = 20_000.0
START_DATE = date(2024, 1, 1)
END_DATE = date.today()
MIN_TRADES_FOR_TRAIN = 30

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

# Параметры стратегии
STOCH_K = 14
STOCH_D = 3
STOCH_SMOOTH = 3
RSI_PERIOD = 14
EMA_FAST = 20
EMA_SLOW = 50
ATR_PERIOD = 14
RR_RATIO = 3.0  # TP = RR * SL
TRAIL_MULT = 1.5  # trail activated after TRAIL_MULT * SL in profit
MIN_SIGNAL_GAP = 5  # минимум баров между сигналами по одному инструменту
MAX_POSITIONS = 5  # not implemented (sequential simulation)
STOCH_OVERSOLD = 20
STOCH_OVERBOUGHT = 80


def compute_indicators(df: pd.DataFrame):
    """Add indicator columns to DataFrame."""
    c, h, l_vals, o, v = df['close'].values.astype(float), df['high'].values.astype(float), df['low'].values.astype(float), df['open'].values.astype(float), df['volume'].values.astype(float)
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
    sh_idx = set(np.where(swings_high)[0])
    sl_idx = set(np.where(swings_low)[0])
    df['is_swing_high'] = swings_high.astype(float)
    df['is_swing_low'] = swings_low.astype(float)

    # Distance to nearest swing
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
                d1 = h[sh_arr[idx]] - c[i]
                d2 = h[sh_arr[idx-1]] - c[i]
                sh_dist[i] = d1 if abs(d1) < abs(d2) else d2
        if len(sl_arr) > 0:
            idx = np.searchsorted(sl_arr, i)
            if idx == 0:
                sl_dist[i] = c[i] - l_vals[sl_arr[0]]
            elif idx >= len(sl_arr):
                sl_dist[i] = c[i] - l_vals[sl_arr[-1]]
            else:
                d1 = c[i] - l_vals[sl_arr[idx]]
                d2 = c[i] - l_vals[sl_arr[idx-1]]
                sl_dist[i] = d1 if abs(d1) < abs(d2) else d2
    df['swing_high_dist'] = np.nan_to_num(sh_dist / np.where(c > 0, c, 1), nan=0.0)
    df['swing_low_dist'] = np.nan_to_num(sl_dist / np.where(c > 0, c, 1), nan=0.0)

    # HH/LL break
    df['hh_break'] = 0.0
    df['ll_break'] = 0.0
    df.loc[1:, 'hh_break'] = (c[1:] > h20[:-1]).astype(float)
    df.loc[1:, 'll_break'] = (c[1:] < l20[:-1]).astype(float)

    # Hour
    if 'time' in df.columns:
        df['hour'] = pd.to_datetime(df['time']).dt.hour.astype(float)

    # Returns
    df['ret_5'] = 0.0
    df['ret_10'] = 0.0
    if n > 5:
        df.loc[5:, 'ret_5'] = c[5:] / c[:-5] - 1
    if n > 10:
        df.loc[10:, 'ret_10'] = c[10:] / c[:-10] - 1

    df = df.fillna(0.0)
    return df


def generate_signals(df: pd.DataFrame) -> List[dict]:
    """Generate entry signals based on Stoch + MA + RSI + SMC."""
    signals = []
    WARMUP = 100
    n = len(df)

    for i in range(WARMUP, n):
        stoch_k = df.iloc[i]['stoch_k']
        stoch_d = df.iloc[i]['stoch_d']
        stoch_k_prev = df.iloc[i - 1]['stoch_k']
        stoch_d_prev = df.iloc[i - 1]['stoch_d']
        rsi = df.iloc[i]['rsi']
        close = df.iloc[i]['close']
        ema20 = df.iloc[i]['ema20']
        ema50 = df.iloc[i]['ema50']
        atr = df.iloc[i]['atr']
        swing_high_dist = df.iloc[i]['swing_high_dist']
        swing_low_dist = df.iloc[i]['swing_low_dist']

        direction = 0

        # LONG: Stoch cross above %D in oversold, price above EMA50, RSI > 40
        if (stoch_k_prev < stoch_d_prev and stoch_k >= stoch_d and
            stoch_k < STOCH_OVERSOLD * 1.1 and
            close > ema50 * 0.98 and
            rsi > 35 and rsi < 70):
            direction = 1

        # SHORT: Stoch cross below %D in overbought, price below EMA50, RSI < 60
        elif (stoch_k_prev > stoch_d_prev and stoch_k <= stoch_d and
              stoch_k > STOCH_OVERBOUGHT * 0.9 and
              close < ema50 * 1.02 and
              rsi < 65 and rsi > 30):
            direction = -1

        if direction == 0:
            continue

        # SL/TP
        sl_pct = max(atr * 1.5 / close, 0.003)
        if direction == 1:
            sl_price = close * (1 - sl_pct)
            tp_price = close * (1 + sl_pct * RR_RATIO)
        else:
            sl_price = close * (1 + sl_pct)
            tp_price = close * (1 - sl_pct * RR_RATIO)

        # Feature vector
        fmap = {name: i for i, name in enumerate(FEATURE_NAMES)}
        feat = np.zeros(len(FEATURE_NAMES))
        for col in FEATURE_NAMES:
            if col in df.columns:
                feat[fmap[col]] = float(df.iloc[i][col])

        signals.append({
            'idx': i,
            'time': df.iloc[i]['time'],
            'direction': direction,
            'sl_price': sl_price,
            'tp_price': tp_price,
            'sl_pct': sl_pct,
            'entry_price': close,
            'features': feat,
        })

    return signals


def simulate_trade_outcome(df: pd.DataFrame, sig: dict) -> float:
    """Simulate trade with SL/TP/trail exit, return return on equity."""
    entry_idx = sig['idx']
    direction = sig['direction']
    sl_price = sig['sl_price']
    tp_price = sig['tp_price']

    entry = float(df.iloc[entry_idx]['close'])
    risk_r = abs(entry - sl_price)
    sl_pct = sig['sl_pct']
    if sl_pct <= 0:
        return 0.0
    position_mult = min(RISK_PCT / sl_pct, MAX_LEVERAGE)

    # Entry slippage
    if direction == 1:
        entry_price = entry * (1 + SLIPPAGE_PCT)
    else:
        entry_price = entry * (1 - SLIPPAGE_PCT)

    max_lookahead = min(entry_idx + 100, len(df))
    if entry_idx + 1 >= max_lookahead:
        return 0.0

    ohlc = df[['open', 'high', 'low', 'close']].values
    exit_price = None
    trail_activated = False
    best_price = entry_price
    sl = float(sl_price)
    reversal_count = 0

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
                exit_price = sl
                break
            if high >= tp_price:
                exit_price = tp_price
                break
            if not trail_activated:
                if close < entry_price:
                    reversal_count += 1
                    if reversal_count >= 2:
                        exit_price = close
                        break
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
                exit_price = sl
                break
            if low <= tp_price:
                exit_price = tp_price
                break
            if not trail_activated:
                if close > entry_price:
                    reversal_count += 1
                    if reversal_count >= 2:
                        exit_price = close
                        break
                else:
                    reversal_count = 0

    if exit_price is None:
        exit_price = ohlc[min(entry_idx + 1, len(df) - 1)][3]

    move = (exit_price / entry_price - 1) * direction
    cost_pct = position_mult * (COMMISSION_PCT * 2 + SLIPPAGE_PCT)
    return move * position_mult - cost_pct


class DailySignalFilter:
    def __init__(self):
        self.model = None
        self.threshold = 0.5
        self._X, self._y = [], []

    def add_trade(self, features: np.ndarray, outcome: int):
        self._X.append(features.copy())
        self._y.append(outcome)

    @property
    def n_trades(self):
        return len(self._y)

    def retrain(self):
        if len(self._y) < MIN_TRADES_FOR_TRAIN:
            return {'status': 'insufficient', 'samples': len(self._y)}
        X = np.array(self._X)
        y = np.array(self._y)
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
        best_thresh, best_precision = 0.5, 0.0
        for thresh in np.arange(0.35, 0.90, 0.025):
            preds = (proba >= thresh).astype(int)
            tp = (preds == 1) & (y_val == 1)
            fp = (preds == 1) & (y_val == 0)
            fn = (preds == 0) & (y_val == 1)
            precision = tp.sum() / max(tp.sum() + fp.sum(), 1)
            recall = tp.sum() / max(tp.sum() + fn.sum(), 1)
            if precision >= 0.50 and recall >= 0.03 and (preds == 1).sum() >= 3:
                if precision > best_precision:
                    best_precision, best_thresh = precision, thresh

        self.model = model
        self.threshold = best_thresh
        return {'status': 'ok', 'samples': len(y), 'threshold': best_thresh,
                'val_precision': best_precision}

    def predict(self, features: np.ndarray) -> Tuple[bool, float]:
        if self.model is None:
            return True, 0.5
        proba = self.model.predict_proba(features.reshape(1, -1))[0, 1]
        return bool(proba >= self.threshold), float(proba)


def run_backtest(symbol_subset: Optional[List[str]] = None):
    print('=' * 66)
    print('  STOCH+MA+RSI+SMC + ML FILTER — WALK-FORWARD')
    print(f'  Period: {START_DATE} to {END_DATE}')
    print('=' * 66)

    print('\n[1] Loading data...')
    files = sorted(DATA_DIR.glob('*_1h.parquet')) or sorted(DATA_DIR.glob('*.parquet'))
    all_data = {}
    for f in files:
        try:
            df = pd.read_parquet(f)
            if 'time' not in df.columns:
                continue
            df['time'] = pd.to_datetime(df['time'])
            df = df.sort_values('time').reset_index(drop=True)
            cols = {c: c for c in ['open', 'high', 'low', 'close', 'volume'] if c in df.columns}
            if any(k not in cols for k in ['open', 'high', 'low', 'close']):
                continue
            df = df[['time'] + list(cols.keys())]
            if len(df) < 300:
                continue
            all_data[f.stem] = df
        except Exception as e:
            print(f'  Error {f.name}: {e}')

    symbols = {s: df for s, df in all_data.items() if 'USDT' in s}
    if symbol_subset:
        symbols = {s: df for s, df in symbols.items() if s in symbol_subset}
    print(f'  Symbols: {len(symbols)}')

    print('\n[2] Computing indicators and signals...')
    all_signals_flat = []
    for sym, df in symbols.items():
        try:
            df_i = compute_indicators(df)
            sigs = generate_signals(df_i)
            if len(sigs) < 3:
                continue
            for s in sigs:
                s['symbol'] = sym
                s['df'] = df  # keep original df for simulation
            all_signals_flat.extend(sigs)
        except Exception as e:
            print(f'  Error {sym}: {e}')

    all_signals_flat.sort(key=lambda x: x['time'])
    start_ts = pd.Timestamp(START_DATE)
    end_ts = pd.Timestamp(END_DATE) + pd.Timedelta(days=1)
    all_signals_flat = [s for s in all_signals_flat if start_ts <= s['time'] <= end_ts]
    print(f'  Total signals: {len(all_signals_flat)}')

    if not all_signals_flat:
        print('  No signals!')
        return

    print(f'\n[3] Walk-forward...')
    daily_signals = defaultdict(list)
    for s in all_signals_flat:
        daily_signals[s['time'].date()].append(s)
    all_days = sorted(daily_signals)
    print(f'  Trading days: {len(all_days)}')

    filt = DailySignalFilter()
    approved = []
    unfiltered = []
    equity = INITIAL_CAPITAL
    peak_equity = equity
    monthly_pnl = defaultdict(float)
    model_trained_days = []

    for day_idx, day in enumerate(all_days):
        signals = daily_signals[day]

        if day_idx > 0 and filt.n_trades >= MIN_TRADES_FOR_TRAIN:
            if not model_trained_days or day_idx - model_trained_days[-1] > 1:
                stats = filt.retrain()
                if stats['status'] == 'ok':
                    model_trained_days.append(day_idx)

        for sig in signals:
            pnl_ratio = simulate_trade_outcome(sig['df'], sig)
            outcome = 1 if pnl_ratio > 0 else 0
            unfiltered.append({'outcome': outcome})

            ok, proba = filt.predict(sig['features'])
            if not ok:
                continue

            pnl_val = equity * pnl_ratio
            equity += pnl_val
            peak_equity = max(peak_equity, equity)
            approved.append({'outcome': outcome, 'pnl_value': pnl_val, 'pnl_ratio': pnl_ratio})
            monthly_pnl[f'{day.year}-{day.month:02d}'] += pnl_val
            filt.add_trade(sig['features'], outcome)
            del sig['df']  # free memory

        if (day_idx + 1) % 30 == 0 or day_idx == 0:
            ret = (equity - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
            dd = (equity - peak_equity) / peak_equity * 100
            print(f'  {day}  Eq:{equity:>8.0f}  Ret:{ret:>+6.2f}%  '
                  f'Trades:{len(approved):>4d}  DD:{dd:>5.2f}%  '
                  f'Retrains:{len(model_trained_days)}', flush=True)

    n_a = len(approved)
    n_u = len(unfiltered)
    wins_a = sum(1 for t in approved if t['outcome'] == 1)
    wins_u = sum(1 for t in unfiltered if t['outcome'] == 1)
    wr_a = wins_a / max(n_a, 1) * 100
    wr_u = wins_u / max(n_u, 1) * 100

    peak_val = INITIAL_CAPITAL
    eq_run = INITIAL_CAPITAL
    max_dd = 0.0
    for t in approved:
        eq_run += t['pnl_value']
        peak_val = max(peak_val, eq_run)
        max_dd = min(max_dd, (eq_run - peak_val) / peak_val)

    total_ret = (equity - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    gross_w = sum(t['pnl_value'] for t in approved if t['outcome'] == 1) or 0
    gross_l = abs(sum(t['pnl_value'] for t in approved if t['outcome'] == 0)) or 1
    pf = gross_w / gross_l
    avg_pnl = sum(t['pnl_value'] for t in approved) / max(n_a, 1)
    avg_w = gross_w / max(wins_a, 1)
    avg_l = gross_l / max(n_a - wins_a, 1)
    months_active = max(sum(1 for v in monthly_pnl.values() if v != 0), 1)
    avg_mo_pct = sum(monthly_pnl.values()) / max(len(monthly_pnl), 1) / INITIAL_CAPITAL * 100

    print(f'''
  {"="*54}
  RESULTS
  {"="*54}

  {"Metric":<22} {"Unfiltered":>12} {"ML-Filtered":>12}
  {"-"*46}
  Trades            {n_u:>12d} {n_a:>12d}
  Win Rate          {wr_u:>11.1f}% {wr_a:>11.1f}%
  Wins              {wins_u:>12d} {wins_a:>12d}
  Losses            {n_u-wins_u:>12d} {n_a-wins_a:>12d}

  Total Return: {total_ret:+.2f}%
  Final Equity: {equity:,.0f}
  Max Drawdown: {max_dd*100:.2f}%
  Profit Factor: {pf:.2f}
  Avg Trade: {avg_pnl:+.2f}
  Avg Win: {avg_w:.2f}  |  Avg Loss: {avg_l:.2f}  |  W/L: {abs(avg_w)/max(abs(avg_l),1):.2f}
  Avg Monthly: {avg_mo_pct:+.2f}%
  Trades/Month: {n_a/months_active:.1f}
  Profitable Months: {sum(1 for v in monthly_pnl.values() if v > 0)}/{months_active}
''')
    for mo in sorted(monthly_pnl):
        pct = monthly_pnl[mo] / INITIAL_CAPITAL * 100
        print(f'  {mo}: {monthly_pnl[mo]:+,.0f} ({pct:+.2f}%)')


if __name__ == '__main__':
    run_backtest(symbol_subset=[
        'BTCUSDT_1h', 'ETHUSDT_1h', 'SOLUSDT_1h',
        'BNBUSDT_1h', 'XRPUSDT_1h',
    ])
