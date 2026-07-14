#!/usr/bin/env python3
"""
H1 PureML: сравнение результатов БЕЗ фильтра SL и С фильтром SL 5%.
Одинаковая модель, одинаковые данные — разница только в фильтре.
"""
import sys, warnings, time
from pathlib import Path
from datetime import date, datetime
from collections import defaultdict
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
from backend.app.ml.train_smc_poi import find_swing_levels

CRYPTO_SYMBOLS = [
    "ADAUSDT", "APTUSDT", "ARBUSDT", "ATOMUSDT", "AVAXUSDT",
    "BNBUSDT", "BTCUSDT", "DOGEUSDT", "DOTUSDT", "ETHUSDT",
    "FILUSDT", "ICPUSDT", "LINKUSDT", "LTCUSDT", "MATICUSDT",
    "OPUSDT", "SOLUSDT", "TRXUSDT", "UNIUSDT", "XRPUSDT",
]

TRAIN_START = date(2024, 1, 1)
TRAIN_END = date(2026, 6, 1)
TEST_START = date(2026, 6, 2)

COMMISSION = 0.0005
SLIPPAGE = 0.001
INITIAL = 20_000.0
POSITION_SIZE_PCT = 0.05
CONFIDENCE_THRESHOLD = 0.0
SIGNAL_INTERVAL_HOURS = 2
MIN_TRAIN_SAMPLES = 1000
SL_MULT = 4.0

FEATURES = ['stoch_k', 'stoch_d', 'rsi', 'ma_dist_20', 'ma_dist_50', 'atr_ratio', 'vol_ratio_5',
            'candle_body', 'candle_upper', 'candle_lower', 'price_position_20',
            'swing_high_dist', 'swing_low_dist', 'is_swing_high', 'is_swing_low',
            'hh_break', 'll_break', 'hour', 'ret_5', 'ret_10']
SK = 14; SD = 3; SS = 3; RS = 14; EM = 20; EM2 = 50; AP = 14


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


def download_binance_h1():
    import requests
    BINANCE_API = 'https://api.binance.com/api/v3/klines'
    start_ms = int(datetime(2024, 1, 1).timestamp() * 1000)
    end_ms = int(datetime.now().timestamp() * 1000)
    result = {}
    for sym in CRYPTO_SYMBOLS:
        all_rows = []
        cur = start_ms
        while cur < end_ms:
            try:
                resp = requests.get(BINANCE_API, params={
                    'symbol': sym, 'interval': '1h',
                    'startTime': cur, 'limit': 1000
                }, timeout=15)
                if resp.status_code != 200:
                    break
                data = resp.json()
                if not data:
                    break
                for k in data:
                    all_rows.append({
                        'time': datetime.fromtimestamp(k[0] / 1000),
                        'open': float(k[1]),
                        'high': float(k[2]),
                        'low': float(k[3]),
                        'close': float(k[4]),
                        'volume': float(k[5]),
                    })
                cur = data[-1][6] + 1
                if len(data) < 1000:
                    break
                time.sleep(0.05)
            except:
                break
        if all_rows:
            df = pd.DataFrame(all_rows).drop_duplicates(subset='time').sort_values('time').reset_index(drop=True)
            result[sym] = df
            print(f'  {sym}: {len(df)} bars')
    return result


def build_bars(symbol_data):
    all_bars = []
    for sym, df in symbol_data.items():
        c = df['close'].values.astype(float)
        h = df['high'].values.astype(float)
        l = df['low'].values.astype(float)
        times = df['time'].values
        feat_matrix = df[FEATURES].values.astype(float)
        atr_vals = df['atr'].values.astype(float) if 'atr' in df.columns else c * 0.02
        for i in range(80, len(df) - 1):
            ret_fwd = (c[i + 1] / c[i] - 1) * 100
            target = 1 if ret_fwd > 0 else 0
            all_bars.append({
                'dt': pd.Timestamp(times[i]).to_pydatetime(), 'feat': feat_matrix[i],
                'target': target,
                'sym': sym, 'close': float(c[i]),
                'high': float(h[i]), 'low': float(l[i]),
                'next_close': float(c[i + 1]),
                'next_high': float(h[i + 1]), 'next_low': float(l[i + 1]),
                'atr': float(atr_vals[i]),
            })
    return all_bars


def train_model(X, y):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.2, shuffle=False)
    import lightgbm as lgb
    m = lgb.LGBMClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0, class_weight='balanced',
        random_state=42, verbose=-1, n_jobs=-1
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
    val_acc = accuracy_score(yv, (p >= 0.5).astype(int))
    return m, best_th if best_n > 0 else 0.5, val_acc


def simulate(all_bars, by_hour, test_hours, sl_filter_pct, label, init_train_bars):
    model = None
    threshold = 0.5
    retrain_count = 0
    equity = INITIAL
    peak = INITIAL
    trades = []
    monthly_pnl = defaultdict(float)
    last_signal_hour = {}
    last_retrain_hour = None
    all_train_bars = list(init_train_bars)

    for hi, h in enumerate(test_hours):
        if last_retrain_hour is None or (h - last_retrain_hour).total_seconds() >= 86400:
            if len(all_train_bars) >= MIN_TRAIN_SAMPLES:
                X = np.array([x['feat'] for x in all_train_bars])
                y = np.array([x['target'] for x in all_train_bars])
                model, threshold, val_acc = train_model(X, y)
                retrain_count += 1
                last_retrain_hour = h

        today_bars = by_hour.get(h, [])
        for bar in today_bars:
            all_train_bars.append(bar)
            if model is None:
                continue
            last_sig = last_signal_hour.get(bar['sym'])
            if last_sig and (h - last_sig).total_seconds() < SIGNAL_INTERVAL_HOURS * 3600:
                continue

            p = model.predict_proba(bar['feat'].reshape(1, -1))[0, 1]

            if p >= threshold:
                direction = 1
                conf = min((p - 0.5) * 2, 1.0)
            elif p <= 1 - threshold:
                direction = -1
                conf = min((0.5 - p) * 2, 1.0)
            else:
                continue

            if conf < CONFIDENCE_THRESHOLD:
                continue

            atr_val = bar['atr'] if bar['atr'] > 0 else bar['close'] * 0.02
            sl_distance = SL_MULT * atr_val
            sl_distance_pct = sl_distance / bar['close']

            if sl_filter_pct and sl_distance_pct > sl_filter_pct:
                continue

            last_signal_hour[bar['sym']] = h

            entry_px = bar['close'] * (1 + SLIPPAGE)
            entry_sl = bar['close'] - SL_MULT * atr_val if direction == 1 else bar['close'] + SL_MULT * atr_val

            if direction == 1:
                if bar['next_low'] <= entry_sl:
                    exit_px = entry_sl * (1 - SLIPPAGE)
                    ret_net = (exit_px / entry_px - 1) - COMMISSION * 2
                else:
                    exit_px = bar['next_close'] * (1 - SLIPPAGE)
                    ret_net = (exit_px / entry_px - 1) - COMMISSION * 2
            else:
                if bar['next_high'] >= entry_sl:
                    exit_px = entry_sl * (1 + SLIPPAGE)
                    ret_net = (entry_px / exit_px - 1) - COMMISSION * 2
                else:
                    exit_px = bar['next_close'] * (1 + SLIPPAGE)
                    ret_net = (entry_px / exit_px - 1) - COMMISSION * 2

            pos_size = INITIAL * POSITION_SIZE_PCT
            pnl_value = pos_size * ret_net
            equity += pnl_value
            peak = max(peak, equity)

            outcome = 1 if pnl_value > 0 else 0
            sl_hit = (direction == 1 and bar['next_low'] <= entry_sl) or \
                     (direction == -1 and bar['next_high'] >= entry_sl)
            trades.append({
                'date': h, 'sym': bar['sym'], 'direction': 'LONG' if direction == 1 else 'SHORT',
                'proba': p, 'conf': conf, 'ret_net': ret_net * 100,
                'pnl': pnl_value, 'outcome': outcome, 'sl_hit': sl_hit,
                'sl_distance_pct': sl_distance_pct * 100,
            })
            monthly_pnl[f'{h.year}-{h.month:02d}'] += pnl_value

    n = len(trades)
    if n == 0:
        return {'label': label, 'trades': 0}

    wins = sum(1 for t in trades if t['outcome'] == 1)
    wr = wins / n * 100
    ret_pct = (equity - INITIAL) / INITIAL * 100

    pk2 = INITIAL
    eq2 = INITIAL
    mdd = 0.0
    for t in trades:
        eq2 += t['pnl']
        pk2 = max(pk2, eq2)
        mdd = min(mdd, (eq2 - pk2) / pk2)

    gw = sum(t['pnl'] for t in trades if t['outcome'] == 1) or 0
    gl = abs(sum(t['pnl'] for t in trades if t['outcome'] == 0)) or 1
    pf = gw / gl

    sl_hits = sum(1 for t in trades if t['sl_hit'])
    sl_hit_losses = sum(abs(t['pnl']) for t in trades if t['sl_hit'] and t['pnl'] < 0)
    avg_sl_dist = np.mean([t['sl_distance_pct'] for t in trades]) if trades else 0

    longs = sum(1 for t in trades if t['direction'] == 'LONG')
    shorts = n - longs

    test_days = max((test_hours[-1] - test_hours[0]).days, 1)

    return {
        'label': label,
        'trades': n,
        'trades_per_day': n / test_days,
        'longs': longs,
        'shorts': shorts,
        'wr': wr,
        'return_pct': ret_pct,
        'final_equity': equity,
        'max_dd': mdd * 100,
        'profit_factor': pf,
        'sl_hits': sl_hits,
        'sl_hit_losses': sl_hit_losses,
        'avg_sl_distance_pct': avg_sl_dist,
        'monthly_pnl': dict(monthly_pnl),
        'test_days': test_days,
        'retrain_count': retrain_count,
    }


def run():
    print('=' * 80)
    print('  СРАВНЕНИЕ: H1 PureML — БЕЗ фильтра SL vs С фильтром SL 5%')
    print('=' * 80)

    print('\n[1] Загрузка H1 данных с Binance...')
    t0 = time.time()
    symbol_data = download_binance_h1()
    print(f'  Готово за {time.time()-t0:.1f}s, {len(symbol_data)} символов')

    print('\n[2] Вычисление фичей...')
    for sym in list(symbol_data.keys()):
        symbol_data[sym] = compute(symbol_data[sym])
    print(f'  Фичи для {len(symbol_data)} символов')

    print('\n[3] Построение баров...')
    all_bars = build_bars(symbol_data)
    by_hour = defaultdict(list)
    for x in all_bars:
        by_hour[x['dt']].append(x)
    hours = sorted(by_hour)

    train_cutoff = datetime(2026, 6, 1, 23, 59, 59)
    test_start_dt = datetime(2026, 6, 2)
    test_hours = [h for h in hours if h >= test_start_dt]

    train_hours = [h for h in hours if h <= train_cutoff]
    all_train_bars = [x for h in train_hours for x in by_hour[h]]
    print(f'  Трен. баров: {len(all_train_bars)}, тест. часов: {len(test_hours)}')

    print('\n[4] Симуляция БЕЗ фильтра...')
    r1 = simulate(all_bars, by_hour, test_hours, sl_filter_pct=0, label='БЕЗ фильтра', init_train_bars=all_train_bars)

    print('\n[5] Симуляция С фильтром SL 5%...')
    r2 = simulate(all_bars, by_hour, test_hours, sl_filter_pct=0.05, label='С фильтром SL 5%', init_train_bars=all_train_bars)

    print('\n' + '=' * 80)
    print('  СРАВНИТЕЛЬНЫЙ ОТЧЁТ')
    print('=' * 80)

    metrics = [
        ('Сделки', 'trades', 'd'),
        ('Сделок/день', 'trades_per_day', '.1f'),
        ('Long / Short', None, None),
        ('Win Rate', 'wr', '.1f'),
        ('Доходность', 'return_pct', '+.2f'),
        ('Финальный капитал', 'final_equity', ',.0f'),
        ('Макс. просадка', 'max_dd', '.2f'),
        ('Profit Factor', 'profit_factor', '.2f'),
        ('SL сработал', 'sl_hits', 'd'),
        ('Убытки от SL', 'sl_hit_losses', ',.0f'),
        ('Ср. расстояние SL', 'avg_sl_distance_pct', '.1f'),
        ('Переобучений', 'retrain_count', 'd'),
    ]

    hdr = f'{"Метрика":<25s} {"Без фильтра":>15s} {"С фильтром 5%":>15s} {"Разница":>12s}'
    print(f'\n{hdr}')
    print('-' * len(hdr))

    for name, key, fmt in metrics:
        if key is None:
            v1 = f"{r1['longs']} / {r1['shorts']}"
            v2 = f"{r2['longs']} / {r2['shorts']}"
            diff = ''
        else:
            v1 = r1[key]
            v2 = r2[key]
            diff = v2 - v1
            v1 = format(v1, fmt)
            v2 = format(v2, fmt)
            if isinstance(diff, float):
                diff = f'{diff:+.2f}'
            else:
                diff = f'{diff:+d}'
        print(f'  {name:<23s} {v1:>15s} {v2:>15s} {diff:>12s}')

    print(f'\n  Период тестирования: {TEST_START} → {date.today()} ({r1["test_days"]} дней)')

    if r1['trades'] > 0 and r2['trades'] > 0:
        print(f'\n  Улучшение Win Rate: {r2["wr"] - r1["wr"]:+.1f}%')
        print(f'  Изменение доходности: {r2["return_pct"] - r1["return_pct"]:+.2f}%')
        print(f'  Уменьшение просадки: {r1["max_dd"] - r2["max_dd"]:+.2f}%')
        print(f'  Уменьшение убытков от SL: ${r1["sl_hit_losses"] - r2["sl_hit_losses"]:+,.0f}')
        print(f'  Отфильтровано сделок (SL > 5%): {r1["trades"] - r2["trades"]}')


if __name__ == '__main__':
    run()
