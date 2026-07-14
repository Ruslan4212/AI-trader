#!/usr/bin/env python3
"""
PureML H1 — Hourly LightGBM model on 20 crypto pairs.
Training: 2024-01-01 → 01.06.2026
Testing:  02.06.2026 → today
Signals every 2 hours, confidence filter ≥ 0.7
"""
import sys, warnings, time
from pathlib import Path
from datetime import date, datetime, timedelta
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
CONFIDENCE_THRESHOLD = 0.7
SIGNAL_INTERVAL_HOURS = 2
MIN_TRAIN_SAMPLES = 1000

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
                if resp.status_code == 451:
                    print(f'    {sym}: BANNED')
                    break
                if resp.status_code != 200:
                    print(f'    {sym}: HTTP {resp.status_code}')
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
            except Exception as e:
                print(f'    {sym}: ERROR {e}')
                break
        if all_rows:
            df = pd.DataFrame(all_rows).drop_duplicates(subset='time').sort_values('time').reset_index(drop=True)
            result[sym] = df
            print(f'    {sym}: {len(df)} bars ({df["time"].min()} → {df["time"].max()})')
        else:
            print(f'    {sym}: NO DATA')
    return result


def build_bars(symbol_data):
    all_bars = []
    for sym, df in symbol_data.items():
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
    return all_bars


def train_model(X, y):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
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

    val_acc = accuracy_score(yv, (p >= 0.5).astype(int))
    return m, best_th if best_n > 0 else 0.5, val_acc


def run():
    print('=' * 70)
    print('  PUREML H1 — HOURLY LightGBM — 20 CRYPTO PAIRS')
    print(f'  Train: {TRAIN_START} → {TRAIN_END}')
    print(f'  Test:  {TEST_START} → {date.today()}')
    print(f'  Signal every: {SIGNAL_INTERVAL_HOURS}h | Confidence ≥ {CONFIDENCE_THRESHOLD}')
    print('=' * 70)

    print('\n[1] Downloading H1 data from Binance...')
    t0 = time.time()
    symbol_data = download_binance_h1()
    print(f'  Done in {time.time()-t0:.1f}s, {len(symbol_data)} symbols loaded')

    print('\n[2] Computing features...')
    for sym in list(symbol_data.keys()):
        symbol_data[sym] = compute(symbol_data[sym])
    print(f'  Features computed for {len(symbol_data)} symbols')

    print('\n[3] Building bar dataset...')
    all_bars = build_bars(symbol_data)
    print(f'  Total bars: {len(all_bars)}')

    by_hour = defaultdict(list)
    for x in all_bars:
        by_hour[x['dt']].append(x)
    hours = sorted(by_hour)
    print(f'  Total hours: {len(hours)}')

    train_cutoff = datetime(2026, 6, 1, 23, 59, 59)
    test_start_dt = datetime(2026, 6, 2)
    train_hours = [h for h in hours if h <= train_cutoff]
    test_hours = [h for h in hours if h >= test_start_dt]
    print(f'  Train hours: {len(train_hours)} ({train_hours[0]} → {train_hours[-1]})')
    print(f'  Test hours:  {len(test_hours)} ({test_hours[0] if test_hours else "N/A"} → {test_hours[-1] if test_hours else "N/A"})')

    print('\n[4] Walk-forward with retraining every 24h...')
    model = None
    threshold = 0.5
    retrain_count = 0
    equity = INITIAL
    peak = INITIAL
    trades = []
    monthly_pnl = defaultdict(float)
    train_stats_log = []
    last_signal_hour = {}

    all_train_bars = [x for h in train_hours for x in by_hour[h]]
    print(f'  Initial train set: {len(all_train_bars)} bars')

    last_retrain_hour = train_hours[0] if train_hours else None

    for hi, h in enumerate(test_hours):
        if last_retrain_hour is None or (h - last_retrain_hour).total_seconds() >= 86400:
            if len(all_train_bars) >= MIN_TRAIN_SAMPLES:
                X = np.array([x['feat'] for x in all_train_bars])
                y = np.array([x['target'] for x in all_train_bars])
                model, threshold, val_acc = train_model(X, y)
                retrain_count += 1
                last_retrain_hour = h
                train_stats_log.append({
                    'date': h, 'samples': len(X), 'threshold': threshold,
                    'val_acc': val_acc, 'up_pct': y.mean() * 100,
                })
                if retrain_count % 5 == 0:
                    print(f'  [train] {h}: samples={len(X)}, th={threshold:.3f}, acc={val_acc*100:.1f}%', flush=True)

        today_bars = by_hour[h]
        for bar in today_bars:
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

            last_signal_hour[bar['sym']] = h

            entry_px = bar['close'] * (1 + SLIPPAGE)
            exit_px = bar['next_close'] * (1 - SLIPPAGE)
            if direction == 1:
                ret_net = (exit_px / entry_px - 1) - COMMISSION * 2
            else:
                ret_net = (entry_px / bar['next_close'] - 1) - COMMISSION * 2

            pos_size = INITIAL * POSITION_SIZE_PCT
            pnl_value = pos_size * ret_net
            equity += pnl_value
            peak = max(peak, equity)

            outcome = 1 if pnl_value > 0 else 0
            trades.append({
                'date': h, 'sym': bar['sym'], 'direction': 'LONG' if direction == 1 else 'SHORT',
                'proba': p, 'conf': conf, 'ret_net': ret_net * 100,
                'pnl': pnl_value, 'outcome': outcome,
            })
            monthly_pnl[f'{h.year}-{h.month:02d}'] += pnl_value

        if (hi + 1) % 100 == 0 or hi == 0 or hi == len(test_hours) - 1:
            n_trades = len(trades)
            wins = sum(1 for t in trades if t['outcome'] == 1)
            wr = wins / n_trades * 100 if n_trades > 0 else 0
            ret_pct = (equity - INITIAL) / INITIAL * 100
            dd = (equity - peak) / peak * 100
            print(f'  {h}  Trades:{n_trades:>4d}  WR:{wr:>5.1f}%  '
                  f'Ret:{ret_pct:>+7.2f}%  DD:{dd:>6.2f}%  Th:{threshold:.3f}', flush=True)

    n = len(trades)
    print(f'\n{"=" * 70}')
    print(f'  RESULTS — PUREML H1 (HOURLY) ON 20 CRYPTO PAIRS')
    print(f'{"=" * 70}')

    if n == 0:
        print('  No trades executed!')
        return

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

    longs = sum(1 for t in trades if t['direction'] == 'LONG')
    shorts = n - longs
    long_wr = sum(1 for t in trades if t['direction'] == 'LONG' and t['outcome'] == 1)
    short_wr = sum(1 for t in trades if t['direction'] == 'SHORT' and t['outcome'] == 1)

    avg_ret = sum(t['ret_net'] for t in trades) / n
    test_days = max((test_hours[-1] - test_hours[0]).days, 1)
    trades_per_day = n / test_days

    print(f'')
    print(f'  Period:         {TEST_START} → {date.today()} ({test_days} days)')
    print(f'  Retrains:       {retrain_count} (every 24h)')
    print(f'  Signal every:   {SIGNAL_INTERVAL_HOURS}h')
    print(f'  Confidence ≥:   {CONFIDENCE_THRESHOLD}')
    print(f'  ')
    print(f'  Trades:         {n}')
    print(f'  Trades/Day:     {trades_per_day:.1f}')
    print(f'  Long/Short:     {longs} / {shorts}')
    print(f'  Win Rate:       {wr:.1f}%')
    print(f'  Long WR:        {long_wr/max(longs,1)*100:.1f}%  |  Short WR: {short_wr/max(shorts,1)*100:.1f}%')
    print(f'  ')
    print(f'  Return:         {ret_pct:+.2f}%')
    print(f'  Final:          ${equity:,.0f} (start ${INITIAL:,.0f})')
    print(f'  Max DD:         {mdd*100:.2f}%')
    print(f'  Profit F:       {pf:.2f}')
    print(f'  Avg Trade:      {avg_ret:.2f}%')
    print(f'  Avg Monthly:    {sum(monthly_pnl.values())/max(len(monthly_pnl),1)/INITIAL*100:.2f}%')
    print(f'  ')
    print(f'  Profitable Months: {sum(1 for v in monthly_pnl.values() if v > 0)}/{len(monthly_pnl)}')
    print(f'')
    for mo in sorted(monthly_pnl):
        flag = '+' if monthly_pnl[mo] > 0 else ''
        print(f'    {mo}: {flag}{monthly_pnl[mo]:,.0f} ({monthly_pnl[mo]/INITIAL*100:+.2f}%)')

    print(f'\n  Top symbols by trades:')
    sym_stats = defaultdict(lambda: {'n': 0, 'w': 0, 'pnl': 0})
    for t in trades:
        sym_stats[t['sym']]['n'] += 1
        sym_stats[t['sym']]['w'] += t['outcome']
        sym_stats[t['sym']]['pnl'] += t['pnl']
    for sym in sorted(sym_stats, key=lambda s: -sym_stats[s]['pnl'])[:10]:
        s = sym_stats[sym]
        print(f'    {sym:>10s}: {s["n"]:>3d} trades, WR={s["w"]/s["n"]*100:>5.1f}%, PnL={s["pnl"]:>+8.0f}')

    print(f'\n  Confidence distribution:')
    for q in [0.5, 0.6, 0.7, 0.8, 0.9]:
        subset = [t for t in trades if t['conf'] >= (q - 0.5) * 2]
        if subset:
            sw = sum(1 for t in subset if t['outcome'] == 1)
            print(f'    conf >= {q:.1f}: {len(subset):>4d} trades, WR={sw/len(subset)*100:.1f}%')

    print(f'\n  Training stats (first/last 3 retrains):')
    for s in train_stats_log[:3]:
        print(f'    {s["date"]}: samples={s["samples"]}, th={s["threshold"]:.3f}, acc={s["val_acc"]*100:.1f}%')
    print(f'    ...')
    for s in train_stats_log[-3:]:
        print(f'    {s["date"]}: samples={s["samples"]}, th={s["threshold"]:.3f}, acc={s["val_acc"]*100:.1f}%')


if __name__ == '__main__':
    run()
