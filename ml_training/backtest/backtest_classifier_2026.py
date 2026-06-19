#!/usr/bin/env python3
"""Full backtest on 2026 data using LGBMClassifier (52.2% dir accuracy) instead of regression."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from lightgbm import LGBMClassifier
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
HORIZON = 12; TOP_K = 3; SIGNAL_FREQ_HOURS = 2
TRAIN_WINDOW_DAYS = 90; RETRAIN_FREQ_DAYS = 7; MIN_TRAIN_ROWS = 5000
COMMISSION = 0.0004; SLIPPAGE = 0.0004; MAX_DD_LIMIT = 0.20
CONF_PERCENTILE = 75; ADX_THRESHOLD = 20; ADX_PERIOD = 14
TP = 0.020; SL = 0.012; TRAIL = 0.012

pairs = [f.stem.replace('_5m', '') for f in sorted(DATA_DIR.glob('*_5m.csv')) if f.stem.replace('_5m', '') != 'maticusdt']

def load_pair(pair, s, e):
    df = pd.read_csv(DATA_DIR / f'{pair.lower()}_5m.csv', parse_dates=['time'])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values('time').reset_index(drop=True)
    df = df[(df['time'] >= s) & (df['time'] <= e)].copy()
    return df if len(df) >= 1000 else None

def rsi(p, w=14):
    d = p.diff()
    g = d.where(d > 0, 0).ewm(alpha=1/w, min_periods=w, adjust=False).mean()
    l_ = (-d.where(d < 0, 0)).ewm(alpha=1/w, min_periods=w, adjust=False).mean()
    return 100 - 100 / (1 + g / l_.replace(0, np.nan))

def atr(df, p=14):
    h, l, c = df['high'], df['low'], df['close']
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/p, min_periods=p, adjust=False).mean()

def adx_(df, p=14):
    h, l, c = df['high'], df['low'], df['close']
    pdm = h.diff().where((h.diff() > l.diff()) & (h.diff() > 0), 0)
    ndm = l.diff().abs().where((l.diff() > h.diff()) & (l.diff() < 0), 0)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr_v = tr.ewm(alpha=1/p, min_periods=p, adjust=False).mean()
    pdi = 100 * pdm.ewm(alpha=1/p, min_periods=p, adjust=False).mean() / atr_v.replace(0, np.nan)
    ndi = 100 * ndm.ewm(alpha=1/p, min_periods=p, adjust=False).mean() / atr_v.replace(0, np.nan)
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1/p, min_periods=p, adjust=False).mean()

def features(df):
    df = df.copy().set_index('time').sort_index()
    c, h, l, v = df['close'], df['high'], df['low'], df['volume']
    for w in [1, 3, 6, 12, 24, 48, 96]:
        df[f'ret_{w}'] = c / c.shift(w) - 1
    df['rsi_14'] = rsi(c, 14); df['rsi_28'] = rsi(c, 28)
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    e48 = c.ewm(span=48, adjust=False).mean()
    df['macd'] = e12 - e26; df['macd_sig'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['close_ema12'] = c / e12.replace(0, np.nan); df['close_ema48'] = c / e48.replace(0, np.nan)
    df['ema_12_48'] = e12 / e48.replace(0, np.nan)
    s20 = c.rolling(20).mean(); sd20 = c.rolling(20).std()
    df['bb_width'] = (4 * sd20) / s20.replace(0, np.nan); df['bb_pctb'] = (c - s20 + 2 * sd20) / (4 * sd20).replace(0, np.nan)
    df['atr_14'] = atr(df, 14); df['atr_pct'] = df['atr_14'] / c.replace(0, np.nan)
    df['adx'] = adx_(df, ADX_PERIOD)
    lr = np.log(c / c.shift(1))
    df['vol_12'] = lr.rolling(12).std(); df['vol_48'] = lr.rolling(48).std()
    vs = v.rolling(24).mean(); df['vol_ratio'] = v / vs.replace(0, np.nan)
    df['range_24'] = (h.rolling(24).max() - l.rolling(24).min()) / c.replace(0, np.nan)
    # Extra features
    for w in [12, 24, 48]:
        ret_mean = df[f'ret_{w}'].rolling(96).mean()
        ret_std = df[f'ret_{w}'].rolling(96).std()
        df[f'zret_{w}'] = (df[f'ret_{w}'] - ret_mean) / ret_std.replace(0, np.nan)
    df['price_pos'] = (c - l.rolling(48).min()) / (h.rolling(48).max() - l.rolling(48).min()).replace(0, np.nan)
    v_mean = v.rolling(48).mean(); v_std = v.rolling(48).std()
    df['vol_z'] = (v - v_mean) / v_std.replace(0, np.nan)
    # Target: direction only
    future_ret = c.shift(-HORIZON) / c - 1
    df['target'] = np.where(future_ret > 0, 1, -1).astype(int)
    return df

def sim(entry, dir_, future):
    ent = entry * (1 + dir_ * SLIPPAGE)
    locked = False; peak = 0.0; exit_pnl = 0.0
    for p in future:
        pnl = (p / ent - 1) if dir_ == 1 else (ent / p - 1)
        peak = max(peak, pnl)
        if not locked and peak >= TRAIL: locked = True
        if locked and pnl < TRAIL: return TRAIL - 2 * COMMISSION - 2 * SLIPPAGE, 'trailing'
        if pnl >= TP: return TP - 2 * COMMISSION - 2 * SLIPPAGE, 'tp'
        if not locked and pnl <= -SL: return -SL - 2 * COMMISSION - 2 * SLIPPAGE, 'sl'
        exit_pnl = pnl
    return exit_pnl - 2 * COMMISSION - 2 * SLIPPAGE, 'timeout'

def get_ps(dd):
    if dd < 0.10: return 1.0 / TOP_K
    if dd < 0.15: return 0.2
    if dd < MAX_DD_LIMIT: return 0.1
    return 0.0

def get_lev(conf, wr, dd):
    l_ = 2.0 if conf >= 0.008 else (1.5 if conf >= 0.003 else 1.2)
    if wr > 0.55: l_ *= 1.1
    elif wr < 0.45: l_ *= 0.8
    if dd > 0.10: l_ *= 0.6
    return min(max(l_, 1.0), 2.0)

# Build dataset
gs = pd.Timestamp('2025-10-01'); ge = pd.Timestamp('2026-06-16 23:55')
all_data = {}
for p in pairs:
    df = load_pair(p, gs, ge)
    if df is not None: all_data[p] = features(df)

ct = all_data[pairs[0]].index
for df in all_data.values(): ct = ct.intersection(df.index)
ct = pd.DatetimeIndex(sorted(ct))

rows = []
for p, df in all_data.items():
    df = df.reindex(ct)
    df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
    df = df.dropna(subset=PRICE_COLS); df['pair'] = p; rows.append(df)

stacked = pd.concat(rows, ignore_index=False).reset_index().rename(columns={'index': 'time'})
excl = set(PRICE_COLS + ['time', 'pair', 'target'])
fcols = [c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]
print(f'Data: {len(stacked)} rows, {len(fcols)} features')

# Full rolling backtest
ts = pd.Timestamp('2026-01-01'); te = pd.Timestamp('2026-06-16 23:55')
days = pd.date_range(ts, te, freq='D')

trades = []; equity = 1.0; peak = 1.0; max_dd = 0.0; halted = False; model = None
last_train = -RETRAIN_FREQ_DAYS; recent_conf = []

pair_dfs = {p: stacked[stacked['pair'] == p].sort_values('time').reset_index(drop=True) for p in pairs}
pair_times = {p: pair_dfs[p]['time'].values for p in pairs}
pair_closes = {p: pair_dfs[p]['close'].values for p in pairs}

print(f'Backtest: {ts.date()} -> {te.date()} ({len(days)} days)')

for i, day in enumerate(days):
    if i % 30 == 0:
        dd_pct = (peak - equity) / peak * 100
        print(f'  Day {i+1}/{len(days)} | EQ: ${equity:.4f} | DD: {dd_pct:.1f}% | Trades: {len(trades)}')
    if halted: continue
    dd = (peak - equity) / peak
    if dd >= MAX_DD_LIMIT: halted = True; print(f'  HALTED at {dd*100:.1f}% DD'); continue

    if model is None or (i - last_train) >= RETRAIN_FREQ_DAYS:
        tr_end = day - pd.Timedelta(days=1)
        tr_start = tr_end - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
        mask = (stacked['time'] >= tr_start) & (stacked['time'] <= tr_end)
        tdf = stacked.loc[mask].dropna(subset=fcols + ['target'])
        if len(tdf) >= MIN_TRAIN_ROWS:
            model = LGBMClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=4,
                num_leaves=16, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=0.1,
                class_weight='balanced',
                random_state=42, n_jobs=4, verbose=-1,
            )
            model.fit(tdf[fcols].fillna(0).values, tdf['target'].astype(int).values)
            last_train = i
    if model is None: continue

    for hour in range(0, 24, SIGNAL_FREQ_HOURS):
        if halted: break
        st = day + pd.Timedelta(hours=hour); se = st + pd.Timedelta(hours=SIGNAL_FREQ_HOURS)
        mask = (stacked['time'] >= st) & (stacked['time'] < se)
        window = stacked.loc[mask]
        if len(window) < len(pairs): continue

        X = window[fcols].fillna(0).values
        preds = model.predict(X)
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)
            if len(model.classes_) == 2:
                # confidence = distance from 50%
                long_proba = proba[:, list(model.classes_).index(1)] if 1 in model.classes_ else proba[:, 1]
                conf = np.abs(long_proba - 0.5) * 2  # scale to 0-1
                long_preds = long_proba
            else:
                conf = np.max(proba, axis=1)
                long_preds = proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]
        else:
            conf = np.abs(preds.astype(float))

        window = window.copy()
        window['prediction'] = preds
        window['confidence'] = conf

        if 'adx' in window.columns:
            window = window[window['adx'] > ADX_THRESHOLD]
        if len(window) < TOP_K: continue

        # Use confidence as the selection criterion
        recent_conf.extend(conf.tolist())
        if len(recent_conf) > 1000: recent_conf = recent_conf[-1000:]
        conf_th = np.percentile(recent_conf, CONF_PERCENTILE) if len(recent_conf) >= 100 else 0.0
        cand = window[window['confidence'] > conf_th]
        if len(cand) < TOP_K: cand = window

        sel = cand.sort_values('confidence', ascending=False).head(TOP_K)
        sig_eq = equity; batch = 0.0
        ps = get_ps(dd)
        if ps == 0.0: continue
        wr = sum(1 for t in trades[-100:] if t['final_pnl'] > 0) / max(len(trades[-100:]), 1)

        for _, row in sel.iterrows():
            d = 1 if row['prediction'] > 0 else -1
            ep = row['close']; et = pd.Timestamp(row['time']); conf_v = float(row['confidence']); p = row['pair']
            pt = pair_times[p]; pc = pair_closes[p]
            pos = np.searchsorted(pt, np.datetime64(et))
            fp = pc[pos + 1: pos + 1 + HORIZON * 2]
            if len(fp) == 0: continue
            lev = get_lev(conf_v, wr, dd)
            raw, reason = sim(ep, d, fp)
            fpnl = raw * lev * ps
            batch += fpnl
            trades.append({
                'date': day, 'time': et, 'pair': p, 'direction': d,
                'confidence': conf_v, 'leverage': lev, 'raw_pnl': raw,
                'ps': ps, 'final_pnl': fpnl, 'exit_reason': reason
            })
        if batch != 0.0:
            equity = sig_eq * (1 + batch)
            peak = max(peak, equity)
            max_dd = max(max_dd, (peak - equity) / peak)
            if (peak - equity) / peak >= MAX_DD_LIMIT:
                halted = True; break

tdf = pd.DataFrame(trades)
print(f'\nTotal trades: {len(tdf)}')
if len(tdf) == 0:
    print('  No trades!')
else:
    tdf['month'] = tdf['date'].dt.to_period('M')
    HDR = f"{'='*110}"
    print(f"\n{HDR}")
    print(f"  MONTHLY REPORT - LGBMClassifier 2026")
    print(HDR)
    print(f"{'Month':<10} {'Return%':>8} {'Trades':>7} {'Win':>5} {'Loss':>5} {'Win%':>7} {'T/d':>7} {'AvgPnL':>9} {'AvgLev':>8} {'TP%':>5} {'SL%':>5} {'Tr%':>5} {'Equity':>10}")
    print(f"{'-'*110}")
    eq = 1.0; pk = 1.0; stats = []
    for mo, grp in tdf.groupby('month'):
        ms = eq; win = grp[grp['final_pnl'] > 0]; lose = grp[grp['final_pnl'] <= 0]; nd = grp['date'].nunique()
        for _, t in grp.iterrows(): eq *= (1 + t['final_pnl']); pk = max(pk, eq)
        ret = (eq / ms - 1) * 100; wr = len(win) / len(grp) * 100; apnl = grp['final_pnl'].mean() * 100
        alev = grp['leverage'].mean(); tpd = len(grp) / max(nd, 1)
        tp_ = len(grp[grp['exit_reason'] == 'tp']) / len(grp) * 100
        sl_ = len(grp[grp['exit_reason'] == 'sl']) / len(grp) * 100
        tr_ = len(grp[grp['exit_reason'] == 'trailing']) / len(grp) * 100
        stats.append({'month': str(mo), 'return': ret, 'trades': len(grp), 'wins': len(win), 'losses': len(lose), 'win_rate': wr, 'avg_pnl': apnl, 'avg_lev': alev, 'tpd': tpd, 'eq': eq})
        s = '+' if ret >= 0 else ''
        print(f"{str(mo):<10} {s}{ret:>7.2f}% {len(grp):>7} {len(win):>5} {len(lose):>5} {wr:>6.1f}% {tpd:>6.1f} {apnl:>+8.4f}% {alev:>7.2f}x {tp_:>4.0f}% {sl_:>4.0f}% {tr_:>4.0f}% ${eq:>9.4f}")
    tr = (eq - 1) * 100; tt = len(tdf); tw = len(tdf[tdf['final_pnl'] > 0]); twr = tw / tt * 100
    nm = len(stats); am = tr / max(nm, 1); nd_total = (te - ts).days; atpd = tt / max(nd_total, 1)
    pm = sum(1 for r in stats if r['return'] > 0); nm_neg = sum(1 for r in stats if r['return'] <= 0)
    print('-' * 110)
    print(f"{'TOTAL':<10} {tr:>+7.2f}% {tt:>7} {tw:>5} {tt-tw:>5} {twr:>6.1f}% {atpd:>6.1f}")
    print(f"\n{'='*100}")
    print(f"  SUMMARY - LGBMClassifier 2026")
    print(f"{'='*100}")
    print(f"  Period: {stats[0]['month']} -> {stats[-1]['month']} ({nm} months)")
    print(f"  Total return: {tr:+.2f}%")
    print(f"  Avg monthly: {am:+.2f}%")
    print(f"  Max DD: {max_dd*100:.2f}%")
    print(f"  Total trades: {tt}")
    print(f"  Trades/day: {atpd:.2f}")
    print(f"  Win Rate: {twr:.1f}%")
    print(f"  Profitable months: {pm}/{nm} ({pm/nm*100:.0f}%)")
    print(f"  Loss months: {nm_neg}")
    print(f"  Final equity: ${eq:.4f}")
