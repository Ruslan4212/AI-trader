#!/usr/bin/env python3
"""15-min candles, LogisticRegression, TP=5%/trail=2.5%/SL=1.5%, fixed 2x leverage."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
TOP_K = 3; SIGNAL_FREQ_HOURS = 2
TRAIN_DAYS = 365; RETRAIN_FREQ_DAYS = 30; MIN_TRAIN_ROWS = 10000
COMMISSION = 0.0004; SLIPPAGE = 0.0004; MAX_DD_LIMIT = 0.20; LEVERAGE = 2.0
ADX_PERIOD = 14  # kept in candles, will be ~3.5h on 15min

pairs = [f.stem.replace('_5m', '') for f in sorted(DATA_DIR.glob('*_5m.csv')) if f.stem.replace('_5m', '') != 'maticusdt']

def load_pair(pair, s, e):
    df = pd.read_csv(DATA_DIR / f'{pair.lower()}_5m.csv', parse_dates=['time'])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values('time').reset_index(drop=True)
    df = df[(df['time'] >= s) & (df['time'] <= e)].copy()
    return df

def resample_15min(df):
    """Resample 5-min data to 15-min."""
    df = df.set_index('time').sort_index()
    resampled = df.resample('15min').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna()
    return resampled.reset_index()

def rsi(p, w=14):
    d = p.diff()
    g = d.where(d > 0, 0).ewm(alpha=1/w, adjust=False).mean()
    l_ = (-d.where(d < 0, 0)).ewm(alpha=1/w, adjust=False).mean()
    return 100 - 100 / (1 + g / l_.replace(0, np.nan))

def atr(df, p=14):
    h, l, c = df['high'], df['low'], df['close']
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/p, adjust=False).mean()

def adx_(df, p=14):
    h, l, c = df['high'], df['low'], df['close']
    pdm = h.diff().where((h.diff() > l.diff()) & (h.diff() > 0), 0)
    ndm = l.diff().abs().where((l.diff() > h.diff()) & (l.diff() < 0), 0)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr_v = tr.ewm(alpha=1/p, adjust=False).mean()
    pdi = 100 * pdm.ewm(alpha=1/p, adjust=False).mean() / atr_v.replace(0, np.nan)
    ndi = 100 * ndm.ewm(alpha=1/p, adjust=False).mean() / atr_v.replace(0, np.nan)
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1/p, adjust=False).mean()

def features(df):
    df = df.copy().set_index('time').sort_index()
    c, h, l, v = df['close'], df['high'], df['low'], df['volume']
    # Lookbacks for 15-min data (corresponding to ~15min, 30min, 1h, 2h, 4h, 8h, 16h)
    for w in [1, 2, 4, 8, 16, 32, 64]:
        df[f'ret_{w}'] = c / c.shift(w) - 1
    df['rsi_14'] = rsi(c, 14)
    df['rsi_28'] = rsi(c, 28)
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    e48 = c.ewm(span=48, adjust=False).mean()
    df['macd'] = e12 - e26
    df['macd_sig'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['close_ema12'] = c / e12.replace(0, np.nan)
    df['close_ema48'] = c / e48.replace(0, np.nan)
    df['ema_12_48'] = e12 / e48.replace(0, np.nan)
    s20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std()
    df['bb_width'] = (4 * sd20) / s20.replace(0, np.nan)
    df['bb_pctb'] = (c - s20 + 2 * sd20) / (4 * sd20).replace(0, np.nan)
    df['atr_14'] = atr(df, 14)
    df['atr_pct'] = df['atr_14'] / c.replace(0, np.nan)
    df['adx'] = adx_(df, ADX_PERIOD)
    lr = np.log(c / c.shift(1))
    df['vol_12'] = lr.rolling(12).std()
    df['vol_48'] = lr.rolling(48).std()
    vs = v.rolling(24).mean()
    df['vol_ratio'] = v / vs.replace(0, np.nan)
    df['range_24'] = (h.rolling(24).max() - l.rolling(24).min()) / c.replace(0, np.nan)
    # Stationary features
    for w in [12, 24, 48]:
        rm = df[f'ret_{w}'].rolling(96).mean() if f'ret_{w}' in df else None
        if rm is not None:
            rs = df[f'ret_{w}'].rolling(96).std()
            df[f'zret_{w}'] = (df[f'ret_{w}'] - rm) / rs.replace(0, np.nan)
    # Fixed: use ret_16 and ret_32 for z-score
    for w in [16, 32]:
        rm = df[f'ret_{w}'].rolling(96).mean()
        rs = df[f'ret_{w}'].rolling(96).std()
        df[f'zret_{w}'] = (df[f'ret_{w}'] - rm) / rs.replace(0, np.nan)

    df['price_pos'] = (c - l.rolling(48).min()) / (h.rolling(48).max() - l.rolling(48).min()).replace(0, np.nan)
    vm = v.rolling(48).mean()
    vs2 = v.rolling(48).std()
    df['vol_z'] = (v - vm) / vs2.replace(0, np.nan)
    # Target: direction over HORIZON candles
    HORIZON = 24  # 24 * 15min = 6 hours
    df['target'] = np.where(c.shift(-HORIZON) / c - 1 > 0, 1, -1).astype(int)
    return df, HORIZON

def sim_trade(entry, direction, future, spec=None):
    """
    Exit rules:
    - SL = 1.5% (hard stop)
    - Trail = 2.5%: once price reaches >=2.5%, if it drops below, exit at 2.5%
    - TP = 5%
    """
    TP = 0.05; SL = 0.015; TRAIL_ACTIVATE = 0.025
    ent = entry * (1 + direction * SLIPPAGE)
    trail_activated = False
    peak_pnl = 0.0

    for p in future:
        pnl = (p / ent - 1) if direction == 1 else (ent / p - 1)
        peak_pnl = max(peak_pnl, pnl)

        # Check TP first
        if pnl >= TP:
            return TP - 2 * COMMISSION - 2 * SLIPPAGE, 'tp'

        # Activate trailing
        if not trail_activated and pnl >= TRAIL_ACTIVATE:
            trail_activated = True

        # If trailing, exit when drops below TRAIL_ACTIVATE
        if trail_activated and pnl < TRAIL_ACTIVATE:
            return TRAIL_ACTIVATE - 2 * COMMISSION - 2 * SLIPPAGE, 'trailing'

        # Hard SL (only if trailing not activated)
        if not trail_activated and pnl <= -SL:
            return -SL - 2 * COMMISSION - 2 * SLIPPAGE, 'sl'

    return 0.0 - 2 * COMMISSION - 2 * SLIPPAGE, 'timeout'

def get_ps(dd):
    if dd < 0.10: return 1.0 / TOP_K
    if dd < 0.15: return 0.2
    if dd < MAX_DD_LIMIT: return 0.1
    return 0.0

# Load and resample data
gs = pd.Timestamp('2024-10-01'); ge = pd.Timestamp('2026-06-16 23:55')
all_data = {}
print('Loading and resampling data to 15-min...', flush=True)
HORIZON = None
for p in pairs:
    df = load_pair(p, gs, ge)
    if df is not None and len(df) >= 10000:
        df15 = resample_15min(df)
        fdf, hz = features(df15)
        if HORIZON is None: HORIZON = hz
        all_data[p] = fdf

print(f'HORIZON = {HORIZON} candles ({HORIZON*15} min)', flush=True)

ct = all_data[pairs[0]].index
for df in all_data.values(): ct = ct.intersection(df.index)

rows = []
for p, df in all_data.items():
    df = df.reindex(ct)
    df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
    df = df.dropna(subset=PRICE_COLS)
    df['pair'] = p
    rows.append(df)

stacked = pd.concat(rows, ignore_index=False).reset_index().rename(columns={'index': 'time'})
excl = set(PRICE_COLS + ['time', 'pair', 'target'])
fcols = [c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]
print(f'Data: {len(stacked):,} rows, {len(fcols)} features, {stacked["pair"].nunique()} pairs', flush=True)

# Backtest
ts = pd.Timestamp('2026-01-01'); te = pd.Timestamp('2026-06-16 23:55')
days = pd.date_range(ts, te, freq='D')

pair_dfs = {p: stacked[stacked['pair'] == p].sort_values('time').reset_index(drop=True) for p in pairs}
pair_times = {p: pair_dfs[p]['time'].values for p in pairs}
pair_closes = {p: pair_dfs[p]['close'].values for p in pairs}

model = None; last_tr = -999; trades = []; eq = 1.0; peak = 1.0; mdd = 0.0; halted = False

print(f'Backtest: {ts.date()} -> {te.date()} ({len(days)} days)', flush=True)
print(f'Config: TP=5% Trail=2.5% SL=1.5% Leverage={LEVERAGE}x 15-min candles', flush=True)

for i, day in enumerate(days):
    if i % 30 == 0:
        dd_pct = (peak - eq) / peak * 100
        print(f'  Day {i+1}/{len(days)} | EQ: ${eq:.4f} | DD: {dd_pct:.1f}% | Trades: {len(trades)}', flush=True)
    if halted: continue
    dd = (peak - eq) / peak
    if dd >= MAX_DD_LIMIT: halted = True; print(f'  HALTED at {dd*100:.1f}% DD', flush=True); continue

    if model is None or (i - last_tr) >= RETRAIN_FREQ_DAYS:
        tr_end = day - pd.Timedelta(days=1)
        tr_start = pd.Timestamp('2024-10-01')
        mask = (stacked['time'] >= tr_start) & (stacked['time'] <= tr_end)
        tdf = stacked.loc[mask].dropna(subset=fcols + ['target'])
        if len(tdf) >= MIN_TRAIN_ROWS:
            if len(tdf) > 100000: tdf = tdf.sample(100000, random_state=i)
            model = LogisticRegression(max_iter=1000, C=0.5, class_weight='balanced', random_state=42, n_jobs=4)
            model.fit(tdf[fcols].fillna(0).values, tdf['target'].astype(int).values)
            last_tr = i
    if model is None: continue

    for hour in range(0, 24, SIGNAL_FREQ_HOURS):
        if halted: break
        st = day + pd.Timedelta(hours=hour)
        se = st + pd.Timedelta(hours=SIGNAL_FREQ_HOURS)
        mask = (stacked['time'] >= st) & (stacked['time'] < se)
        window = stacked.loc[mask]
        if len(window) < len(pairs): continue

        X = window[fcols].fillna(0).values
        proba = model.predict_proba(X)
        idx_1 = list(model.classes_).index(1) if 1 in model.classes_ else 1
        preds = model.classes_[np.argmax(proba, axis=1)]
        conf = np.abs(proba[:, idx_1] - 0.5) * 2

        window = window.copy()
        window['prediction'] = preds
        window['confidence'] = conf

        # ADX > 20 filter (on 15-min, ADX period 14 = ~3.5h, same concept)
        if 'adx' in window.columns:
            window = window[window['adx'] > 20]
        if len(window) < TOP_K: continue

        sel = window.sort_values('confidence', ascending=False).head(TOP_K)
        sig_eq = eq; batch = 0.0; ps = get_ps(dd)
        if ps == 0.0: continue
        wr_ = sum(1 for t in trades[-100:] if t['final_pnl'] > 0) / max(len(trades[-100:]), 1)

        for _, row in sel.iterrows():
            d_ = 1 if row['prediction'] > 0 else -1
            ep = row['close']; et = pd.Timestamp(row['time'])
            p = row['pair']
            pos = np.searchsorted(pair_times[p], np.datetime64(et))
            fp = pair_closes[p][pos + 1: pos + 1 + HORIZON * 2]
            if len(fp) < 5: continue

            raw, reason = sim_trade(ep, d_, fp)
            fpnl = raw * LEVERAGE * ps
            batch += fpnl
            trades.append({
                'date': day, 'time': et, 'pair': p, 'direction': d_,
                'confidence': float(row['confidence']), 'leverage': LEVERAGE,
                'raw_pnl': raw, 'ps': ps, 'final_pnl': fpnl, 'exit_reason': reason
            })

        if batch != 0.0:
            eq = sig_eq * (1 + batch)
            peak = max(peak, eq)
            mdd = max(mdd, (peak - eq) / peak)
            if (peak - eq) / peak >= MAX_DD_LIMIT:
                halted = True
                break

tdf = pd.DataFrame(trades)
if len(tdf) == 0:
    print('\nNo trades!')
else:
    tdf['month'] = tdf['date'].dt.to_period('M')
    print(f'\n{"="*90}')
    print(f'  15-min + LogReg + TP=5%/Trail=2.5%/SL=1.5% + {LEVERAGE}x')
    print(f'{"="*90}')
    print(f'{"Month":<10} {"Return%":>8} {"Trades":>7} {"Win%":>6} {"T/d":>6} {"AvgPnL":>9} {"Equity":>10}')
    print(f'{"-"*60}')
    eq_m = 1.0
    for mo, grp in tdf.groupby('month'):
        ms = eq_m; win = grp[grp['final_pnl'] > 0]; nd = grp['date'].nunique()
        for _, t in grp.iterrows(): eq_m *= (1 + t['final_pnl'])
        ret = (eq_m / ms - 1) * 100; wr_ = len(win) / len(grp) * 100
        tpd_ = len(grp) / max(nd, 1); apnl = grp['final_pnl'].mean() * 100
        s = '+' if ret >= 0 else ''
        print(f'{str(mo):<10} {s}{ret:>7.2f}% {len(grp):>7} {wr_:>5.1f}% {tpd_:>5.1f} {apnl:>+8.4f}% ${eq_m:>9.4f}')

    tr_ = (eq - 1) * 100; tt = len(tdf); tw = len(tdf[tdf['final_pnl'] > 0])
    twr = tw / tt * 100; nd_total = (te - ts).days; atpd = tt / max(nd_total, 1)
    tp_r = len(tdf[tdf['exit_reason'] == 'tp']) / tt * 100
    sl_r = len(tdf[tdf['exit_reason'] == 'sl']) / tt * 100
    tr_r = len(tdf[tdf['exit_reason'] == 'trailing']) / tt * 100
    to_r = len(tdf[tdf['exit_reason'] == 'timeout']) / tt * 100

    pm = 0; nm_ = 0
    for mo, grp in tdf.groupby('month'):
        if grp['final_pnl'].sum() > 0: pm += 1
        else: nm_ += 1

    print(f'{"-"*60}')
    print(f'{str("TOTAL"):<10} {tr_:>+7.2f}% {tt:>7} {twr:>5.1f}% {atpd:>5.1f}')
    print(f'\n{"="*70}')
    print(f'  FINAL RESULTS')
    print(f'{"="*70}')
    print(f'  Total return: {tr_:+.2f}%')
    print(f'  Max DD: {mdd*100:.2f}%')
    print(f'  Win Rate: {twr:.1f}%')
    print(f'  Trades: {tt} ({atpd:.1f}/day)')
    print(f'  Exits: TP={tp_r:.1f}%  SL={sl_r:.1f}%  Trail={tr_r:.1f}%  Timeout={to_r:.1f}%')
    print(f'  Profitable months: {pm}/{pm+nm_}')
    print(f'  Final equity: ${eq:.4f}')
    print(f'  {"✅ PROFITABLE" if tr_>0 else "❌ LOSS"}')
