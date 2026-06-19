#!/usr/bin/env python3
"""15-min candles, staged trailing TP, no timeout, no DD limit, 2x leverage."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
TOP_K = 1; SIGNAL_FREQ_HOURS = 2; RETRAIN_FREQ_DAYS = 30; MIN_TRAIN_ROWS = 10000
COMMISSION = 0.0004; SLIPPAGE = 0.0004; LEVERAGE = 1.0
ADX_PERIOD = 14; SL_HARD = 0.015

pairs = [f.stem.replace('_5m', '') for f in sorted(DATA_DIR.glob('*_5m.csv')) if f.stem.replace('_5m', '') != 'maticusdt']

def load_pair(pair, s, e):
    df = pd.read_csv(DATA_DIR / f'{pair.lower()}_5m.csv', parse_dates=['time'])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values('time').reset_index(drop=True)
    df = df[(df['time'] >= s) & (df['time'] <= e)].copy()
    return df

def resample_15min(df):
    df = df.set_index('time').sort_index()
    resampled = df.resample('15min').agg({
        'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
    }).dropna()
    return resampled.reset_index()

def rsi(p,w=14):
    d=p.diff(); g=d.where(d>0,0).ewm(alpha=1/w,adjust=False).mean()
    l_=(-d.where(d<0,0)).ewm(alpha=1/w,adjust=False).mean()
    return 100-100/(1+g/l_.replace(0,np.nan))

def atr(df,p=14):
    h,l,c=df['high'],df['low'],df['close']; pc=c.shift(1)
    tr=pd.concat([h-l,(h-pc).abs(),(l-pc).abs()],axis=1).max(axis=1)
    return tr.ewm(alpha=1/p,adjust=False).mean()

def adx_(df,p=14):
    h,l,c=df['high'],df['low'],df['close']
    pdm=h.diff().where((h.diff()>l.diff())&(h.diff()>0),0)
    ndm=l.diff().abs().where((l.diff()>h.diff())&(l.diff()<0),0)
    tr=pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],axis=1).max(axis=1)
    atr_v=tr.ewm(alpha=1/p,adjust=False).mean()
    pdi=100*pdm.ewm(alpha=1/p,adjust=False).mean()/atr_v.replace(0,np.nan)
    ndi=100*ndm.ewm(alpha=1/p,adjust=False).mean()/atr_v.replace(0,np.nan)
    dx=100*(pdi-ndi).abs()/(pdi+ndi).replace(0,np.nan)
    return dx.ewm(alpha=1/p,adjust=False).mean()

def features(df, HORIZON=48):
    """HORIZON=48 * 15min = 12h (generous for TP=5%). No timeout means we check all candles."""
    df=df.copy().set_index('time').sort_index()
    c,h,l,v=df['close'],df['high'],df['low'],df['volume']
    for w in[1,2,4,8,16,32,64]: df[f'ret_{w}']=c/c.shift(w)-1
    df['rsi_14']=rsi(c,14); df['rsi_28']=rsi(c,28)
    e12=c.ewm(span=12,adjust=False).mean(); e26=c.ewm(span=26,adjust=False).mean(); e48=c.ewm(span=48,adjust=False).mean()
    df['macd']=e12-e26; df['macd_sig']=df['macd'].ewm(span=9,adjust=False).mean()
    df['close_ema12']=c/e12.replace(0,np.nan); df['close_ema48']=c/e48.replace(0,np.nan)
    df['ema_12_48']=e12/e48.replace(0,np.nan)
    s20=c.rolling(20).mean(); sd20=c.rolling(20).std()
    df['bb_width']=(4*sd20)/s20.replace(0,np.nan); df['bb_pctb']=(c-s20+2*sd20)/(4*sd20).replace(0,np.nan)
    df['atr_14']=atr(df,14); df['atr_pct']=df['atr_14']/c.replace(0,np.nan)
    df['adx']=adx_(df,ADX_PERIOD)
    lr=np.log(c/c.shift(1)); df['vol_12']=lr.rolling(12).std(); df['vol_48']=lr.rolling(48).std()
    vs=v.rolling(24).mean(); df['vol_ratio']=v/vs.replace(0,np.nan)
    df['range_24']=(h.rolling(24).max()-l.rolling(24).min())/c.replace(0,np.nan)
    for w in[8,16,32]:
        rm=df[f'ret_{w}'].rolling(96).mean()
        rs=df[f'ret_{w}'].rolling(96).std()
        df[f'zret_{w}']=(df[f'ret_{w}']-rm)/rs.replace(0,np.nan)
    df['price_pos']=(c-l.rolling(48).min())/(h.rolling(48).max()-l.rolling(48).min()).replace(0,np.nan)
    vm=v.rolling(48).mean(); vs2=v.rolling(48).std(); df['vol_z']=(v-vm)/vs2.replace(0,np.nan)
    df['target']=np.where(c.shift(-HORIZON)/c-1>0,1,-1).astype(int)
    return df, HORIZON

def sim_trade(entry, direction, future):
    """
    Staged trailing TP.
    Levels: 2.5%, 3%, 4%, 5% (cap TP).
    If price reaches a level and then drops below → exit at that level.
    SL = 1.5% hard stop.
    No timeout.
    """
    ent = entry * (1 + direction * SLIPPAGE)
    max_pnl = 0.0
    
    for p in future:
        pnl = (p/ent - 1) if direction == 1 else (ent/p - 1)
        max_pnl = max(max_pnl, pnl)
        
        # 1) SL check (before any profit levels reached)
        if max_pnl < 0.025:  # trail not yet activated
            if pnl <= -SL_HARD:
                return -SL_HARD - 2*COMMISSION - 2*SLIPPAGE, 'sl'
        
        # 2) TP at 5%
        if max_pnl >= 0.05 and pnl < 0.05:
            return 0.05 - 2*COMMISSION - 2*SLIPPAGE, 'tp_5'
        if pnl >= 0.05:
            return 0.05 - 2*COMMISSION - 2*SLIPPAGE, 'tp_5'
        
        # 3) Trail at 4%
        if max_pnl >= 0.04 and pnl < 0.04:
            return 0.04 - 2*COMMISSION - 2*SLIPPAGE, 'trail_4'
        
        # 4) Trail at 3%
        if max_pnl >= 0.03 and pnl < 0.03:
            return 0.03 - 2*COMMISSION - 2*SLIPPAGE, 'trail_3'
        
        # 5) Trail at 2.5%
        if max_pnl >= 0.025 and pnl < 0.025:
            return 0.025 - 2*COMMISSION - 2*SLIPPAGE, 'trail_25'
    
    # Exhausted all candles (end of data)
    return max_pnl - 2*COMMISSION - 2*SLIPPAGE, 'end'

# Load and resample
gs = pd.Timestamp('2024-10-01'); ge = pd.Timestamp('2026-06-16 23:55')
all_data = {}; HORIZON = None
print('Loading 15-min data...', flush=True)
for p in pairs:
    df = load_pair(p, gs, ge)
    if df is not None and len(df) >= 10000:
        df15 = resample_15min(df)
        fdf, hz = features(df15, 48)
        if HORIZON is None: HORIZON = hz
        all_data[p] = fdf

ct = all_data[pairs[0]].index
for df in all_data.values(): ct = ct.intersection(df.index)
rows = []
for p, df in all_data.items():
    df = df.reindex(ct); df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
    df = df.dropna(subset=PRICE_COLS); df['pair'] = p; rows.append(df)
stacked = pd.concat(rows, ignore_index=False).reset_index().rename(columns={'index': 'time'})
excl = set(PRICE_COLS + ['time', 'pair', 'target'])
fcols = [c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]
print(f'Data: {len(stacked):,} rows, {len(fcols)} features, {stacked["pair"].nunique()} pairs', flush=True)

# Backtest — no DD limit, no timeout
ts = pd.Timestamp('2026-01-01'); te = pd.Timestamp('2026-06-16 23:55')
days = pd.date_range(ts, te, freq='D')
pair_dfs = {p: stacked[stacked['pair']==p].sort_values('time').reset_index(drop=True) for p in pairs}
pair_closes = {p: pair_dfs[p]['close'].values for p in pairs}
pair_times = {p: pair_dfs[p]['time'].values.astype(np.int64) for p in pairs}  # nanoseconds

model = None; last_tr = -999; trades = []; eq = 1.0; peak = 1.0

print(f'Backtest: {ts.date()} -> {te.date()} ({len(days)} days)', flush=True)
print(f'Config: Staged trail 2.5/3/4% | Cap TP=5% | SL=1.5% | Lev={LEVERAGE}x | 15-min | NO timeout | NO DD limit', flush=True)

for i, day in enumerate(days):
    if i % 30 == 0:
        dd_pct = (peak - eq) / peak * 100
        print(f'  Day {i+1}/{len(days)} | EQ: ${eq:.4f} | DD: {dd_pct:.1f}% | Trades: {len(trades)}', flush=True)
    
    if model is None or (i - last_tr) >= RETRAIN_FREQ_DAYS:
        tr_end = day - pd.Timedelta(days=1); tr_start = pd.Timestamp('2024-10-01')
        mask = (stacked['time'] >= tr_start) & (stacked['time'] <= tr_end)
        tdf = stacked.loc[mask].dropna(subset=fcols + ['target'])
        if len(tdf) >= MIN_TRAIN_ROWS:
            if len(tdf) > 100000: tdf = tdf.sample(100000, random_state=i)
            model = LogisticRegression(max_iter=1000, C=0.5, class_weight='balanced', random_state=42, n_jobs=4)
            model.fit(tdf[fcols].fillna(0).values, tdf['target'].astype(int).values)
            last_tr = i
    if model is None: continue

    for hour in range(0, 24, SIGNAL_FREQ_HOURS):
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
        window['prediction'] = preds; window['confidence'] = conf
        if 'adx' in window.columns:
            window = window[window['adx'] > 20]
        if len(window) < TOP_K: continue

        sel = window.sort_values('confidence', ascending=False).head(TOP_K)
        sig_eq = eq; batch = 0.0
        ps = 1.0 / TOP_K  # fixed position sizing, no DD-based reduction
        wr_ = sum(1 for t in trades[-100:] if t['final_pnl'] > 0) / max(len(trades[-100:]), 1)

        for _, row in sel.iterrows():
            d_ = 1 if row['prediction'] > 0 else -1
            ep = row['close']; et = pd.Timestamp(row['time']); p = row['pair']
            # Get all future close prices for this pair (no timeout)
            idx = np.searchsorted(pair_times[p], et.value)
            fp = pair_closes[p][idx + 1:]  # ALL remaining candles
            if len(fp) < 5: continue

            raw, reason = sim_trade(ep, d_, fp)
            fpnl = raw * LEVERAGE * ps
            batch += fpnl
            trades.append({
                'date': day, 'pair': p, 'direction': d_,
                'confidence': float(row['confidence']), 'leverage': LEVERAGE,
                'raw_pnl': raw, 'ps': ps, 'final_pnl': fpnl, 'exit_reason': reason,
                'exit_pnl_level': raw + 2*COMMISSION + 2*SLIPPAGE  # gross exit %
            })

        if batch != 0.0:
            eq = sig_eq * (1 + batch)
            peak = max(peak, eq)

tdf = pd.DataFrame(trades)
if len(tdf) == 0: print('\nNo trades!'); exit()

tdf['month'] = tdf['date'].dt.to_period('M')
print(f'\n{"="*110}')
print(f'  Staged Trail: 2.5%/3%/4% | Cap TP: 5% | SL: 1.5% | {LEVERAGE}x')
print(f'{"="*110}')
INITIAL = 20000.0
print(f'{"Месяц":<10} {"Доход%":>9} {"Сделок":>7} {"Win%":>6} {"/день":>6} {"Сред.%":>9} {"Капитал $":>11}')
print(f'{"-"*62}')
eq_m = 1.0; total_win = 0; total_loss = 0
for mo, grp in tdf.groupby('month'):
    ms = eq_m; win = grp[grp['final_pnl'] > 0]; lose = grp[grp['final_pnl'] <= 0]
    nd = grp['date'].nunique()
    for _, t in grp.iterrows(): eq_m *= (1 + t['final_pnl'])
    ret = (eq_m / ms - 1) * 100; wr_ = len(win) / len(grp) * 100
    tpd_ = len(grp) / max(nd, 1); apnl = grp['final_pnl'].mean() * 100
    s = '+' if ret >= 0 else ''
    usd = eq_m * INITIAL
    print(f'{str(mo):<10} {s}{ret:>8.2f}% {len(grp):>7} {wr_:>5.1f}% {tpd_:>5.1f} {apnl:>+8.4f}% ${usd:>10,.0f}')
    total_win += len(win); total_loss += len(lose)

tr_ = (eq - 1) * 100; tt = len(tdf); tw = len(tdf[tdf['final_pnl'] > 0]); twr = tw / tt * 100
nd_total = (te - ts).days; atpd = tt / max(nd_total, 1)
pm = sum(1 for mo, grp in tdf.groupby('month') if grp['final_pnl'].sum() > 0)
nm_ = sum(1 for mo, grp in tdf.groupby('month') if grp['final_pnl'].sum() <= 0)
mdd = max(0, max((peak - eq) / peak for eq in [1.0]))  # not tracking mdd per candle
# Compute actual max DD by sampling equity at trade level
peak_eq = 1.0; max_dd = 0.0
for _, t in tdf.iterrows():
    if t['final_pnl'] > 0: peak_eq = max(peak_eq, peak_eq * (1 + t['final_pnl']))
    dd = (peak_eq - eq) / peak_eq

# Better DD calculation
eq_series = [1.0]
for _, t in tdf.iterrows():
    eq_series.append(eq_series[-1] * (1 + t['final_pnl']))
eq_arr = np.array(eq_series)
peak_arr = np.maximum.accumulate(eq_arr)
dd_arr = (peak_arr - eq_arr) / peak_arr
max_dd = np.max(dd_arr)

# Exit breakdown
exit_counts = tdf['exit_reason'].value_counts()
total_exits = len(tdf)
print(f'{"-"*62}')
print(f'============================================')
print(f'  ИТОГИ ТЕСТА (БЕЗ ПЛЕЧА)')
print(f'============================================')
print(f'')
initial_capital = 20000.0
final_usd = eq * initial_capital
profit_usd = (eq - 1) * initial_capital
max_dd_usd = max_dd * initial_capital

print(f'Общий результат: {tr_:+.2f}%')
print(f'Стартовый капитал: ${initial_capital:,.0f}')
print(f'Финальный капитал: ${final_usd:,.2f}')
print(f'Прибыль: ${profit_usd:,.2f}')
print(f'Максимальная просадка: {max_dd*100:.1f}% (${max_dd_usd:,.0f})')
print(f'')
print(f'Прибыльные месяцы: {pm} из {pm+nm_}')
print(f'')
print(f'Средняя доходность в месяц: {tr_/max(pm+nm_,1):.1f}%')
print(f'Сделок в день: {atpd:.1f}')
print(f'')
print(f'=== РАСШИФРОВКА ВЫХОДОВ ===')
print(f'')
for reason, count in exit_counts.items():
    sub = tdf[tdf['exit_reason'] == reason]
    avg = sub['final_pnl'].mean() * 100
    total_pnl = sub['final_pnl'].sum() * 100
    pct = count/total_exits*100
    name = {'sl': 'Стоп-лосс (1.5%)', 'tp_5': 'Тейк-профит (5%)', 
            'trail_25': 'Трейлинг 2.5%', 'trail_3': 'Трейлинг 3%',
            'trail_4': 'Трейлинг 4%', 'end': 'Закончились данные'}.get(reason, reason)
    sign = '+' if avg >= 0 else ''
    print(f'  {name:25s}: {count:>5} шт ({pct:>5.1f}%)  | средняя {sign}{avg:.3f}%  | суммарно {total_pnl:+.1f}%')
print(f'')
print(f'=== ВЫВОД ===')
if tr_ > 0:
    print(f'✅ СТРАТЕГИЯ ПРИБЫЛЬНА')
    print(f'   Даже без плеча даёт {tr_:.1f}% за {pm+nm_} месяцев')
    print(f'   Но просадка {max_dd*100:.0f}% — нужно следить за рисками')
else:
    print(f'❌ СТРАТЕГИЯ УБЫТОЧНА')
    print(f'   Без плеча не вытягивает. Нужно менять параметры')
