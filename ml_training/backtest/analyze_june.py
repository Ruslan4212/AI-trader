#!/usr/bin/env python3
"""Анализ почему июнь 2026 ушёл в минус."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
TOP_K = 1; SIGNAL_FREQ_HOURS = 2; RETRAIN_FREQ_DAYS = 30; MIN_TRAIN_ROWS = 10000
COMMISSION = 0.0004; SLIPPAGE = 0.0004; LEVERAGE = 1.0; ADX_PERIOD = 14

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
        rm=df[f'ret_{w}'].rolling(96).mean(); rs=df[f'ret_{w}'].rolling(96).std()
        df[f'zret_{w}']=(df[f'ret_{w}']-rm)/rs.replace(0,np.nan)
    df['price_pos']=(c-l.rolling(48).min())/(h.rolling(48).max()-l.rolling(48).min()).replace(0,np.nan)
    vm=v.rolling(48).mean(); vs2=v.rolling(48).std(); df['vol_z']=(v-vm)/vs2.replace(0,np.nan)
    df['target']=np.where(c.shift(-HORIZON)/c-1>0,1,-1).astype(int)
    return df, HORIZON

def sim_trade(entry, direction, future):
    ent=entry*(1+direction*SLIPPAGE)
    max_pnl=0.0
    for p in future:
        pnl=(p/ent-1) if direction==1 else (ent/p-1)
        max_pnl=max(max_pnl, pnl)
        if max_pnl<0.025:
            if pnl<=-0.015: return -0.015-2*COMMISSION-2*SLIPPAGE, 'sl'
        if max_pnl>=0.05 and pnl<0.05: return 0.05-2*COMMISSION-2*SLIPPAGE, 'tp_5'
        if pnl>=0.05: return 0.05-2*COMMISSION-2*SLIPPAGE, 'tp_5'
        if max_pnl>=0.04 and pnl<0.04: return 0.04-2*COMMISSION-2*SLIPPAGE, 'trail_4'
        if max_pnl>=0.03 and pnl<0.03: return 0.03-2*COMMISSION-2*SLIPPAGE, 'trail_3'
        if max_pnl>=0.025 and pnl<0.025: return 0.025-2*COMMISSION-2*SLIPPAGE, 'trail_25'
    return max_pnl-2*COMMISSION-2*SLIPPAGE, 'end'

# Load and resample
gs = pd.Timestamp('2024-10-01'); ge = pd.Timestamp('2026-06-16 23:55')
all_data = {}; HORIZON = None
for p in pairs:
    df = load_pair(p, gs, ge)
    if df is not None and len(df) >= 10000:
        df15 = resample_15min(df); fdf, hz = features(df15, 48)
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

ts = pd.Timestamp('2026-01-01'); te = pd.Timestamp('2026-06-16 23:55')
days = pd.date_range(ts, te, freq='D')
pair_dfs = {p: stacked[stacked['pair']==p].sort_values('time').reset_index(drop=True) for p in pairs}
pair_closes = {p: pair_dfs[p]['close'].values for p in pairs}
pair_times = {p: pair_dfs[p]['time'].values.astype(np.int64) for p in pairs}

model = None; last_tr = -999; trades = []

for i, day in enumerate(days):
    if model is None or (i-last_tr) >= RETRAIN_FREQ_DAYS:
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
        st = day + pd.Timedelta(hours=hour); se = st + pd.Timedelta(hours=SIGNAL_FREQ_HOURS)
        mask = (stacked['time'] >= st) & (stacked['time'] < se)
        window = stacked.loc[mask]
        if len(window) < len(pairs): continue

        X = window[fcols].fillna(0).values; proba = model.predict_proba(X)
        idx_1 = list(model.classes_).index(1) if 1 in model.classes_ else 1
        preds = model.classes_[np.argmax(proba, axis=1)]
        conf = np.abs(proba[:, idx_1] - 0.5) * 2
        window = window.copy(); window['prediction'] = preds; window['confidence'] = conf
        if 'adx' in window.columns: window = window[window['adx'] > 20]
        if len(window) < TOP_K: continue
        sel = window.sort_values('confidence', ascending=False).head(TOP_K)
        ps = 1.0 / TOP_K

        for _, row in sel.iterrows():
            d_ = 1 if row['prediction'] > 0 else -1
            ep = row['close']; et = pd.Timestamp(row['time']); p = row['pair']
            idx = np.searchsorted(pair_times[p], et.value)
            fp = pair_closes[p][idx + 1:]
            if len(fp) < 5: continue
            raw, reason = sim_trade(ep, d_, fp)
            fpnl = raw * LEVERAGE * ps
            trades.append({
                'date': day, 'time': et, 'pair': p, 'direction': d_,
                'confidence': float(row['confidence']),
                'raw_pnl': raw, 'final_pnl': fpnl, 'exit_reason': reason,
                'adx': float(row.get('adx', 0)),
                'prediction': int(d_),
            })

tdf = pd.DataFrame(trades)
tdf['month'] = tdf['date'].dt.to_period('M')
tdf['is_win'] = tdf['final_pnl'] > 0

june = tdf[tdf['month'] == '2026-06']
may = tdf[tdf['month'] == '2026-05']
jan = tdf[tdf['month'] == '2026-01']

print("=" * 70)
print("  АНАЛИЗ ПРОВАЛА ИЮНЯ 2026")
print("=" * 70)

# 1. Базовая статистика
print(f"\n--- 1. СРАВНЕНИЕ МЕСЯЦЕВ ---")
for name, mdf in [('Январь', jan), ('Май', may), ('Июнь', june)]:
    wins = mdf[mdf['is_win']]
    losses = mdf[~mdf['is_win']]
    print(f"\n  {name}:")
    print(f"    Сделок: {len(mdf)}")
    print(f"    Доход: {mdf['final_pnl'].sum()*100:.2f}%")
    print(f"    WinRate: {len(wins)/len(mdf)*100:.1f}%")
    print(f"    Средняя профитная сделка: {wins['final_pnl'].mean()*100:.3f}%" if len(wins) > 0 else "    Нет профитных")
    print(f"    Средняя убыточная сделка: {losses['final_pnl'].mean()*100:.3f}%" if len(losses) > 0 else "    Нет убыточных")
    print(f"    Avg PnL: {mdf['final_pnl'].mean()*100:.4f}%")

# 2. Распределение по парам
print(f"\n--- 2. КАКИЕ ПАРЫ ТЯНУТ ВНИЗ В ИЮНЕ ---")
pair_pnl = june.groupby('pair').agg(
    сделок=('final_pnl', 'count'),
    доход=('final_pnl', 'sum'),
    winrate=('is_win', 'mean'),
).sort_values('доход')
pair_pnl['доход'] = pair_pnl['доход'] * 100
pair_pnl['winrate'] = pair_pnl['winrate'] * 100
print(pair_pnl.to_string())

# 3. Типы выходов
print(f"\n--- 3. ТИПЫ ВЫХОДОВ В ИЮНЕ vs ДРУГИЕ МЕСЯЦЫ ---")
for name, mdf in [('Все месяцы', tdf), ('Январь', jan), ('Май', may), ('Июнь', june)]:
    print(f"\n  {name}:")
    for reason in ['sl', 'trail_25', 'trail_3', 'trail_4', 'tp_5', 'end']:
        sub = mdf[mdf['exit_reason'] == reason]
        if len(sub) > 0:
            print(f"    {reason:12s}: {len(sub):>4} шт ({len(sub)/len(mdf)*100:>5.1f}%) | avg={sub['final_pnl'].mean()*100:>+7.3f}%")

# 4. Анализ по неделям июня
print(f"\n--- 4. ПОМЕСЯЧНАЯ ДИНАМИКА ИЮНЯ (по 5-дневкам) ---")
june_sorted = june.sort_values('time').reset_index(drop=True)
june_sorted['day_of_month'] = june_sorted['time'].dt.day
# group into 5-day periods
june_sorted['week_period'] = (june_sorted['day_of_month'] - 1) // 5
for wp, grp in june_sorted.groupby('week_period'):
    days_range = f"{wp*5+1}-{min((wp+1)*5, 16)} июня"
    wins = grp[grp['is_win']]
    print(f"  {days_range:15s}: {len(grp):>3} сделок | доход {grp['final_pnl'].sum()*100:>+7.2f}% | WR {len(wins)/len(grp)*100:>5.1f}%")

# 5. Проверка доли лонгов/шортов
print(f"\n--- 5. ДИСБАЛАНС НАПРАВЛЕНИЙ ---")
for name, mdf in [('Январь', jan), ('Май', may), ('Июнь', june)]:
    longs = mdf[mdf['direction'] == 1]
    shorts = mdf[mdf['direction'] == -1]
    l_wr = longs['is_win'].mean() * 100 if len(longs) > 0 else 0
    s_wr = shorts['is_win'].mean() * 100 if len(shorts) > 0 else 0
    print(f"  {name}:")
    print(f"    Лонги:  {len(longs):>4} ({len(longs)/len(mdf)*100:>5.1f}%) WR={l_wr:.1f}%")
    print(f"    Шорты: {len(shorts):>4} ({len(shorts)/len(mdf)*100:>5.1f}%) WR={s_wr:.1f}%")

# 6. ADX анализ
print(f"\n--- 6. ADX АНАЛИЗ (трендовость рынка) ---")
for name, mdf in [('Январь', jan), ('Май', may), ('Июнь', june)]:
    if 'adx' in mdf.columns:
        print(f"  {name}: средний ADX={mdf['adx'].mean():.1f}, медиана ADX={mdf['adx'].median():.1f}")

# 7. Confidence анализ
print(f"\n--- 7. УВЕРЕННОСТЬ МОДЕЛИ (confidence) ---")
for name, mdf in [('Январь', jan), ('Май', may), ('Июнь', june)]:
    wins = mdf[mdf['is_win']]
    losses = mdf[~mdf['is_win']]
    print(f"  {name}:")
    print(f"    Средний confidence в профитных: {wins['confidence'].mean():.4f}")
    print(f"    Средний confidence в убыточных: {losses['confidence'].mean():.4f}")
    print(f"    Корреляция confidence и PnL: {mdf['confidence'].corr(mdf['final_pnl']):.4f}")

# 8. Последовательность сделок
print(f"\n--- 8. СЕРИИ ПОДРЯД В ИЮНЕ ---")
tdf_sorted = tdf.sort_values('time').reset_index(drop=True)
tdf_sorted['is_win'] = tdf_sorted['final_pnl'] > 0
june_idx = tdf_sorted[tdf_sorted['month'] == '2026-06'].index
# find longest losing streak in june
cur_loss = 0; max_loss = 0; cur_win = 0; max_win = 0
for i in june_idx:
    if tdf_sorted.loc[i, 'is_win']:
        cur_loss = 0; cur_win += 1
        max_win = max(max_win, cur_win)
    else:
        cur_win = 0; cur_loss += 1
        max_loss = max(max_loss, cur_loss)
print(f"  Макс серия побед: {max_win}")
print(f"  Макс серия поражений: {max_loss}")

# also check prev month
may_idx = tdf_sorted[tdf_sorted['month'] == '2026-05'].index
cur_loss = 0; max_loss = 0; cur_win = 0; max_win = 0
for i in may_idx:
    if tdf_sorted.loc[i, 'is_win']:
        cur_loss = 0; cur_win += 1
        max_win = max(max_win, cur_win)
    else:
        cur_win = 0; cur_loss += 1
        max_loss = max(max_loss, cur_loss)
print(f"  Май макс серия побед: {max_win}, поражений: {max_loss}")

# 9. Общая доходность рынка в июне
print(f"\n--- 9. ОБЩАЯ ДОХОДНОСТЬ РЫНКА В ИЮНЕ (по BTC) ---")
btc = load_pair('btcusdt', pd.Timestamp('2026-05-01'), pd.Timestamp('2026-06-16 23:55'))
if btc is not None and len(btc) > 0:
    btc_15 = resample_15min(btc)
    start_price = btc_15.iloc[0]['close']
    end_price = btc_15.iloc[-1]['close'] if len(btc_15) > 0 else start_price
    btc_ret = (end_price / start_price - 1) * 100
    print(f"  BTC с 1 мая по 16 июня: {btc_ret:+.2f}%")
    # volatility
    btc_15['ret'] = btc_15['close'].pct_change()
    vol = btc_15['ret'].std() * np.sqrt(96) * 100  # annualized approx
    print(f"  Волатильность BTC (15-мин): {btc_15['ret'].std()*100:.3f}%/свеча")
    
    # Check major drawdowns
    btc_15['peak'] = btc_15['close'].cummax()
    btc_15['dd'] = (btc_15['peak'] - btc_15['close']) / btc_15['peak']
    max_btc_dd = btc_15['dd'].max() * 100
    print(f"  Макс просадка BTC: {max_btc_dd:.1f}%")

print(f"\n{'='*70}")
print(f"  ВЫВОДЫ")
print(f"{'='*70}")
