#!/usr/bin/env python3
"""Адаптивная стратегия: частый ретрейн (7д) + короткое окно (60д) + защита от серий лоссов."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
TOP_K = 1; SIGNAL_FREQ_HOURS = 2; MIN_TRAIN_ROWS = 5000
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
    # Режимные фичи
    df['ema20']=c.ewm(span=20,adjust=False).mean()
    df['ema50']=c.ewm(span=50,adjust=False).mean()
    df['ema_cross']=df['ema20']/df['ema50'].replace(0,np.nan)-1
    df['price_vs_ema50']=c/df['ema50'].replace(0,np.nan)-1
    df['ret_40']=c/c.shift(40)-1; df['ret_80']=c/c.shift(80)-1
    df['target']=np.where(c.shift(-HORIZON)/c-1>0,1,-1).astype(int)
    return df, HORIZON

def sim_trade(entry, direction, future):
    ent=entry*(1+direction*SLIPPAGE); max_pnl=0.0
    for p in future:
        pnl=(p/ent-1) if direction==1 else (ent/p-1)
        max_pnl=max(max_pnl, pnl)
        if max_pnl<0.025 and pnl<=-0.015: return -0.015-2*COMMISSION-2*SLIPPAGE,'sl'
        if pnl>=0.05: return 0.05-2*COMMISSION-2*SLIPPAGE,'tp_5'
        if max_pnl>=0.04 and pnl<0.04: return 0.04-2*COMMISSION-2*SLIPPAGE,'trail_4'
        if max_pnl>=0.03 and pnl<0.03: return 0.03-2*COMMISSION-2*SLIPPAGE,'trail_3'
        if max_pnl>=0.025 and pnl<0.025: return 0.025-2*COMMISSION-2*SLIPPAGE,'trail_25'
    return max_pnl-2*COMMISSION-2*SLIPPAGE,'end'

# Загрузка
gs=pd.Timestamp('2024-10-01'); ge=pd.Timestamp('2026-06-16 23:55')
all_data_raw={}; HORIZON=None
for p in pairs:
    df=load_pair(p,gs,ge)
    if df is not None and len(df)>=10000:
        df15=resample_15min(df); fdf,hz=features(df15,48)
        if HORIZON is None: HORIZON=hz
        all_data_raw[p]=fdf

ct=all_data_raw[pairs[0]].index
for df in all_data_raw.values(): ct=ct.intersection(df.index)
rows=[]
for p,df in all_data_raw.items():
    df=df.reindex(ct); df[PRICE_COLS]=df[PRICE_COLS].ffill(limit=3)
    df=df.dropna(subset=PRICE_COLS); df['pair']=p; rows.append(df)
stacked=pd.concat(rows,ignore_index=False).reset_index().rename(columns={'index':'time'})
excl=set(PRICE_COLS+['time','pair','target','ema20','ema50'])
fcols=[c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]
print(f'Данные: {len(stacked):,} строк, {len(fcols)} признаков', flush=True)

ts=pd.Timestamp('2026-01-01'); te=pd.Timestamp('2026-06-16 23:55')
days=pd.date_range(ts,te,freq='D')
pair_dfs={p:stacked[stacked['pair']==p].sort_values('time').reset_index(drop=True) for p in pairs}
pair_closes={p:pair_dfs[p]['close'].values for p in pairs}
pair_times={p:pair_dfs[p]['time'].values.astype(np.int64) for p in pairs}

model=None; last_tr=-999; trades=[]; eq=1.0; peak=1.0
consecutive_losses=0; reduced_mode=False; trades_in_reduced=0

print('Бэктест: 60д окно + ретрейн 7д + защита от серий...', flush=True)

for i,day in enumerate(days):
    if i%30==0:
        dd_pct=(peak-eq)/peak*100
        print(f'  День {i+1}/{len(days)} | EQ: ${eq*20000:,.0f} | DD: {dd_pct:.1f}% | Сделок: {len(trades)}', flush=True)

    # === Защита от серии лоссов ===
    dd_level = (peak - eq) / peak
    if reduced_mode:
        trades_in_reduced += 1
        if trades_in_reduced >= 10:
            reduced_mode = False  # возвращаемся к норме через 10 сделок
            consecutive_losses = 0

    # === Обучение (7д окно) ===
    if model is None or (i-last_tr) >= 7:
        tr_end=day-pd.Timedelta(days=1); tr_start=tr_end-pd.Timedelta(days=60)
        mask=(stacked['time']>=tr_start)&(stacked['time']<=tr_end)
        tdf=stacked.loc[mask].dropna(subset=fcols+['target'])
        if len(tdf)>=MIN_TRAIN_ROWS:
            if len(tdf)>50000: tdf=tdf.sample(50000,random_state=i)
            model=LogisticRegression(max_iter=1000,C=0.5,class_weight='balanced',random_state=42,n_jobs=4)
            model.fit(tdf[fcols].fillna(0).values,tdf['target'].astype(int).values)
            last_tr=i
    if model is None: continue

    for hour in range(0,24,SIGNAL_FREQ_HOURS):
        st=day+pd.Timedelta(hours=hour); se=st+pd.Timedelta(hours=SIGNAL_FREQ_HOURS)
        mask=(stacked['time']>=st)&(stacked['time']<se); window=stacked.loc[mask]
        if len(window)<len(pairs): continue

        X=window[fcols].fillna(0).values; proba=model.predict_proba(X)
        idx_1=list(model.classes_).index(1) if 1 in model.classes_ else 1
        preds=model.classes_[np.argmax(proba,axis=1)]; conf=np.abs(proba[:,idx_1]-0.5)*2
        window=window.copy(); window['prediction']=preds; window['confidence']=conf
        if 'adx' in window.columns: window=window[window['adx']>20]
        if len(window)<TOP_K: continue
        sel=window.sort_values('confidence',ascending=False).head(TOP_K)

        sig_eq=eq; batch=0.0
        # Размер позиции: базовый 1/TOP_K, снижаем при серии лоссов или просадке
        ps = 1.0 / TOP_K
        if reduced_mode: ps *= 0.2  # резко снижаем при серии лоссов
        if dd_level > 0.15: ps *= 0.5
        if dd_level > 0.30: ps *= 0.2
        if ps == 0.0: continue

        for _,row in sel.iterrows():
            d_=1 if row['prediction']>0 else -1; ep=row['close']; et=pd.Timestamp(row['time']); p=row['pair']
            idx=np.searchsorted(pair_times[p],et.value); fp=pair_closes[p][idx+1:]
            if len(fp)<5: continue
            raw,reason=sim_trade(ep,d_,fp); fpnl=raw*LEVERAGE*ps; batch+=fpnl
            is_win = fpnl > 0
            trades.append({
                'date':day,'time':et,'pair':p,'direction':d_,'confidence':float(row['confidence']),
                'raw_pnl':raw,'final_pnl':fpnl,'exit_reason':reason,'is_win':is_win,'ps':ps,
            })
        if batch!=0.0:
            eq=sig_eq*(1+batch); peak=max(peak,eq)
            # Обновляем счётчик серий
            if batch <= 0:
                consecutive_losses += 1
                if consecutive_losses >= 5 and not reduced_mode:
                    reduced_mode = True
                    trades_in_reduced = 0
            else:
                consecutive_losses = 0

# === ВЫВОД ===
tdf=pd.DataFrame(trades)
if len(tdf)==0: print('\nНет сделок!'); exit()
tdf['month']=tdf['date'].dt.to_period('M')
INITIAL=20000.0

print(f'\n{"="*100}')
print(f'  АДАПТИВНАЯ СТРАТЕГИЯ: 60д + ретрейн 7д + защита серий')
print(f'{"="*100}')
print(f'{"Месяц":<10} {"Доход%":>9} {"Сделок":>7} {"Win%":>6} {"/день":>6} {"Сред.%":>9} {"Капитал $":>12}')
print(f'{"-"*62}')
eq_m=1.0
for mo,grp in tdf.groupby('month'):
    ms=eq_m; win=grp[grp['is_win']]; nd=grp['date'].nunique()
    for _,t in grp.iterrows(): eq_m*=(1+t['final_pnl'])
    ret=(eq_m/ms-1)*100; wr_=len(win)/len(grp)*100; tpd_=len(grp)/max(nd,1)
    apnl=grp['final_pnl'].mean()*100; s='+' if ret>=0 else ''
    print(f'{str(mo):<10} {s}{ret:>8.2f}% {len(grp):>7} {wr_:>5.1f}% {tpd_:>5.1f} {apnl:>+8.4f}% ${eq_m*INITIAL:>11,.0f}')

tr_=(eq-1)*100; tt=len(tdf); tw=len(tdf[tdf['is_win']]); twr=tw/tt*100
nd_total=(te-ts).days; atpd=tt/max(nd_total,1)
pm=sum(1 for mo,grp in tdf.groupby('month') if grp['final_pnl'].sum()>0)
nm_=sum(1 for mo,grp in tdf.groupby('month') if grp['final_pnl'].sum()<=0)
eq_arr=[1.0]
for _,t in tdf.iterrows(): eq_arr.append(eq_arr[-1]*(1+t['final_pnl']))
eq_arr=np.array(eq_arr); peak_arr=np.maximum.accumulate(eq_arr); dd_arr=(peak_arr-eq_arr)/peak_arr
max_dd=np.max(dd_arr)
print(f'{"-"*62}')
print(f'Итого:   {tr_:>+8.2f}% {tt:>7} {twr:>5.1f}% {atpd:>5.1f}')
print(f'\n{"="*70}')
print(f'  ИТОГИ (старт ${INITIAL:,.0f})')
print(f'{"="*70}')
print(f'  Финальный капитал: ${eq*INITIAL:,.2f}')
print(f'  Прибыль: ${(eq-1)*INITIAL:,.2f}')
print(f'  Макс просадка: {max_dd*100:.1f}% (${max_dd*INITIAL:,.0f})')
print(f'  Прибыльных месяцев: {pm} из {pm+nm_}')
print(f'  {"✅ ПРИБЫЛЬНО" if tr_>0 else "❌ УБЫТОЧНО"}')

# Анализ срабатывания защиты
if 'reduced' in tdf.columns:
    reduced_trades = tdf[tdf['ps'] < 0.3]
    if len(reduced_trades) > 0:
        wr_r = len(reduced_trades[reduced_trades['is_win']]) / len(reduced_trades) * 100
        print(f'\n  Защита сработала: {len(reduced_trades)} сделок с пониженным риском, WR={wr_r:.1f}%')
else:
    reduced_count = len(tdf[tdf['ps'] < 0.5])
    pct = reduced_count / len(tdf) * 100
    print(f'\n  Сделок с пониженным риском: {reduced_count} ({pct:.1f}%)')

# Анализ июня
june=tdf[tdf['month']=='2026-06']
if len(june)>0:
    win_j=june[june['is_win']]; lose_j=june[~june['is_win']]
    print(f'\n  ИЮНЬ 2026: {len(june)} сделок, WR={len(win_j)/len(june)*100:.1f}%, PnL={june["final_pnl"].sum()*100:.2f}%')
    june_sorted=june.sort_values('time')
    first5=june_sorted[june_sorted['time'].dt.day<=5]
    if len(first5)>0:
        wr5=len(first5[first5['is_win']])/len(first5)*100
        print(f'  Первые 5 дней июня: {len(first5)} сделок, WR={wr5:.1f}%, PnL={first5["final_pnl"].sum()*100:.2f}%')
