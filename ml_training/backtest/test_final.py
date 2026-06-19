#!/usr/bin/env python3
"""Финальная конфигурация: NO TRX, SL 1.5% (1.3-2.5%) + детальный анализ.
Также тест: удаление всех убыточных пар."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
TOP_K = 1; SIGNAL_FREQ_HOURS = 2; RETRAIN_FREQ_DAYS = 30; MIN_TRAIN_ROWS = 10000
COMMISSION = 0.0004; SLIPPAGE = 0.0004; LEVERAGE = 1.0; ADX_PERIOD = 14
SL_BASE = 0.015; SL_CLAMP_MIN = 0.013; SL_CLAMP_MAX = 0.025

all_pairs = sorted([f.stem.replace('_5m', '') for f in DATA_DIR.glob('*_5m.csv') if f.stem.replace('_5m', '') != 'maticusdt'])

def load_pair(pair, s, e):
    df = pd.read_csv(DATA_DIR / f'{pair.lower()}_5m.csv', parse_dates=['time'])
    df.columns = [c.lower() for c in df.columns]
    return df[(df['time']>=s)&(df['time']<=e)].sort_values('time').reset_index(drop=True)

def resample_15min(df):
    return df.set_index('time').sort_index().resample('15min').agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'}).dropna().reset_index()

def rsi(p,w=14):
    d=p.diff(); g=d.where(d>0,0).ewm(alpha=1/w,adjust=False).mean()
    l=(-d.where(d<0,0)).ewm(alpha=1/w,adjust=False).mean()
    return 100-100/(1+g/l.replace(0,np.nan))

def atr(df,p=14):
    h,l,c=df['high'],df['low'],df['close']; pc=c.shift(1)
    tr=(h-l).abs().combine((h-pc).abs(),max).combine((l-pc).abs(),max)
    return tr.ewm(alpha=1/p,adjust=False).mean()

def adx_(df,p=14):
    h,l,c=df['high'],df['low'],df['close']
    pdm=h.diff().clip(lower=0).where(h.diff()>l.diff(),0)
    ndm=(-l.diff()).clip(lower=0).where(l.diff()>h.diff(),0)
    tr=(h-l).abs().combine((h-c.shift(1)).abs(),max).combine((l-c.shift(1)).abs(),max)
    a=tr.ewm(alpha=1/p,adjust=False).mean().replace(0,np.nan)
    pdi=100*pdm.ewm(alpha=1/p,adjust=False).mean()/a
    ndi=100*ndm.ewm(alpha=1/p,adjust=False).mean()/a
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
    df['ema20']=c.ewm(span=20,adjust=False).mean(); df['ema50']=c.ewm(span=50,adjust=False).mean()
    df['ema_cross']=df['ema20']/df['ema50'].replace(0,np.nan)-1
    df['price_vs_ema50']=c/df['ema50'].replace(0,np.nan)-1
    df['ret_40']=c/c.shift(40)-1; df['ret_80']=c/c.shift(80)-1
    df['target']=np.where(c.shift(-HORIZON)/c-1>0,1,-1).astype(int)
    return df, HORIZON

def run(pairs, label):
    gs=pd.Timestamp('2024-10-01'); ge=pd.Timestamp('2026-06-16 23:55')
    all_data_raw={}; HORIZON=None
    for p in pairs:
        df=load_pair(p,gs,ge)
        if df is not None and len(df)>=10000:
            df15=resample_15min(df); fdf,hz=features(df15,48)
            if HORIZON is None: HORIZON=hz
            all_data_raw[p]=fdf
    if len(all_data_raw)==0: return None

    ct=all_data_raw[pairs[0]].index
    for df in all_data_raw.values(): ct=ct.intersection(df.index)
    rows=[]
    for p,df in all_data_raw.items():
        df=df.reindex(ct); df[PRICE_COLS]=df[PRICE_COLS].ffill(limit=3)
        df=df.dropna(subset=PRICE_COLS); df['pair']=p; rows.append(df)
    stacked=pd.concat(rows,ignore_index=False).reset_index().rename(columns={'index':'time'})
    excl=set(PRICE_COLS+['time','pair','target','ema20','ema50','atr_14','atr_pct'])
    fcols=[c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]

    pair_median_atr={}
    for p in pairs:
        pdf=stacked[stacked['pair']==p]
        pdf_2024=pdf[pdf['time']<pd.Timestamp('2026-01-01')]
        pair_median_atr[p]=pdf_2024['atr_pct'].median() if len(pdf_2024)>0 else 0.003

    ts=pd.Timestamp('2026-01-01'); te=pd.Timestamp('2026-06-16 23:55')
    days=pd.date_range(ts,te,freq='D')
    pair_dfs={p:stacked[stacked['pair']==p].sort_values('time').reset_index(drop=True) for p in pairs}
    pair_closes={p:pair_dfs[p]['close'].values for p in pairs}
    pair_times={p:pair_dfs[p]['time'].values.astype(np.int64) for p in pairs}

    model=None; last_tr=-999; trades=[]; eq=1.0; peak=1.0

    print(f'  [{label}] Запуск...', flush=True)
    for i, day in enumerate(days):
        if i%30==0:
            print(f'  [{label}] День {i+1}/{len(days)} | EQ: ${eq*20000:,.0f}', flush=True)
        if model is None or (i-last_tr)>=RETRAIN_FREQ_DAYS:
            tr_end=day-pd.Timedelta(days=1); tr_start=pd.Timestamp('2024-10-01')
            mask=(stacked['time']>=tr_start)&(stacked['time']<=tr_end)
            tdf=stacked.loc[mask].dropna(subset=fcols+['target'])
            if len(tdf)>=MIN_TRAIN_ROWS:
                if len(tdf)>100000: tdf=tdf.sample(100000,random_state=i)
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
            dd_level=(peak-eq)/peak
            ps=1.0/TOP_K
            if dd_level>0.50: ps*=0.5
            
            for _,row in sel.iterrows():
                d_=1 if row['prediction']>0 else -1
                ep=row['close']; et=pd.Timestamp(row['time']); p=row['pair']
                atr_pct=row.get('atr_pct',SL_BASE)
                median_atr=pair_median_atr.get(p,0.003)
                ratio=atr_pct/max(median_atr,0.001)
                sl_adaptive=np.clip(SL_BASE*ratio,SL_CLAMP_MIN,SL_CLAMP_MAX)
                trail_levels=[0.025,0.03,0.04,0.05]
                
                idx=np.searchsorted(pair_times[p],et.value); fp=pair_closes[p][idx+1:]
                if len(fp)<5: continue
                ent=ep*(1+d_*SLIPPAGE); max_pnl=0.0; raw=0.0; reason='end'
                for pv in fp:
                    pnl=(pv/ent-1) if d_==1 else (ent/pv-1)
                    max_pnl=max(max_pnl,pnl)
                    if max_pnl<trail_levels[0] and pnl<=-sl_adaptive:
                        raw=-sl_adaptive-2*COMMISSION-2*SLIPPAGE; reason='sl'; break
                    for ti in range(len(trail_levels)-1,-1,-1):
                        if max_pnl>=trail_levels[ti] and pnl<trail_levels[ti]:
                            raw=trail_levels[ti]-2*COMMISSION-2*SLIPPAGE; reason=f'trail_{int(trail_levels[ti]*1000)}'; break
                    if reason!='end': break
                else: raw=max_pnl-2*COMMISSION-2*SLIPPAGE
                
                fpnl=raw*LEVERAGE*ps; batch+=fpnl
                trades.append({'date':day,'pair':p,'direction':d_,'final_pnl':fpnl,'is_win':fpnl>0,'sl_adaptive':sl_adaptive,'exit_reason':reason,'confidence':float(row['confidence'])})
            if batch!=0.0: eq=sig_eq*(1+batch); peak=max(peak,eq)

    tdf=pd.DataFrame(trades)
    if len(tdf)==0: return None
    tdf['month']=tdf['date'].dt.to_period('M')
    INITIAL=20000.0

    eq_arr=[1.0]
    for _,t in tdf.iterrows(): eq_arr.append(eq_arr[-1]*(1+t['final_pnl']))
    eq_arr=np.array(eq_arr); peak_arr=np.maximum.accumulate(eq_arr); dd_arr=(peak_arr-eq_arr)/peak_arr
    
    print(f'\n  {label}:')
    print(f'  {"Месяц":<10} {"Доход%":>10} {"Сделок":>7} {"Win%":>6} {"Сред.%":>8} {"Капитал $":>12}')
    print(f'  {"-"*55}')
    eq_m=1.0
    for mo,grp in tdf.groupby('month'):
        ms=eq_m; win=grp[grp['is_win']]; nd=grp['date'].nunique()
        for _,t in grp.iterrows(): eq_m*=(1+t['final_pnl'])
        ret=(eq_m/ms-1)*100; wr_=len(win)/len(grp)*100; tpd_=len(grp)/max(nd,1)
        apnl=grp['final_pnl'].mean()*100; s='+' if ret>=0 else ''
        print(f'  {str(mo):<10} {s}{ret:>9.2f}% {len(grp):>7} {wr_:>5.1f}% {apnl:>+7.4f}% ${eq_m*INITIAL:>10,.0f}')
    
    tr_=(eq_arr[-1]-1)*100; max_dd=np.max(dd_arr)*100
    pm=sum(1 for mo,grp in tdf.groupby('month') if grp['final_pnl'].sum()>0)
    nm_=sum(1 for mo,grp in tdf.groupby('month') if grp['final_pnl'].sum()<=0)
    print(f'  {"-"*55}')
    print(f'  ИТОГО: {tr_:+>9.2f}% | DD={max_dd:.1f}% | {pm}/{pm+nm_} мес | ${eq_arr[-1]*INITIAL:,.0f}')
    
    # Pair analysis
    print(f'\n  Пары:')
    pair_stats = tdf.groupby('pair').agg(t=('final_pnl','count'),w=('is_win','mean'),p=('final_pnl','sum'))
    pair_stats['w']*=100; pair_stats['p']*=100
    for p,row in pair_stats.sort_values('p',ascending=False).iterrows():
        s='+' if row['p']>=0 else ''
        print(f'    {p:10s}: {int(row["t"]):>4} сделок | WR={row["w"]:>4.1f}% | PnL={s}{row["p"]:>+7.2f}%')

# ===== TESTS =====
# 1) NO TRX (best so far)
print('='*70)
run([p for p in all_pairs if p != 'trxusdt'], 'NO TRX')

# 2) Remove all losing pairs (top-5 worst)
bad_pairs = {'trxusdt', 'btcusdt', 'ltcusdt', 'arbusdt', 'linkusdt'}
print('\n'+'='*70)
run([p for p in all_pairs if p not in bad_pairs], 'NO TRX+BTC+LTC+ARB+LINK')

# 3) Only top-8 profitable pairs
good_pairs = ['aptusdt', 'icpusdt', 'avaxusdt', 'dogeusdt', 'opusdt', 'bnbusdt', 'atomusdt', 'uniusdt']
print('\n'+'='*70)
run(good_pairs, 'TOP-8 PAIRS ONLY')

# 4) NO TRX + SL=1.8% clamp 1.5-2.8% (re-test to confirm no improvement)
print('\n'+'='*70)
SL_BASE=0.018; SL_CLAMP_MIN=0.015; SL_CLAMP_MAX=0.028
run([p for p in all_pairs if p != 'trxusdt'], 'NO TRX + SL=1.8%')
SL_BASE=0.015; SL_CLAMP_MIN=0.013; SL_CLAMP_MAX=0.025  # reset
