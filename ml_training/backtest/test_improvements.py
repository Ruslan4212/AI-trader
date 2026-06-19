#!/usr/bin/env python3
"""Тестирование улучшений: удаление TRX, увеличение SL, комбинация."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
TOP_K = 1; SIGNAL_FREQ_HOURS = 2; RETRAIN_FREQ_DAYS = 30; MIN_TRAIN_ROWS = 10000
COMMISSION = 0.0004; SLIPPAGE = 0.0004; LEVERAGE = 1.0; ADX_PERIOD = 14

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

def get_adaptive_sl(sl_base, clamp_min, clamp_max, atr_pct, median_atr):
    ratio = atr_pct / max(median_atr, 0.001)
    return np.clip(sl_base * ratio, clamp_min, clamp_max)

def run_backtest(pairs, sl_base, sl_clamp_min, sl_clamp_max, label):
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

    model=None; last_tr=-999; trades_tmp=[]; eq=1.0; peak=1.0

    for i, day in enumerate(days):
        if i%30==0:
            dd_pct=(peak-eq)/peak*100
            print(f'  [{label}] День {i+1}/{len(days)} | EQ: ${eq*20000:,.0f} | DD: {dd_pct:.1f}%', flush=True)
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
                atr_pct=row.get('atr_pct',sl_base)
                median_atr=pair_median_atr.get(p,0.003)
                sl_adaptive=get_adaptive_sl(sl_base,sl_clamp_min,sl_clamp_max,atr_pct,median_atr)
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
                else:
                    raw=max_pnl-2*COMMISSION-2*SLIPPAGE
                
                fpnl=raw*LEVERAGE*ps; batch+=fpnl
                trades_tmp.append(fpnl)
            
            if batch!=0.0:
                eq=sig_eq*(1+batch); peak=max(peak,eq)
    
    # Calculate results
    eq_arr=[1.0]
    for fpnl in trades_tmp: eq_arr.append(eq_arr[-1]*(1+fpnl))
    eq_arr=np.array(eq_arr); peak_arr=np.maximum.accumulate(eq_arr)
    dd_arr=(peak_arr-eq_arr)/peak_arr; max_dd=np.max(dd_arr)
    
    return {
        'label': label,
        'total_return': (eq_arr[-1]-1)*100,
        'final_equity': eq_arr[-1]*20000,
        'max_dd': max_dd*100,
        'num_trades': len(trades_tmp),
    }

# ===== TEST CONFIGURATIONS =====
configs = [
    # (pairs, sl_base, clamp_min, clamp_max, label)
    (all_pairs, 0.015, 0.013, 0.025, 'BASELINE (SL 1.5%, 1.3-2.5%)'),
    ([p for p in all_pairs if p != 'trxusdt'], 0.015, 0.013, 0.025, 'NO TRX (SL 1.5%, 1.3-2.5%)'),
    (all_pairs, 0.018, 0.015, 0.028, 'SL=1.8% (1.5-2.8%)'),
    ([p for p in all_pairs if p != 'trxusdt'], 0.018, 0.015, 0.028, 'NO TRX + SL=1.8%'),
]

results = []
for pairs, sl_base, clamp_min, clamp_max, label in configs:
    print(f'\n{"="*60}')
    print(f'  ТЕСТ: {label}')
    print(f'  Пар: {len(pairs)}', flush=True)
    print(f'  SL: база={sl_base*100:.1f}%, диапазон={clamp_min*100:.1f}-{clamp_max*100:.1f}%')
    print(f'{"="*60}')
    res = run_backtest(pairs, sl_base, clamp_min, clamp_max, label)
    if res:
        results.append(res)
        print(f'\n  >>> {label}: {res["total_return"]:+.2f}% | DD={res["max_dd"]:.1f}% | {res["num_trades"]} сделок | ${res["final_equity"]:,.0f}')

print(f'\n\n{"="*80}')
print(f'  СВОДКА РЕЗУЛЬТАТОВ')
print(f'{"="*80}')
print(f'{"Конфигурация":<35s} {"Доход":>12s} {"DD":>8s} {"Сделок":>8s} {"Капитал":>14s}')
print(f'{"-"*80}')
for r in results:
    s = '+' if r['total_return'] >= 0 else ''
    print(f'{r["label"]:<35s} {s}{r["total_return"]:>10.2f}% {r["max_dd"]:>7.1f}% {r["num_trades"]:>7} ${r["final_equity"]:>12,.0f}')
