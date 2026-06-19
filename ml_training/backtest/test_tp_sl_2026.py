#!/usr/bin/env python3
"""Quick test: stable_daily_v3 with EQUAL TP/SL (1.5%/1.5%) on 2026."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from lightgbm import LGBMRegressor
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
HORIZON = 12; TOP_K = 3; SIGNAL_FREQ_HOURS = 2
TRAIN_WINDOW_DAYS = 90; RETRAIN_FREQ_DAYS = 7; MIN_TRAIN_ROWS = 5000
COMMISSION = 0.0004; SLIPPAGE = 0.0004; MAX_DD_LIMIT = 0.20
CONF_PERCENTILE = 75; ADX_THRESHOLD = 20; ADX_PERIOD = 14

pairs = [f.stem.replace('_5m', '') for f in sorted(DATA_DIR.glob('*_5m.csv')) if f.stem.replace('_5m', '') != 'maticusdt']

def load_pair(pair, s, e):
    df = pd.read_csv(DATA_DIR / f'{pair.lower()}_5m.csv', parse_dates=['time'])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values('time').reset_index(drop=True)
    df = df[(df['time'] >= s) & (df['time'] <= e)].copy()
    return df if len(df) >= 1000 else None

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

def features(df):
    df=df.copy().set_index('time').sort_index()
    c,h,l,v=df['close'],df['high'],df['low'],df['volume']
    for w in[1,3,6,12,24,48,96]: df[f'ret_{w}']=c/c.shift(w)-1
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
    df[f'target_{HORIZON}']=c.shift(-HORIZON)/c-1
    return df

def test_backtest(tp, sl, trail, label):
    def sim(entry, dir_, future):
        ent=entry*(1+dir_*SLIPPAGE); locked=False; peak=0.0; exit_pnl=0.0
        for p in future:
            pnl=(p/ent-1) if dir_==1 else (ent/p-1)
            peak=max(peak,pnl)
            if not locked and peak>=trail: locked=True
            if locked and pnl<trail: return trail-2*COMMISSION-2*SLIPPAGE,'trailing'
            if pnl>=tp: return tp-2*COMMISSION-2*SLIPPAGE,'tp'
            if not locked and pnl<=-sl: return -sl-2*COMMISSION-2*SLIPPAGE,'sl'
            exit_pnl=pnl
        return exit_pnl-2*COMMISSION-2*SLIPPAGE,'timeout'

    def get_ps(dd):
        if dd<0.10: return 1.0/TOP_K
        if dd<0.15: return 0.2
        if dd<MAX_DD_LIMIT: return 0.1
        return 0.0
    def get_lev(conf,wr,dd):
        l_=2.0 if conf>=0.008 else(1.5 if conf>=0.003 else 1.2)
        if wr>0.55: l_*=1.1
        elif wr<0.45: l_*=0.8
        if dd>0.10: l_*=0.6
        return min(max(l_,1.0),2.0)

    gs=pd.Timestamp('2025-10-01'); ge=pd.Timestamp('2026-06-16 23:55')
    all_d={}
    for p in pairs:
        df=load_pair(p,gs,ge)
        if df is not None: all_d[p]=features(df)
    ct=all_d[pairs[0]].index
    for df in all_d.values(): ct=ct.intersection(df.index)
    rows=[]
    for p,df in all_d.items():
        df=df.reindex(ct); df[PRICE_COLS]=df[PRICE_COLS].ffill(limit=3)
        df=df.dropna(subset=PRICE_COLS); df['pair']=p; rows.append(df)
    stacked=pd.concat(rows,ignore_index=False).reset_index().rename(columns={'index':'time'})
    excl=set(PRICE_COLS+['time','pair',f'target_{HORIZON}'])
    fcols=[c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]

    tc=f'target_{HORIZON}'; ts=pd.Timestamp('2026-01-01'); te=pd.Timestamp('2026-06-16 23:55')
    days=pd.date_range(ts,te,freq='D')
    trades=[]; eq=1.0; peak=1.0; mdd=0.0; halted=False; model=None; last_tr=-7; rp=[]

    pdfs={p:stacked[stacked['pair']==p].sort_values('time').reset_index(drop=True) for p in pairs}
    pts={p:pdfs[p]['time'].values for p in pairs}
    pcs={p:pdfs[p]['close'].values for p in pairs}

    for i,day in enumerate(days):
        if halted: continue
        dd=(peak-eq)/peak
        if dd>=MAX_DD_LIMIT: halted=True; continue
        if model is None or (i-last_tr)>=RETRAIN_FREQ_DAYS:
            tr_end=day-pd.Timedelta(days=1); tr_start=tr_end-pd.Timedelta(days=TRAIN_WINDOW_DAYS)
            mask=(stacked['time']>=tr_start)&(stacked['time']<=tr_end)
            tdf=stacked.loc[mask].dropna(subset=fcols+[tc])
            if len(tdf)>=MIN_TRAIN_ROWS:
                model=LGBMRegressor(n_estimators=100,learning_rate=0.05,max_depth=5,num_leaves=32,subsample=0.8,colsample_bytree=0.8,random_state=42,n_jobs=4,verbose=-1)
                model.fit(tdf[fcols].fillna(0).values,tdf[tc].astype(float).values); last_tr=i
        if model is None: continue
        for hour in range(0,24,SIGNAL_FREQ_HOURS):
            if halted: break
            st=day+pd.Timedelta(hours=hour); se=st+pd.Timedelta(hours=SIGNAL_FREQ_HOURS)
            mask=(stacked['time']>=st)&(stacked['time']<se); window=stacked.loc[mask]
            if len(window)<len(pairs): continue
            X=window[fcols].fillna(0).values; preds=model.predict(X)
            window=window.copy(); window['prediction']=preds; window['abs_prediction']=np.abs(preds)
            if 'adx' in window.columns: window=window[window['adx']>ADX_THRESHOLD]
            if len(window)<TOP_K: continue
            rp.extend(preds.tolist())
            if len(rp)>1000: rp=rp[-1000:]
            conf_th=np.percentile(np.abs(rp),CONF_PERCENTILE) if len(rp)>=100 else 0.0
            cand=window[window['abs_prediction']>conf_th]
            if len(cand)<TOP_K: cand=window
            sel=cand.sort_values('abs_prediction',ascending=False).head(TOP_K)
            sig_eq=eq; batch=0.0; ps=get_ps(dd)
            if ps==0.0: continue
            wr_=sum(1 for t in trades[-100:] if t['final_pnl']>0)/max(len(trades[-100:]),1)
            for _,row in sel.iterrows():
                d=1 if row['prediction']>0 else -1; ep=row['close']; et=pd.Timestamp(row['time'])
                conf=row['abs_prediction']; p=row['pair']
                pos=np.searchsorted(pts[p],np.datetime64(et)); fp=pcs[p][pos+1:pos+1+HORIZON*2]
                if len(fp)==0: continue
                lev=get_lev(conf,wr_,dd); raw,reason=sim(ep,d,fp)
                fpnl=raw*lev*ps; batch+=fpnl
                trades.append({'date':day,'time':et,'pair':p,'direction':d,'confidence':conf,'leverage':lev,'raw_pnl':raw,'ps':ps,'final_pnl':fpnl,'exit_reason':reason})
            if batch!=0.0:
                eq=sig_eq*(1+batch); peak=max(peak,eq)
                mdd=max(mdd,(peak-eq)/peak)
                if (peak-eq)/peak>=MAX_DD_LIMIT: halted=True; break

    tdf=pd.DataFrame(trades)
    if len(tdf)==0: return None
    tr_=(eq-1)*100; wr_=len(tdf[tdf['final_pnl']>0])/len(tdf)*100
    tpd_=len(tdf)/max((te-ts).days,1)
    return {'label':label,'return':tr_,'wr':wr_,'trades':len(tdf),'tpd':tpd_,'mdd':mdd*100,'eq':eq,'tp':tp,'sl':sl}

configs = [
    (0.020, 0.020, 0.020, 'TP=2.0% SL=2.0% Tr=2.0%'),
    (0.015, 0.015, 0.015, 'TP=1.5% SL=1.5% Tr=1.5%'),
    (0.012, 0.012, 0.012, 'TP=1.2% SL=1.2% Tr=1.2%'),
    (0.020, 0.020, 0.010, 'TP=2.0% SL=2.0% Tr=1.0%'),
    (0.010, 0.010, 0.010, 'TP=1.0% SL=1.0% Tr=1.0%'),
    (0.020, 0.012, 0.012, 'TP=2.0% SL=1.2% Tr=1.2% (orig)'),
]
results = []
for tp, sl, trail, label in configs:
    print(f'  Testing {label}...', end=' ', flush=True)
    r = test_backtest(tp, sl, trail, label)
    if r:
        results.append(r)
        print(f'Return={r["return"]:+.2f}% WR={r["wr"]:.1f}% DD={r["mdd"]:.1f}% Trades={r["trades"]}')
    else:
        print('No trades')

print(f'\n{"="*90}')
print(f'  COMPARISON: TP/SL configurations on 2026 data')
print(f'{"="*90}')
print(f'{"Configuration":<30} {"Return":>10} {"WR":>8} {"Trades":>8} {"T/d":>6} {"DD":>8}')
print(f'{"-"*70}')
for r in sorted(results, key=lambda x: x['return'], reverse=True):
    print(f'{r["label"]:<30} {r["return"]:>+8.2f}% {r["wr"]:>7.1f}% {r["trades"]:>8} {r["tpd"]:>5.1f} {r["mdd"]:>7.1f}%')
