#!/usr/bin/env python3
"""Final backtest: LogisticRegression + all data + symmetric TP/SL on 2026."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
HORIZON = 12; TOP_K = 3; SIGNAL_FREQ_HOURS = 2
TRAIN_DAYS = 365  # train on 1 year of data!
RETRAIN_FREQ_DAYS = 30  # retrain less often
MIN_TRAIN_ROWS = 10000
COMMISSION = 0.0004; SLIPPAGE = 0.0004; MAX_DD_LIMIT = 0.20
ADX_THRESHOLD = 20; ADX_PERIOD = 14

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
    # Stationary features
    for w in[12,24,48]:
        rm=df[f'ret_{w}'].rolling(96).mean(); rs=df[f'ret_{w}'].rolling(96).std()
        df[f'zret_{w}']=(df[f'ret_{w}']-rm)/rs.replace(0,np.nan)
    df['price_pos']=(c-l.rolling(48).min())/(h.rolling(48).max()-l.rolling(48).min()).replace(0,np.nan)
    vm=v.rolling(48).mean(); vs2=v.rolling(48).std(); df['vol_z']=(v-vm)/vs2.replace(0,np.nan)
    # Target: direction
    df['target']=np.where(c.shift(-HORIZON)/c-1>0,1,-1).astype(int)
    return df

def sim(entry, dir_, future, tp, sl, trail):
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
    """conf is 0-1 probability from classifier."""
    l_ = 1.5 if conf >= 0.55 else 1.2
    if wr > 0.55: l_ *= 1.1
    elif wr < 0.45: l_ *= 0.8
    if dd > 0.10: l_ *= 0.6
    return min(max(l_, 1.0), 2.0)

# Build the dataset
gs=pd.Timestamp('2024-06-01'); ge=pd.Timestamp('2026-06-16 23:55')
all_data={}
for p in pairs:
    df=load_pair(p,gs,ge)
    if df is not None: all_data[p]=features(df)

ct=all_data[pairs[0]].index
for df in all_data.values(): ct=ct.intersection(df.index)
ct=pd.DatetimeIndex(sorted(ct))

rows=[]
for p,df in all_data.items():
    df=df.reindex(ct); df[PRICE_COLS]=df[PRICE_COLS].ffill(limit=3)
    df=df.dropna(subset=PRICE_COLS); df['pair']=p; rows.append(df)

stacked=pd.concat(rows,ignore_index=False).reset_index().rename(columns={'index':'time'})
excl=set(PRICE_COLS+['time','pair','target'])
fcols=[c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]
print(f'Data: {len(stacked):,} rows, {len(fcols)} features, {stacked["pair"].nunique()} pairs')

# ============================================================
# Full backtest on 2026 with multiple TP/SL configs
# ============================================================
ts=pd.Timestamp('2026-01-01'); te=pd.Timestamp('2026-06-16 23:55')
days=pd.date_range(ts,te,freq='D')
print(f'Backtest: {ts.date()} -> {te.date()} ({len(days)} days)')

TP_SL_CONFIGS = [
    (0.020, 0.012, 0.012, 'TP=2.0% SL=1.2% (orig)'),
    (0.015, 0.015, 0.015, 'TP=1.5% SL=1.5%'),
    (0.012, 0.012, 0.012, 'TP=1.2% SL=1.2%'),
    (0.018, 0.012, 0.012, 'TP=1.8% SL=1.2%'),
    (0.020, 0.015, 0.015, 'TP=2.0% SL=1.5%'),
]

MODEL_CONFIGS = [
    {
        'name': 'LogReg + ALL data',
        'model_type': 'logreg',
        'train_days': 365,
        'retrain_days': 30,
    },
    {
        'name': 'LGBMClassifier + ALL data',
        'model_type': 'lgbmc',
        'train_days': 365,
        'retrain_days': 30,
    },
]

for mc in MODEL_CONFIGS:
    print(f'\n{"="*110}')
    print(f'  MODEL: {mc["name"]}')
    print(f'{"="*110}')
    
    pair_dfs = {p: stacked[stacked['pair']==p].sort_values('time').reset_index(drop=True) for p in pairs}
    pair_times = {p: pair_dfs[p]['time'].values for p in pairs}
    pair_closes = {p: pair_dfs[p]['close'].values for p in pairs}
    
    for tp, sl, trail, tlabel in TP_SL_CONFIGS:
        trades=[]; eq=1.0; peak=1.0; mdd=0.0; halted=False; model=None; last_tr=-999
        
        for i, day in enumerate(days):
            if halted: continue
            dd=(peak-eq)/peak
            if dd>=MAX_DD_LIMIT: halted=True; continue
            
            if model is None or (i-last_tr)>=mc['retrain_days']:
                tr_end=day-pd.Timedelta(days=1)
                tr_start=tr_end-pd.Timedelta(days=mc['train_days'])
                mask=(stacked['time']>=tr_start)&(stacked['time']<=tr_end)
                tdf=stacked.loc[mask].dropna(subset=fcols+['target'])
                if len(tdf)>=MIN_TRAIN_ROWS:
                    if mc['model_type']=='logreg':
                        model=LogisticRegression(max_iter=1000,C=0.5,class_weight='balanced',random_state=42,n_jobs=4)
                    else:
                        model=LGBMClassifier(n_estimators=200,learning_rate=0.05,max_depth=4,num_leaves=16,subsample=0.8,colsample_bytree=0.8,reg_alpha=0.3,reg_lambda=0.3,class_weight='balanced',random_state=42,n_jobs=4,verbose=-1)
                    model.fit(tdf[fcols].fillna(0).values,tdf['target'].astype(int).values)
                    last_tr=i
            if model is None: continue
            
            for hour in range(0,24,SIGNAL_FREQ_HOURS):
                if halted: break
                st=day+pd.Timedelta(hours=hour); se=st+pd.Timedelta(hours=SIGNAL_FREQ_HOURS)
                mask=(stacked['time']>=st)&(stacked['time']<se); window=stacked.loc[mask]
                if len(window)<len(pairs): continue
                
                X=window[fcols].fillna(0).values
                if hasattr(model,'predict_proba'):
                    proba=model.predict_proba(X)
                    if len(model.classes_)==2:
                        idx_1=list(model.classes_).index(1) if 1 in model.classes_ else 1
                        preds=model.classes_[np.argmax(proba,axis=1)]
                        confs=proba[:,idx_1]
                        conf_metric=np.abs(confs-0.5)*2  # 0-1 scale
                    else:
                        preds=model.predict(X)
                        conf_metric=np.max(proba,axis=1)
                else:
                    preds=model.predict(X)
                    conf_metric=np.abs(preds.astype(float))
                
                window=window.copy()
                window['prediction']=preds
                window['confidence']=conf_metric
                
                if 'adx' in window.columns: window=window[window['adx']>ADX_THRESHOLD]
                if len(window)<TOP_K: continue
                
                # Select top-K by confidence
                sel=window.sort_values('confidence',ascending=False).head(TOP_K)
                sig_eq=eq; batch=0.0; ps=get_ps(dd)
                if ps==0.0: continue
                wr_=sum(1 for t in trades[-100:] if t['final_pnl']>0)/max(len(trades[-100:]),1)
                
                for _,row in sel.iterrows():
                    d_=1 if row['prediction']>0 else -1
                    ep=row['close']; et=pd.Timestamp(row['time']); conf_v=float(row['confidence']); p=row['pair']
                    pos=np.searchsorted(pair_times[p],np.datetime64(et))
                    fp=pair_closes[p][pos+1:pos+1+HORIZON*2]
                    if len(fp)==0: continue
                    lev=get_lev(conf_v,wr_,dd); raw,reason=sim(ep,d_,fp,tp,sl,trail)
                    fpnl=raw*lev*ps; batch+=fpnl
                    trades.append({'date':day,'time':et,'pair':p,'direction':d_,'confidence':conf_v,'leverage':lev,'raw_pnl':raw,'ps':ps,'final_pnl':fpnl,'exit_reason':reason})
                if batch!=0.0:
                    eq=sig_eq*(1+batch); peak=max(peak,eq)
                    mdd=max(mdd,(peak-eq)/peak)
                    if (peak-eq)/peak>=MAX_DD_LIMIT: halted=True; break
        
        tdf=pd.DataFrame(trades)
        if len(tdf)==0:
            print(f'  {mc["name"]:28s} | {tlabel:22s} | No trades')
            continue
        
        tr_=(eq-1)*100; wr_=len(tdf[tdf['final_pnl']>0])/len(tdf)*100
        tpd_=len(tdf)/max((te-ts).days,1)
        tw_=len(tdf[tdf['final_pnl']>0]); tl_=len(tdf)-tw_
        avg_pnl=tdf['final_pnl'].mean()*100; avg_lev=tdf['leverage'].mean()
        tp_=len(tdf[tdf['exit_reason']=='tp'])/len(tdf)*100
        sl_=len(tdf[tdf['exit_reason']=='sl'])/len(tdf)*100
        trlr_=len(tdf[tdf['exit_reason']=='trailing'])/len(tdf)*100
        to_=len(tdf[tdf['exit_reason']=='timeout'])/len(tdf)*100
        print(f'  {mc["name"]:28s} | {tlabel:22s} | Ret: {tr_:>+7.2f}% | WR: {wr_:>5.1f}% | DD: {mdd*100:>5.1f}% | Tr: {len(tdf):>5} | {tpd_:>4.1f}/d | AvgPnl: {avg_pnl:>+7.4f}% | TP:{tp_:>4.0f}% SL:{sl_:>4.0f}% Tr:{trlr_:>4.0f}% To:{to_:>4.0f}%')
        
        # Monthly breakdown for best configs
        if tr_ > -5 and wr_ > 45:
            tdf['month']=tdf['date'].dt.to_period('M')
            print(f'\n    Monthly ({tlabel}):')
            eq_m=1.0
            for mo,grp in tdf.groupby('month'):
                ms=eq_m
                for _,t in grp.iterrows(): eq_m*=(1+t['final_pnl'])
                ret_m=(eq_m/ms-1)*100
                wr_m=len(grp[grp['final_pnl']>0])/len(grp)*100
                s='+' if ret_m>=0 else ''
                print(f'    {str(mo):>8}: {s}{ret_m:>7.2f}%  wr={wr_m:>5.1f}%  trades={len(grp):>5}')
