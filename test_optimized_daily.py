#!/usr/bin/env python3
"""Optimized ML Strategy — ALL symbols D1, SL=3×ATR, RR=1.5, no trail."""
import sys, warnings
from pathlib import Path
from datetime import date
from collections import defaultdict
from typing import List, Tuple
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

BASE = Path(__file__).parent
DATA_DIR = BASE / 'backend' / 'data' / 'moex'
FX_DIR = Path('/home/rus/fx_data')
sys.path.insert(0, str(BASE))
from backend.app.ml.train_smc_poi import find_swing_levels, COMMISSION_PCT, SLIPPAGE_PCT

RISK_PCT = 0.015; MAX_LEVERAGE = 5
INITIAL_CAPITAL = 20_000.0
START_DATE = date(2024, 1, 1)
END_DATE = date.today()
MIN_TRADES = 30

FEATURES = ['stoch_k','stoch_d','rsi','ma_dist_20','ma_dist_50','atr_ratio','vol_ratio_5',
    'candle_body','candle_upper','candle_lower','price_position_20',
    'swing_high_dist','swing_low_dist','is_swing_high','is_swing_low',
    'hh_break','ll_break','hour','ret_5','ret_10']
SK=14; SD=3; SS=3; RS=14; EM=20; EM2=50; AP=14; RR=1.5; SO=20; OB=80
ATR_MULT = 3.0  # SL = ATR_MULT × ATR

def load_resample_daily(path: Path, min_bars=200) -> dict:
    """Load parquet and resample to D1, return dict symbol->df."""
    result = {}
    files = sorted(path.glob('*.parquet'))
    # If data dir has stock files without timeframe suffix, try both patterns
    for f in files:
        try:
            df = pd.read_parquet(f)
            if 'time' in df.columns: df['time'] = pd.to_datetime(df['time'])
            elif 'timestamp' in df.columns: df['time'] = pd.to_datetime(df['timestamp'])
            else: continue
            df = df.sort_values('time').reset_index(drop=True)
            cols = {c:c for c in ['open','high','low','close','volume'] if c in df.columns}
            if any(k not in cols for k in ['open','high','low','close']): continue
            df = df[['time']+list(cols.keys())]
            if len(df) < 200: continue
            # Resample to D1
            df = df.set_index('time').resample('D').agg({
                'open':'first','high':'max','low':'min','close':'last','volume':'sum',
            }).dropna().reset_index()
            if len(df) < min_bars: continue
            result[f.stem] = df
        except Exception:
            pass
    return result

def compute(df):
    c,h,lv,o,v = (df[c].values.astype(float) for c in ['close','high','low','open','volume'])
    n=len(df); df=df.copy()
    ll=pd.Series(lv).rolling(SK).min().values; hh=pd.Series(h).rolling(SK).max().values
    rng=hh-ll; sr=np.where(rng>0,(c-ll)/rng*100,50.0)
    sk=pd.Series(sr).rolling(SD).mean().values; sd2=pd.Series(sk).rolling(SS).mean().values
    df['stoch_k']=np.nan_to_num(sk,nan=50.0); df['stoch_d']=np.nan_to_num(sd2,nan=50.0)
    delta=c-np.roll(c,1); gn=np.where(delta>0,delta,0); ls=np.where(delta<0,-delta,0)
    ag=pd.Series(gn).ewm(alpha=1/RS).mean().values; al=pd.Series(ls).ewm(alpha=1/RS).mean().values
    df['rsi']=np.nan_to_num(100-100/(1+ag/np.where(al>0,al,np.nan)),nan=50.0)
    df['ema20']=pd.Series(c).ewm(span=EM).mean().values; df['ema50']=pd.Series(c).ewm(span=EM2).mean().values
    df['ma_dist_20']=c/np.where(df['ema20'].values>0,df['ema20'].values,c)-1
    df['ma_dist_50']=c/np.where(df['ema50'].values>0,df['ema50'].values,c)-1
    tr=np.maximum(np.maximum(np.abs(h-lv),np.abs(h-np.roll(c,1))),np.abs(lv-np.roll(c,1)))
    tr[0]=np.nan; df['atr']=pd.Series(tr).rolling(AP).mean().values; df['atr_ratio']=df['atr'].values/np.where(c>0,c,np.nan)
    df['vol_ma5']=pd.Series(v).rolling(5,min_periods=1).mean().values; df['vol_ratio_5']=v/np.where(df['vol_ma5'].values>0,df['vol_ma5'].values,1.0)
    cr=h-lv; crs=np.where(cr>0,cr,np.nan)
    df['candle_body']=np.abs(c-o)/crs; df['candle_upper']=(h-np.maximum(o,c))/crs; df['candle_lower']=(np.minimum(o,c)-lv)/crs
    h20=pd.Series(h).rolling(20,min_periods=1).max().values; l20=pd.Series(lv).rolling(20,min_periods=1).min().values; r20=h20-l20
    df['price_position_20']=np.where(r20>0,(c-l20)/r20,0.5)
    sh,sl=find_swing_levels(h,lv); df['is_swing_high']=sh.astype(float); df['is_swing_low']=sl.astype(float)
    sha=np.where(sh)[0]; sla=np.where(sl)[0]; shd=np.full(n,np.nan); sld=np.full(n,np.nan)
    for i in range(n):
        if len(sha):
            ix=np.searchsorted(sha,i)
            if ix==0: shd[i]=h[sha[0]]-c[i]
            elif ix>=len(sha): shd[i]=h[sha[-1]]-c[i]
            else: d1=h[sha[ix]]-c[i]; d2=h[sha[ix-1]]-c[i]; shd[i]=d1 if abs(d1)<abs(d2) else d2
        if len(sla):
            ix=np.searchsorted(sla,i)
            if ix==0: sld[i]=c[i]-lv[sla[0]]
            elif ix>=len(sla): sld[i]=c[i]-lv[sla[-1]]
            else: d1=c[i]-lv[sla[ix]]; d2=c[i]-lv[sla[ix-1]]; sld[i]=d1 if abs(d1)<abs(d2) else d2
    df['swing_high_dist']=np.nan_to_num(shd/np.where(c>0,c,1),nan=0.0)
    df['swing_low_dist']=np.nan_to_num(sld/np.where(c>0,c,1),nan=0.0)
    df['hh_break']=np.r_[0,(c[1:]>h20[:-1]).astype(float)]; df['ll_break']=np.r_[0,(c[1:]<l20[:-1]).astype(float)]
    if 'time' in df.columns: df['hour']=pd.to_datetime(df['time']).dt.hour.astype(float)
    df['ret_5']=np.r_[np.zeros(min(5,n)),c[5:]/c[:-5]-1] if n>5 else 0
    df['ret_10']=np.r_[np.zeros(min(10,n)),c[10:]/c[:-10]-1] if n>10 else 0
    return df.fillna(0.0)

def signals(df):
    sigs=[]; W=60; n=len(df)
    for i in range(W,n):
        sk=df.iloc[i]['stoch_k']; sd=df.iloc[i]['stoch_d']; skp=df.iloc[i-1]['stoch_d']
        r=df.iloc[i]['rsi']; c=df.iloc[i]['close']; e50=df.iloc[i]['ema50']; atr=df.iloc[i]['atr']
        d=0
        if (skp<sd and sk>=sd and sk<SO*1.2 and c>e50*0.97 and r>35): d=1
        elif (skp>sd and sk<=sd and sk>OB*0.8 and c<e50*1.03 and r<65): d=-1
        if d==0: continue
        sp=max(atr*ATR_MULT/c,0.005)
        sl_=c*(1-sp) if d==1 else c*(1+sp)
        tp_=c*(1+sp*RR) if d==1 else c*(1-sp*RR)
        fm={n:i for i,n in enumerate(FEATURES)}
        ft=np.zeros(len(FEATURES))
        for col in FEATURES:
            if col in df.columns: ft[fm[col]]=float(df.iloc[i][col])
        sigs.append({'idx':i,'time':df.iloc[i]['time'],'direction':d,'sl':sl_,'tp':tp_,'sp':sp,'entry':c,'feat':ft})
    return sigs

def sim(df,sig):
    ei=sig['idx']; d=sig['direction']; sl_=sig['sl']; tp_=sig['tp']; sp=sig['sp']
    if sp<=0: return 0.0
    pm=min(RISK_PCT/sp,MAX_LEVERAGE)
    e=float(df.iloc[ei]['close']); ep=e*(1+SLIPPAGE_PCT) if d==1 else e*(1-SLIPPAGE_PCT)
    ml=min(ei+60,len(df))
    if ei+1>=ml: return 0.0
    ohlc=df[['open','high','low','close']].values; ex=None
    for j in range(ei+1,ml):
        hi,lo=float(ohlc[j][1]),float(ohlc[j][2])
        if d==1:
            if lo<=sl_: ex=sl_; break
            if hi>=tp_: ex=tp_; break
        else:
            if hi>=sl_: ex=sl_; break
            if lo<=tp_: ex=tp_; break
    if ex is None: ex=ohlc[min(ei+1,len(df)-1)][3]
    mv=(ex/ep-1)*d; cp_=pm*(COMMISSION_PCT*2+SLIPPAGE_PCT)
    return mv*pm-cp_

class F:
    def __init__(self):
        self.m=None; self.t=0.5; self.X=[]; self.y=[]
    def add(self,x,o): self.X.append(x.copy()); self.y.append(o)
    @property
    def n(self): return len(self.y)
    def rt(self):
        if len(self.y)<MIN_TRADES: return {'s':'insufficient','n':len(self.y)}
        X=np.array(self.X); y=np.array(self.y); sp=int(len(X)*0.8)
        Xt,Xv,yt,yv=X[:sp],X[sp:],y[:sp],y[sp:]
        try:
            import lightgbm as lgb
            mo=lgb.LGBMClassifier(n_estimators=200,max_depth=5,learning_rate=0.05,min_child_samples=10,subsample=0.8,colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=1.0,class_weight='balanced',random_state=42,verbose=-1,n_jobs=-1)
            mo.fit(Xt,yt)
        except:
            from xgboost import XGBClassifier
            mo=XGBClassifier(n_estimators=200,max_depth=4,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=1.0,eval_metric='logloss',random_state=42,n_jobs=-1)
            mo.fit(Xt,yt)
        bt,bp=0.5,0.0
        if len(Xv)>=5:
            p=mo.predict_proba(Xv)[:,1]
            for t in np.arange(0.35,0.90,0.025):
                pr=(p>=t).astype(int); tp=(pr==1)&(yv==1); fp=(pr==1)&(yv==0); fn=(pr==0)&(yv==1)
                prec=tp.sum()/max(tp.sum()+fp.sum(),1); rec=tp.sum()/max(tp.sum()+fn.sum(),1)
                if prec>=0.50 and rec>=0.03 and (pr==1).sum()>=3 and prec>bp: bp,bt=prec,t
        self.m=mo; self.t=bt
        return {'s':'ok','n':len(y),'th':bt,'vp':bp}
    def pred(self,feat):
        if self.m is None: return True,0.5
        p=self.m.predict_proba(feat.reshape(1,-1))[0,1]
        return bool(p>=self.t),float(p)

def run():
    print('='*66); print('  OPTIMIZED D1 — ALL SYMBOLS, SL=3×ATR, RR=1.5')
    print(f'  Period: {START_DATE} to {END_DATE}'); print('='*66)
    
    print('\n[1] Loading & resampling all data to D1...')
    symbols = {}
    # Crypto from moex dir
    d1 = load_resample_daily(DATA_DIR, 200)
    for sym, df in d1.items():
        if 'USDT' in sym: symbols[f'CR_{sym}'] = df
    # MOEX stocks from moex dir (those without USDT)
    for sym, df in d1.items():
        if 'USDT' not in sym and '_1h' not in sym: symbols[f'ST_{sym}'] = df
    # Also check for stocks with _1h suffix that aren't USDT
    for sym, df in d1.items():
        if '_1h' in sym and 'USDT' not in sym: symbols[f'FX_{sym}'] = df
    # FX from fx_data dir
    if FX_DIR.exists():
        fx = load_resample_daily(FX_DIR, 100)
        for sym, df in fx.items():
            if len(df) >= 200: symbols[f'FX_{sym}'] = df
    
    print(f'  Total symbols: {len(symbols)}')
    sym_types = defaultdict(int)
    for s in symbols:
        sym_types[s[:2]] += 1
    for t, n in sorted(sym_types.items()): print(f'    {t}: {n}')
    
    print('\n[2] Computing signals...')
    all_sigs = []
    for sym, df in symbols.items():
        try:
            df_i = compute(df); sigs = signals(df_i)
            for s in sigs: s['sym']=sym; s['df']=df
            all_sigs.extend(sigs)
        except Exception as e:
            print(f'  Error {sym}: {e}')
    all_sigs.sort(key=lambda x:x['time'])
    st=pd.Timestamp(START_DATE); et=pd.Timestamp(END_DATE)+pd.Timedelta(days=1)
    all_sigs=[s for s in all_sigs if st<=s['time']<=et]
    print(f'  Signals: {len(all_sigs)}')
    if not all_sigs: print('  No signals!'); return
    
    print('\n[3] Walk-forward...')
    daily=defaultdict(list)
    for s in all_sigs: daily[s['time'].date()].append(s)
    days=sorted(daily); print(f'  Days: {len(days)}')
    
    ft=F(); app=[]; unf=[]; eq=INITIAL_CAPITAL; pk=eq; mon=defaultdict(float); trn=[]
    for di,day in enumerate(days):
        sigs=daily[day]
        if di>0 and ft.n>=MIN_TRADES:
            st2=ft.rt()
            if st2['s']=='ok': trn.append(di)
        for sig in sigs:
            pnl=sim(sig['df'],sig); oc=1 if pnl>0 else 0; unf.append({'o':oc})
            ok,pr=ft.pred(sig['feat'])
            if not ok: continue
            pv=eq*pnl; eq+=pv; pk=max(pk,eq)
            app.append({'o':oc,'pv':pv}); mon[f'{day.year}-{day.month:02d}']+=pv
            ft.add(sig['feat'],oc)
        if (di+1)%15==0 or di==0:
            ret=(eq-INITIAL_CAPITAL)/INITIAL_CAPITAL*100; dd=(eq-pk)/pk*100
            print(f'  {day}  Eq:{eq:>8.0f}  Ret:{ret:>+6.2f}%  Trades:{len(app):>4d}  DD:{dd:>5.2f}%  Retr:{len(trn)}',flush=True)
    
    na=len(app); nu=len(unf)
    wa=sum(1 for t in app if t['o']==1); wu=sum(1 for t in unf if t['o']==1)
    wra=wa/max(na,1)*100; wru=wu/max(nu,1)*100
    pk2=INITIAL_CAPITAL; eq2=INITIAL_CAPITAL; mdd=0.0
    for t in app: eq2+=t['pv']; pk2=max(pk2,eq2); mdd=min(mdd,(eq2-pk2)/pk2)
    tr_=(eq-INITIAL_CAPITAL)/INITIAL_CAPITAL*100
    gw=sum(t['pv'] for t in app if t['o']==1) or 0; gl=abs(sum(t['pv'] for t in app if t['o']==0)) or 1
    pf=gw/gl; ap_=sum(t['pv'] for t in app)/max(na,1)
    aw_=gw/max(wa,1); al_=gl/max(na-wa,1)
    ma=max(sum(1 for v in mon.values() if v!=0),1); amp_=sum(mon.values())/max(len(mon),1)/INITIAL_CAPITAL*100
    print(f'''
  {"="*54}
  RESULTS
  {"="*54}
  {"Metric":<22} {"Unfiltered":>12} {"ML-Filtered":>12}
  {"-"*46}
  Trades            {nu:>12d} {na:>12d}
  Win Rate          {wru:>11.1f}% {wra:>11.1f}%
  Wins              {wu:>12d} {wa:>12d}
  Losses            {nu-wu:>12d} {na-wa:>12d}
  Return: {tr_:+.2f}%  Final: {eq:,.0f}  DD: {mdd*100:.2f}%  PF: {pf:.2f}
  Avg: {ap_:+.2f}  Win: {aw_:.2f}  Loss: {al_:.2f}  W/L: {abs(aw_)/max(abs(al_),1):.2f}
  Monthly: {amp_:+.2f}%  T/M: {na/ma:.1f}  ProfMo: {sum(1 for v in mon.values() if v>0)}/{ma}
  Threshold: {ft.t:.3f}
''')
    for mo in sorted(mon): print(f'  {mo}: {mon[mo]:+,.0f} ({mon[mo]/INITIAL_CAPITAL*100:+.2f}%)')

if __name__=='__main__': run()
