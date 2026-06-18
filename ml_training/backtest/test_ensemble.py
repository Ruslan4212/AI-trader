#!/usr/bin/env python3
"""
Ensemble Trading System for MOEX (Stocks + Forex)
5 strategies, ensemble vote, risk-based sizing, correct accounting.
"""

import os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

COM = 0.0005
SLIP = 0.001
INIT = 20000.0

def load(name, path):
    if not os.path.exists(path): return None
    df = pd.read_csv(path, parse_dates=["time"])
    df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
    print(f"  {name}: {len(df)} rows ({df['time'].min().date()}–{df['time'].max().date()})")
    return df

# ============================================================
# STRATEGIES
# ============================================================

def strategy_supertrend(df, period=10, multiplier=3, ema_period=200):
    close=df["close"].values; high=df["high"].values; low=df["low"].values
    tr=np.maximum(high[1:]-low[1:],np.maximum(abs(high[1:]-close[:-1]),abs(low[1:]-close[:-1])))
    atr=np.concatenate([[np.nan]*period,pd.Series(tr).rolling(period).mean().values[period-1:]])
    hl2=(high+low)/2; upper=hl2+multiplier*atr; lower=hl2-multiplier*atr
    st=np.zeros(len(close))
    for i in range(1,len(close)):
        if close[i]>upper[i-1]: st[i]=1
        elif close[i]<lower[i-1]: st[i]=-1
        else: st[i]=st[i-1] if i>0 else 1
    ema=pd.Series(close).ewm(span=ema_period,adjust=False).mean().values
    sig=np.zeros(len(close)); lo=(st==1)&(close>ema); sh=(st==-1)&(close<ema)
    for i in range(1,len(close)):
        if lo[i] and not lo[i-1]: sig[i]=1
        elif sh[i] and not sh[i-1]: sig[i]=-1
    return sig

def strategy_momentum(df, roc_p=20, rsi_p=14, roc_t=0.03):
    close=df["close"].values
    roc=np.full(len(close),np.nan)
    for i in range(roc_p,len(close)): roc[i]=close[i]/close[i-roc_p]-1
    delta=np.diff(close)
    g=np.where(delta>0,delta,0); l=np.where(delta<0,-delta,0)
    ag=np.full(len(close),np.nan); al=np.full(len(close),np.nan)
    ag[1:]=pd.Series(g).rolling(rsi_p).mean().values; al[1:]=pd.Series(l).rolling(rsi_p).mean().values
    rsi=np.full(len(close),50.0)
    for i in range(rsi_p+1,len(close)):
        if al[i]>1e-10: rsi[i]=100-100/(1+ag[i]/al[i])
        else: rsi[i]=100
    sig=np.zeros(len(close))
    for i in range(max(roc_p,rsi_p)+1,len(close)):
        ru=roc[i]>roc_t and roc[i]>roc[i-1]; rd=roc[i]<-roc_t and roc[i]<roc[i-1]
        if ru and rsi[i]>50: sig[i]=1
        elif rd and rsi[i]<50: sig[i]=-1
    return sig

def strategy_bb(df, bb_p=20, bb_s=2, sk=14, sd=3):
    close=df["close"].values; high=df["high"].values; low=df["low"].values
    sma=pd.Series(close).rolling(bb_p).mean().values
    std=pd.Series(close).rolling(bb_p).std().values
    upper=sma+bb_s*std; lower=sma-bb_s*std
    stoch=np.full(len(close),np.nan)
    for i in range(sk,len(close)):
        hh=max(high[i-sk+1:i+1]); ll=min(low[i-sk+1:i+1])
        stoch[i]=(close[i]-ll)/(hh-ll)*100 if hh-ll>1e-10 else 50
    stoch_sma=pd.Series(stoch).rolling(sd).mean().values
    sig=np.zeros(len(close))
    for i in range(max(bb_p,sk)+1,len(close)):
        if np.isnan(upper[i]) or np.isnan(lower[i]): continue
        if close[i]<=lower[i] and stoch[i]<20 and stoch[i]>stoch[i-1]: sig[i]=1
        elif close[i]>=upper[i] and stoch[i]>80 and stoch[i]<stoch[i-1]: sig[i]=-1
    return sig

def strategy_donchian(df, per=20, vol_mult=1.5):
    close=df["close"].values; high=df["high"].values; low=df["low"].values
    vol=df["volume"].values if "volume" in df.columns else np.ones(len(close))
    if np.all(vol==0) or np.all(vol==1): vol=np.ones(len(close))
    ud=pd.Series(high).rolling(per).max().values; ld=pd.Series(low).rolling(per).min().values
    vma=pd.Series(vol).rolling(20).mean().values
    sig=np.zeros(len(close))
    for i in range(per+1,len(close)):
        vs=vol[i]>vol_mult*vma[i] if not np.isnan(vma[i]) and vma[i]>0 else True
        if close[i]>ud[i-1] and vs: sig[i]=1
        elif close[i]<ld[i-1] and vs: sig[i]=-1
    return sig

def strategy_atr(df, atr_p=14, mult=3, lb=22):
    close=df["close"].values; high=df["high"].values; low=df["low"].values
    tr=np.maximum(high[1:]-low[1:],np.maximum(abs(high[1:]-close[:-1]),abs(low[1:]-close[:-1])))
    atr=np.concatenate([[np.nan]*atr_p,pd.Series(tr).rolling(atr_p).mean().values[atr_p-1:]])
    mh=pd.Series(high).rolling(lb).max().values; ml=pd.Series(low).rolling(lb).min().values
    ls=mh-mult*atr; ss=ml+mult*atr
    sig=np.zeros(len(close)); il=False; ish=False
    for i in range(max(atr_p,lb)+1,len(close)):
        if np.isnan(atr[i]): continue
        if not il and not ish:
            if close[i]>mh[i-1]: il=True; sig[i]=1
            elif close[i]<ml[i-1]: ish=True; sig[i]=-1
        elif il and close[i]<ls[i]: il=False; sig[i]=-2
        elif ish and close[i]>ss[i]: ish=False; sig[i]=2
    return sig

# ============================================================
# ENSEMBLE
# ============================================================

def ensemble_vote(signals, weights=None):
    n=len(signals[0]); nw=len(signals)
    if weights is None: weights=np.ones(nw)/nw
    out=np.zeros(n)
    for i in range(n):
        v=0.0; a=0
        for si,s in enumerate(signals):
            if s[i]!=0: v+=weights[si]*(1 if s[i]>0 else -1); a+=1
        if a>0 and abs(v)>0.05: out[i]=1 if v>0 else -1
    return out

def compute_sharpe(df, sig, mc=200):
    c=df["close"].values; rets=[]
    for i in range(mc+1,len(sig)-5):
        if sig[i]!=0:
            r=(c[i+5]/c[i]-1)*(1 if sig[i]>0 else -1); rets.append(r)
    if len(rets)<5: return 0.0
    return float(np.mean(rets)/np.std(rets))*np.sqrt(252) if np.std(rets)>1e-10 else 0

def adaptive_weights(df):
    fns=[strategy_supertrend,strategy_momentum,strategy_bb,strategy_donchian,strategy_atr]
    ws=[]
    for fn in fns:
        sig=fn(df); sr=compute_sharpe(df,sig); ws.append(max(sr,0))
    total=sum(ws)
    return np.array(ws)/total if total>0 else np.ones(5)/5

# ============================================================
# BACKTEST - CORRECT ACCOUNTING
# ============================================================

def backtest(assets, label, start, end, risk_pct=0.02):
    results = {}
    for name, df in assets.items():
        m=(df["time"]>=start)&(df["time"]<=end); d=df[m].copy().reset_index(drop=True)
        if len(d)<60: continue
        bk=df[df["time"]<=end].tail(1000)
        if len(bk)<200: bk=df.tail(500)
        w=adaptive_weights(bk)
        sigs=[strategy_supertrend(d),strategy_momentum(d),strategy_bb(d),strategy_donchian(d),strategy_atr(d)]
        sig=ensemble_vote(sigs,w)
        results[name]={"d":d,"sig":sig,"w":w}
    if not results: return None,None
    
    n=len(results); alloc=INIT/n
    
    # Per-asset state
    state={name:{"cash":alloc,"dir":0,"shares":0.0,"ep":0.0,"hp":0,"notional":0.0} for name in results}
    eq=[]; trades=[]
    ml=max(len(r["d"]) for r in results.values())
    
    for i in range(ml):
        tv=0.0
        for name,r in results.items():
            d=r["d"]; s=r["sig"]; st=state[name]
            if i>=len(d): tv+=st["cash"]; continue
            
            price=float(d["close"].iloc[i]); dt=d["time"].iloc[i]
            signal=s[i] if i<len(s) else 0
            
            # --- EXIT ---
            ex=False
            if st["dir"]==1 and (signal==-1 or price<st["ep"]*0.85 or price>st["ep"]*1.35 or st["hp"]>60):
                ex=True
            elif st["dir"]==-1 and (signal==1 or price>st["ep"]*1.15 or price<st["ep"]*0.65 or st["hp"]>60):
                ex=True
            
            if ex and st["dir"]!=0:
                ep=price*(1-SLIP if st["dir"]==1 else 1+SLIP)
                if st["dir"]==1:
                    # Sell shares
                    proceeds=st["shares"]*ep*(1-COM)
                    st["cash"]+=proceeds
                else:
                    # Buy back shares
                    cost=st["shares"]*ep*(1+COM)
                    st["cash"]-=cost
                    # Add back short proceeds that were held aside
                    st["cash"]+=st["notional"]
                if st["cash"]<0: st["cash"]=0
                r_=(st["cash"]/alloc-1)*100
                trades.append({"a":name,"d":dt,"r":round(r_,2)})
                st["dir"]=0; st["shares"]=0.0; st["ep"]=0.0; st["hp"]=0; st["notional"]=0.0
            
            # --- ENTRY ---
            if st["dir"]==0 and signal!=0:
                if st["cash"]<=0: continue
                atr=max(np.std(d["close"].values[max(0,i-20):i+1])*3,price*0.005)
                stop_dist=atr*1.5
                risk_amt=st["cash"]*risk_pct
                notional=risk_amt/(stop_dist/price) if stop_dist>0 else st["cash"]*0.5
                notional=min(notional,st["cash"]*3)
                
                st["dir"]=signal; st["hp"]=0; st["notional"]=notional
                slip=1+SLIP if signal==1 else 1-SLIP
                st["ep"]=price*slip
                comm=notional*COM
                st["shares"]=(notional-comm)/st["ep"]
                
                if signal==1:
                    st["cash"]-=notional  # pay for shares (full notional)
                # Short: cash unchanged, short proceeds held in notional field
            
            # --- MTM ---
            if st["dir"]==1:
                tv+=st["cash"]+st["shares"]*price
            elif st["dir"]==-1:
                cost_to_close=st["shares"]*price
                proceeds=st["notional"]*(1-COM)  # net proceeds from short sale
                tv+=st["cash"]+proceeds-cost_to_close
            else:
                tv+=st["cash"]
            
            st["hp"]+=1
        
        eq.append(tv)
        if tv<=0: break
    
    if not eq: return None,"no trades"
    ret=(eq[-1]/INIT-1)*100
    nd=max((pd.Timestamp(end)-pd.Timestamp(start)).days,1)
    nm=max(nd/30.5,1); mo=ret/nm
    rs=pd.Series(eq).pct_change().dropna()
    sr=float(np.mean(rs)/np.std(rs)*np.sqrt(252)) if np.std(rs)>1e-10 else 0
    pk=np.maximum.accumulate(np.array(eq)); dd=(np.array(eq)-pk)/pk; mdd=float(np.min(dd))*100
    w=sum(1 for t in trades if t["r"]>0); tt=len(trades); wr=w/tt*100 if tt>0 else 0
    return {"per":label,"ret":round(ret,2),"mo":round(mo,2),"sr":round(sr,3),
            "dd":round(mdd,2),"tr":tt,"wr":round(wr,1),"risk":risk_pct},{"eq":eq,"t":trades}

# ============================================================
# MAIN
# ============================================================

def main():
    print("="*100)
    print("  ENSEMBLE TRADING SYSTEM — 5 strategies · risk-based sizing")
    print("="*100)
    
    adef=[("SBER","ml_training/data/daily/SBER_daily.csv"),
          ("GAZP","ml_training/data/daily/GAZP_daily.csv"),
          ("LKOH","ml_training/data/daily/LKOH_daily.csv"),
          ("USDRUB","ml_training/data/fx/USDRUB_daily.csv"),
          ("CNYRUB","ml_training/data/fx/CNYRUB_daily.csv")]
    assets={}
    for n,p in adef:
        df=load(n,p)
        if df is not None: assets[n]=df
    if len(assets)<2: print("Need ≥2"); return
    
    print(f"\n  Portfolio: {', '.join(assets.keys())}\n")
    periods=[("2023-24","2023-01-01","2024-12-31"),
             ("2025","2025-01-01","2025-12-31"),
             ("2026 H1","2026-01-01","2026-06-17")]
    allr=[]
    
    for rp in [0.01,0.02,0.03,0.05,0.075,0.10]:
        print(f"{'='*100}\n  RISK/TRADE: {rp*100:.1f}%\n{'='*100}")
        for pn,st,en in periods:
            r,_=backtest(assets,pn,st,en,rp)
            if r:
                w=" ⚠" if r["dd"]<-80 else ""
                print(f"  {r['per']:<12}  Ret:{r['ret']:>+8.2f}%  Mo:{r['mo']:>+7.2f}%  "
                      f"SR:{r['sr']:>7.3f}  DD:{r['dd']:>7.2f}%  Tr:{r['tr']:>4d}  Win:{r['wr']:>5.1f}%{w}")
                allr.append(r)
    
    print(f"\n{'='*100}\n  RANKING BY MONTHLY RETURN\n{'='*100}")
    allr.sort(key=lambda x:x["mo"],reverse=True)
    h=f"  {'Period':<12} {'Risk':>5} {'Return':>10} {'Monthly':>10} {'Sharpe':>7} {'MaxDD':>9} {'Trades':>7} {'Win%':>7}"
    print(h); print(f"  {'-'*12} {'-'*5} {'-'*10} {'-'*10} {'-'*7} {'-'*9} {'-'*7} {'-'*7}")
    for r in allr[:10]:
        print(f"  {r['per']:<12} {r['risk']*100:>4.0f}% {r['ret']:>+9.2f}% {r['mo']:>+9.2f}% "
              f"{r['sr']:>7.3f} {r['dd']:>8.2f}% {r['tr']:>7d} {r['wr']:>6.1f}%")
    
    print(f"\n  TARGET: +10%/month")
    hit=[r for r in allr if r["mo"]>=10]
    if hit:
        for r in hit: print(f"  ✅ {r['per']} (risk {r['risk']*100:.0f}%) → {r['mo']:+.2f}%/mo (DD: {r['dd']:.1f}%)")
    else:
        best=max(allr,key=lambda x:x["mo"]) if allr else None
        if best:
            print(f"  Best monthly: {best['mo']:+.2f}%/mo")
            for r in allr[:3]:
                if r["mo"]>0:
                    m=10.0/r["mo"]
                    print(f"  {r['per']} (risk {r['risk']*100:.0f}%, {r['mo']:+.2f}%/mo): "
                          f"need {m:.1f}× → DD≈{r['dd']*m:.0f}%")

if __name__=="__main__":
    main()
