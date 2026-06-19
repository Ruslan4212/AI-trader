#!/usr/bin/env python3
"""Diagnostic: why does 52.6% model accuracy translate to 44% WR in backtest?"""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
HORIZON = 12; TOP_K = 3; SIGNAL_FREQ_HOURS = 2
COMMISSION = 0.0004; SLIPPAGE = 0.0004; ADX_PERIOD = 14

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
    for w in[12,24,48]:
        rm=df[f'ret_{w}'].rolling(96).mean(); rs=df[f'ret_{w}'].rolling(96).std()
        df[f'zret_{w}']=(df[f'ret_{w}']-rm)/rs.replace(0,np.nan)
    df['price_pos']=(c-l.rolling(48).min())/(h.rolling(48).max()-l.rolling(48).min()).replace(0,np.nan)
    vm=v.rolling(48).mean(); vs2=v.rolling(48).std(); df['vol_z']=(v-vm)/vs2.replace(0,np.nan)
    df['target']=np.where(c.shift(-HORIZON)/c-1>0,1,-1).astype(int)
    return df

# Build data
gs=pd.Timestamp('2024-10-01'); ge=pd.Timestamp('2026-06-16 23:55')
all_data={}
for p in pairs:
    df=load_pair(p,gs,ge)
    if df is not None: all_data[p]=features(df)

ct=all_data[pairs[0]].index
for df in all_data.values(): ct=ct.intersection(df.index)

rows=[]
for p,df in all_data.items():
    df=df.reindex(ct); df[PRICE_COLS]=df[PRICE_COLS].ffill(limit=3)
    df=df.dropna(subset=PRICE_COLS); df['pair']=p; rows.append(df)

stacked=pd.concat(rows,ignore_index=False).reset_index().rename(columns={'index':'time'})
excl=set(PRICE_COLS+['time','pair','target'])
fcols=[c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]
print(f'Data: {len(stacked):,} rows')

# Train on 2024-10 to 2025-12, test on 2026-01
tr_mask=(stacked['time']>=pd.Timestamp('2024-10-01'))&(stacked['time']<=pd.Timestamp('2025-12-31'))
te_mask=(stacked['time']>=pd.Timestamp('2026-01-01'))&(stacked['time']<=pd.Timestamp('2026-01-31'))
train_df=stacked[tr_mask].dropna(subset=fcols+['target']).sample(100000,random_state=42)
test_df=stacked[te_mask].dropna(subset=fcols+['target'])
print(f'Train: {len(train_df):,}, Test: {len(test_df):,}')

model=LogisticRegression(max_iter=1000,C=0.5,class_weight='balanced',random_state=42,n_jobs=4)
model.fit(train_df[fcols].fillna(0).values,train_df['target'].astype(int).values)

# Overall accuracy
test_df=test_df.copy()
proba=model.predict_proba(test_df[fcols].fillna(0).values)
idx_1=list(model.classes_).index(1) if 1 in model.classes_ else 1
preds=model.classes_[np.argmax(proba,axis=1)]
test_df['prediction']=preds
test_df['confidence']=np.abs(proba[:,idx_1]-0.5)*2
test_df['proba_up']=proba[:,idx_1]

overall_acc=(test_df['prediction']==test_df['target']).mean()
print(f'\nOverall accuracy: {overall_acc:.4f}')

# Accuracy by confidence decile
test_df['conf_decile']=pd.qcut(test_df['confidence'],10,labels=False,duplicates='drop')
if test_df['conf_decile'].nunique()<10:
    test_df['conf_decile']=pd.cut(test_df['confidence'],bins=10,labels=False)
print(f'\nAccuracy by confidence decile:')
for d in sorted(test_df['conf_decile'].unique()):
    mask=test_df['conf_decile']==d
    acc=((test_df.loc[mask,'prediction']==test_df.loc[mask,'target']).mean())
    print(f'  Decile {d}: acc={acc:.4f}  n={mask.sum():>7,d}  mean_conf={test_df.loc[mask,"confidence"].mean():.4f}')

# Now simulate exactly what the strategy does: for each 2h window, pick TOP_K by confidence
print(f'\nStrategy emulation (TOP_K=3, no ADX filter):')
test_df['window']=test_df['time'].dt.floor(f'{SIGNAL_FREQ_HOURS}h')
window_accs=[]
for w,grp in test_df.groupby('window'):
    if len(grp)<len(pairs): continue
    sel=grp.sort_values('confidence',ascending=False).head(TOP_K)
    acc=((sel['prediction']==sel['target']).mean())
    window_accs.append(acc)
print(f'  Average WR on TOP_K=3: {np.mean(window_accs)*100:.2f}%')

# With ADX>20 filter
adx_thresh=20
test_adx=test_df[test_df['adx']>adx_thresh].copy()
print(f'\nWith ADX>{adx_thresh} filter:')
window_accs_adx=[]
for w,grp in test_adx.groupby('window'):
    if len(grp)==0: continue
    sel=grp.sort_values('confidence',ascending=False).head(TOP_K)
    acc=((sel['prediction']==sel['target']).mean())
    window_accs_adx.append(acc)
print(f'  N windows: {len(window_accs_adx)}')
print(f'  Average WR on TOP_K=3: {np.mean(window_accs_adx)*100:.2f}%')
print(f'  Model accuracy on ADX>{adx_thresh} subset: {(test_adx["prediction"]==test_adx["target"]).mean():.4f}')

# Also check: what if we trade EVERY prediction (no TOP_K)?
print(f'\nTrade ALL predictions (every pair, every 2h):')
all_preds=test_df.groupby('window').apply(lambda g: (g['prediction']==g['target']).mean())
avg_all = all_preds.mean()
print(f'  Average WR: {avg_all*100:.2f}%')

# Check bias: does model predict more longs or shorts?
print(f'\nModel bias:')
print(f'  Predictions: long={(test_df["prediction"]==1).mean():.2%}  short={(test_df["prediction"]==-1).mean():.2%}')
print(f'  Actual:     long={(test_df["target"]==1).mean():.2%}  short={(test_df["target"]==-1).mean():.2%}')

# For the TOP_K selected trades, what's the long/short distribution?
print(f'\nTOP_K=3 selection bias:')
sel_trades=[]
for w,grp in test_df.groupby('window'):
    if len(grp)<len(pairs): continue
    sel=grp.sort_values('confidence',ascending=False).head(TOP_K)
    sel_trades.append(sel)
sel_df=pd.concat(sel_trades)
print(f'  Longs: {(sel_df["prediction"]==1).mean():.2%}  Shorts: {(sel_df["prediction"]==-1).mean():.2%}')
print(f'  WR on longs: {((sel_df["prediction"]==sel_df["target"]) & (sel_df["prediction"]==1)).sum() / max((sel_df["prediction"]==1).sum(),1):.4f}')
print(f'  WR on shorts: {((sel_df["prediction"]==sel_df["target"]) & (sel_df["prediction"]==-1)).sum() / max((sel_df["prediction"]==-1).sum(),1):.4f}')

# Now the key test: simulate actual TP/SL for TOP_K=3 trades
print(f'\n=== ACTUAL TP/SL simulation on TOP_K=3 trades (TP=1.5%/SL=1.5%) ===')
# Need close prices per pair - get them from the original data
pair_closes={}
for p in pairs:
    mask=stacked['pair']==p
    pair_closes[p]=stacked.loc[mask].sort_values('time')[['time','close']].set_index('time')

tp=0.015; sl=0.015; trail=0.015; comm=0.0004; slip=0.0004

def sim_trade(entry, direction, future):
    ent=entry*(1+direction*slip); locked=False; peak=0.0
    for p in future:
        pnl=(p/ent-1) if direction==1 else (ent/p-1)
        peak=max(peak,pnl)
        if not locked and peak>=trail: locked=True
        if locked and pnl<trail: return trail-2*comm-2*slip, 'trailing'
        if pnl>=tp: return tp-2*comm-2*slip, 'tp'
        if not locked and pnl<=-sl: return -sl-2*comm-2*slip, 'sl'
    return 0.0, 'timeout'

tp_pnl_values=[]
for _,row in sel_df.iterrows():
    p=row['pair']; d=1 if row['prediction']>0 else -1
    t=row['time']; ep=row['close']
    pc=pair_closes[p]
    # Find position in close array
    idx=pc.index.get_indexer([t],method='nearest')[0]
    if idx<0 or idx+2>=len(pc): continue
    future=pc.iloc[idx+1:idx+1+HORIZON*2]['close'].values
    if len(future)<5: continue
    pnl,reason=sim_trade(ep,d,future)
    tp_pnl_values.append({'pnl':pnl,'reason':reason,'pair':p,'direction':d,'pred_correct':row['prediction']==row['target']})
    if len(tp_pnl_values)>=1000: break  # sample

pdf=pd.DataFrame(tp_pnl_values)
wr_tp=(pdf['pnl']>0).mean()
avg_pnl=pdf['pnl'].mean()
print(f'  WR (profitable trades): {wr_tp:.4f} ({sum(pdf["pnl"]>0)}/{len(pdf)})')
print(f'  Avg PnL: {avg_pnl*100:.4f}%')
print(f'  Exit: TP={(pdf["reason"]=="tp").mean():.1%}  SL={(pdf["reason"]=="sl").mean():.1%}  Tr={(pdf["reason"]=="trailing").mean():.1%}  To={(pdf["reason"]=="timeout").mean():.1%}')
print(f'  Pred correct WHEN trade wins: {(pdf.loc[pdf["pnl"]>0,"pred_correct"].mean()):.1%}')
print(f'  Pred correct WHEN trade loses: {(pdf.loc[pdf["pnl"]<=0,"pred_correct"].mean()):.1%}')
# Expected value per trade
print(f'  Expected value of TOP_K=3: {avg_pnl*100:.4f}% per trade, ${avg_pnl:.6f} per $1')
# With position sizing and leverage
print(f'  With ps=1/3 and lev=1.2: {avg_pnl*100 * (1/3) * 1.2:.4f}% per trade (est)')
print(f'  Trades/day: ~{len(sel_df)/31:.1f} (Jan 2026)')

# Also check: what % of direction-correct trades actually hit TP?
print(f'\nDetailed breakdown:')
corr=pdf[pdf['pred_correct']]
wrong=pdf[~pdf['pred_correct']]
print(f'  Direction correct ({len(corr)}): TP={(corr["reason"]=="tp").mean():.1%}  SL={(corr["reason"]=="sl").mean():.1%}  AvgPnl={corr["pnl"].mean()*100:.4f}%')
print(f'  Direction wrong ({len(wrong)}): TP={(wrong["reason"]=="tp").mean():.1%}  SL={(wrong["reason"]=="sl").mean():.1%}  AvgPnl={wrong["pnl"].mean()*100:.4f}%')
