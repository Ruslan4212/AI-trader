#!/usr/bin/env python3
"""Quick test: SMC POI on 15m/30m crypto data."""
import os, sys, pickle, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import xgboost as xgb
warnings.filterwarnings('ignore')

DATA_DIR = Path('/app/data/moex')
TF = sys.argv[1] if len(sys.argv) > 1 else '15m'
print(f'Testing timeframe: {TF}')

RISK_PCT, MAX_LEVERAGE = 0.025, 5
COMMISSION_PCT, SLIPPAGE_PCT = 0.0005, 0.001
SWING_FILTER_PCT = 0.005
MAX_ENTRIES_PER_LEVEL = 3

FEATURE_NAMES = [
    'ret_1', 'ret_3', 'ret_5', 'ret_10',
    'vol_5', 'vol_10',
    'candle_range_ratio', 'body_ratio', 'upper_wick', 'lower_wick',
    'is_bear',
    'vol_ratio_5', 'vol_ratio_20', 'vol_trend',
    'atr_ratio', 'rsi', 'rsi_slope',
    'price_position_20',
    'hh_break', 'll_break', 'is_swing_high', 'is_swing_low',
    'hour',
]

def find_swing_levels(high, low):
    n, lb = len(high), 3
    sh = np.zeros(n, dtype=bool); sl = np.zeros(n, dtype=bool)
    for i in range(lb, n - lb):
        if high[i] == max(high[i - lb:i + lb + 1]): sh[i] = True
        if low[i] == min(low[i - lb:i + lb + 1]): sl[i] = True
    for arr, vals in [(sh, high), (sl, low)]:
        idxs = np.where(arr)[0]
        if len(idxs) > 1:
            kept = [idxs[0]]
            for idx in idxs[1:]:
                if abs(vals[idx] - vals[kept[-1]]) / max(vals[kept[-1]], 0.001) > SWING_FILTER_PCT:
                    kept.append(idx)
            arr[:] = False; arr[kept] = True
    return sh, sl

def compute_features(df):
    n = len(df); feat = np.zeros((n, len(FEATURE_NAMES)))
    fmap = {n:i for i,n in enumerate(FEATURE_NAMES)}
    c = df['close'].values.astype(float); h = df['high'].values.astype(float)
    l = df['low'].values.astype(float); o = df['open'].values.astype(float); v = df['volume'].values.astype(float)
    def fi(n): return fmap.get(n)
    for name, p in [('ret_1',1),('ret_3',3),('ret_5',5),('ret_10',10)]:
        idx = fi(name)
        if idx is not None and n > p: feat[p:,idx] = c[p:]/c[:-p]-1
    lr = np.zeros(n); lr[1:] = np.log(c[1:]/c[:-1])
    for name, p in [('vol_5',5),('vol_10',10)]:
        idx = fi(name)
        if idx is not None: feat[:,idx] = np.nan_to_num(pd.Series(lr).rolling(p).std().values)
    cr = h-l; crs = np.where(cr>0,cr,np.nan)
    for name, calc in [
        ('candle_range_ratio',lambda:crs/np.where(c>0,c,np.nan)),
        ('body_ratio',lambda:np.abs(c-o)/crs),
        ('upper_wick',lambda:(h-np.maximum(o,c))/crs),
        ('lower_wick',lambda:(np.minimum(o,c)-l)/crs)]:
        idx = fi(name)
        if idx is not None: feat[:,idx] = np.nan_to_num(calc())
    idx=fi('is_bear'); 
    if idx is not None: feat[:,idx]=(c<o).astype(float)
    for name, p in [('vol_ratio_5',5),('vol_ratio_20',20)]:
        idx=fi(name)
        if idx is not None:
            ma=pd.Series(v).rolling(p,min_periods=1).mean().values
            feat[:,idx]=v/np.where(ma>0,ma,np.nan); feat[:,idx]=np.nan_to_num(feat[:,idx],nan=1.0)
    idx=fi('vol_trend')
    if idx is not None:
        v5=pd.Series(v).rolling(5,min_periods=1).mean().values
        v20=pd.Series(v).rolling(20,min_periods=1).mean().values
        feat[:,idx]=v5/np.where(v20>0,v20,np.nan); feat[:,idx]=np.nan_to_num(feat[:,idx],nan=1.0)
    idx=fi('atr_ratio')
    if idx is not None:
        tr=np.maximum(np.maximum(np.abs(h-l),np.abs(h-np.roll(c,1))),np.abs(l-np.roll(c,1)))
        tr[0]=np.nan
        feat[:,idx]=np.nan_to_num(pd.Series(tr).rolling(14,min_periods=1).mean().values/np.where(c>0,c,np.nan))
    idx=fi('rsi')
    if idx is not None:
        delta=c-np.roll(c,1); gain=np.where(delta>0,delta,0); loss=np.where(delta<0,-delta,0)
        ag=pd.Series(gain).ewm(alpha=1/14,adjust=False).mean().values
        al=pd.Series(loss).ewm(alpha=1/14,adjust=False).mean().values
        feat[:,idx]=np.nan_to_num(100-100/(1+ag/np.where(al>0,al,np.nan)),nan=50.0)
    idx=fi('price_position_20')
    if idx is not None:
        h20=pd.Series(h).rolling(20,min_periods=1).max().values
        l20=pd.Series(l).rolling(20,min_periods=1).min().values
        feat[:,idx]=np.where(h20-l20>0,(c-l20)/(h20-l20),0.5)
    swh,swl=find_swing_levels(h,l)
    idx=fi('is_swing_high')
    if idx is not None: feat[:,idx]=swh.astype(float)
    idx=fi('is_swing_low')
    if idx is not None: feat[:,idx]=swl.astype(float)
    idx=fi('hh_break')
    if idx is not None:
        h20=pd.Series(h).rolling(20,min_periods=1).max().values
        feat[1:,idx]=(c[1:]>h20[:-1]).astype(float)
    idx=fi('ll_break')
    if idx is not None:
        l20=pd.Series(l).rolling(20,min_periods=1).min().values
        feat[1:,idx]=(c[1:]<l20[:-1]).astype(float)
    idx=fi('rsi_slope')
    if idx is not None:
        delta=c-np.roll(c,1); gain=np.where(delta>0,delta,0); loss=np.where(delta<0,-delta,0)
        ag=pd.Series(gain).ewm(alpha=1/14,adjust=False).mean().values
        al=pd.Series(loss).ewm(alpha=1/14,adjust=False).mean().values
        rsi=np.nan_to_num(100-100/(1+ag/np.where(al>0,al,np.nan)),nan=50.0)
        rsi_slope=np.zeros(n); rsi_slope[3:]=(rsi[3:]-rsi[:-3])/3
        feat[:,idx]=np.nan_to_num(rsi_slope)
    idx=fi('hour')
    if idx is not None and 'time' in df.columns:
        feat[:,idx]=pd.to_datetime(df['time']).dt.hour.astype(float)
    return np.nan_to_num(feat,nan=0.0,posinf=0.0,neginf=0.0)

def simulate_trade_outcome(df, entry_idx, direction, sl_price, tp_price):
    entry = float(df.iloc[entry_idx]['close'])
    risk_r = abs(entry - sl_price)
    sl_pct = risk_r / entry if entry > 0 else 0.01
    if sl_pct <= 0: return 0.0
    position_mult = min(RISK_PCT / sl_pct, MAX_LEVERAGE)
    entry_price = entry * (1 + SLIPPAGE_PCT) if direction == 1 else entry * (1 - SLIPPAGE_PCT)
    max_lk = min(entry_idx + 100, len(df))
    if entry_idx + 1 >= max_lk: return 0.0
    ohlc = df[['open','high','low','close']].values
    exit_price = None; trail = False; best = entry_price; sl = float(sl_price); rev = 0
    for j in range(entry_idx+1, max_lk):
        high, low, close = ohlc[j][1], ohlc[j][2], ohlc[j][3]
        if direction == 1:
            if high > best: best = high
            if not trail and (best - entry_price) >= 1.5 * risk_r: trail = True; sl = max(sl, entry_price)
            if trail: sl = max(sl, best - 1.5 * risk_r)
            if low <= sl: exit_price = sl; break
            if high >= tp_price: exit_price = tp_price; break
            if not trail:
                if close < entry_price: rev += 1
                else: rev = 0
                if rev >= 2: exit_price = close; break
        else:
            if low < best: best = low
            if not trail and (entry_price - best) >= 1.5 * risk_r: trail = True; sl = min(sl, entry_price)
            if trail: sl = min(sl, best + 1.5 * risk_r)
            if high >= sl: exit_price = sl; break
            if low <= tp_price: exit_price = tp_price; break
            if not trail:
                if close > entry_price: rev += 1
                else: rev = 0
                if rev >= 2: exit_price = close; break
    if exit_price is None: exit_price = ohlc[min(entry_idx+1, len(df)-1)][3]
    move = (exit_price / entry_price - 1) * direction
    cost = position_mult * (COMMISSION_PCT * 2 + SLIPPAGE_PCT)
    return move * position_mult - cost

def find_poi_bars(df):
    n = len(df); ohcl = df[['open','high','low','close']].values
    high = df['high'].values.astype(float); low = df['low'].values.astype(float)
    swh, swl = find_swing_levels(high, low)
    sh_idx = list(np.where(swh)[0]); sl_idx = list(np.where(swl)[0])
    poi_mask = np.zeros(n, dtype=bool); poi_direction = np.zeros(n, dtype=int)
    poi_sl = np.zeros(n); poi_tp = np.zeros(n); active_levels = {}
    for i in range(100, n):
        curr_sl = [x for x in sl_idx if x + 3 < i]
        if curr_sl:
            last_sl = curr_sl[-1]
            for lb in range(1, 11):
                if i - lb < last_sl: break
                if low[i - lb] <= low[last_sl]:
                    sp = low[last_sl]
                    if ohcl[i][3] >= sp and ohcl[i][0] < sp * 1.005:
                        key = (sp, 1)
                        if active_levels.get(key, 0) < MAX_ENTRIES_PER_LEVEL:
                            poi_mask[i] = True; poi_direction[i] = 1
                            sl = min(low[last_sl], sp) * 0.995
                            poi_sl[i] = sl
                            poi_tp[i] = ohcl[i][3] + (ohcl[i][3] - sl) * 3.0
                            active_levels[key] = active_levels.get(key, 0) + 1
                    break
        curr_sh = [x for x in sh_idx if x + 3 < i]
        if curr_sh:
            last_sh = curr_sh[-1]
            for lb in range(1, 11):
                if i - lb < last_sh: break
                if high[i - lb] >= high[last_sh]:
                    sp = high[last_sh]
                    if ohcl[i][3] <= sp and ohcl[i][0] > sp * 0.995:
                        key = (sp, -1)
                        if active_levels.get(key, 0) < MAX_ENTRIES_PER_LEVEL:
                            poi_mask[i] = True; poi_direction[i] = -1
                            sl = max(high[last_sh], sp) * 1.005
                            poi_sl[i] = sl
                            poi_tp[i] = ohcl[i][3] - (sl - ohcl[i][3]) * 3.0
                            active_levels[key] = active_levels.get(key, 0) + 1
                    break
    return poi_mask, poi_direction, poi_sl, poi_tp

# Main
files = sorted([f for f in DATA_DIR.glob(f'*_{TF}.parquet')])
print(f'Found {len(files)} {TF} files')

symbol_data = {}; total_poi = 0; all_X=[]; all_y=[]; all_times=[]
for i, f in enumerate(files):
    try:
        df = pd.read_parquet(f); df['time']=pd.to_datetime(df['time'])
        df=df.sort_values('time').reset_index(drop=True)
        if len(df) < 200: continue
        poi_mask, poi_dir, poi_sl, poi_tp = find_poi_bars(df)
        poi_idx = np.where(poi_mask)[0]
        if len(poi_idx) < 5: continue
        feat = compute_features(df)
        for idx in poi_idx:
            direction=poi_dir[idx]; sl_price=poi_sl[idx]; tp_price=poi_tp[idx]
            pnl = simulate_trade_outcome(df, idx, direction, sl_price, tp_price)
            all_X.append(feat[idx]); all_y.append(1 if pnl>0 else 0); all_times.append(df.iloc[idx]['time'])
        total_poi += len(poi_idx)
    except Exception as e:
        print(f'  Error {f.stem}: {e}')
    if (i+1)%5==0: print(f'  Progress {i+1}/{len(files)} POI: {total_poi}')

print(f'\nTotal POI: {len(all_X)}')
sort = np.argsort(all_times); all_X=np.array(all_X)[sort]; all_y=np.array(all_y)[sort]; all_times=np.array(all_times)[sort]
split=int(len(all_X)*0.8)
X_train, y_train, X_test, y_test = all_X[:split], all_y[:split], all_X[split:], all_y[split:]
print(f'Train: {len(y_train)}, Test: {len(y_test)}')
print(f'Train WR: {(y_train==1).mean()*100:.1f}%, Test WR: {(y_test==1).mean()*100:.1f}%')

model=xgb.XGBClassifier(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.8,colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=2.0,random_state=42,n_jobs=-1)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
proba = model.predict_proba(X_test)[:, 1]

print('\nThreshold search (test set):')
for st in [0.0, -0.05, -0.1, -0.15, -0.2]:
    preds = np.zeros(len(y_test))
    qual = np.abs(proba - 0.5) * 2
    preds[(proba > 0.5 + st) & (qual >= 0.05)] = 1
    active = preds == 1
    if active.sum() < 5: continue
    tp=(preds==1)&(y_test==1); fp=(preds==1)&(y_test==0)
    pf=tp.sum()/max(fp.sum(),1); wr=tp.sum()/active.sum()*100
    print(f'  st={st:.2f}: trades={active.sum()} PF={pf:.2f} WR={wr:.1f}%')

# Save
model_data={'model':model,'feature_names':FEATURE_NAMES,'threshold':0.05,'score_threshold':0.0,'model_type':'classification','version':f'smc_{TF}_{datetime.now().strftime("%Y%m%d_%H%M")}','date':datetime.now().isoformat()}
pkl_path=DATA_DIR/'results'/f'smc_xgb_{TF}.pkl'
pkl_path.parent.mkdir(parents=True,exist_ok=True)
with open(pkl_path,'wb') as f: pickle.dump(model_data,f)
print(f'\nModel saved: {pkl_path}')
