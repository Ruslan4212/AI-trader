#!/usr/bin/env python3
"""Deeper analysis of why models fail on 2026, and try alternative approaches."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from lightgbm import LGBMRegressor, LGBMClassifier
from sklearn.metrics import accuracy_score
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
COMMISSION = 0.0004; SLIPPAGE = 0.0004; ADX_PERIOD = 14
TP = 0.020; SL = 0.012

pairs = [f.stem.replace('_5m', '') for f in sorted(DATA_DIR.glob('*_5m.csv')) if f.stem.replace('_5m', '') != 'maticusdt']

def load_pair(pair, s, e):
    df = pd.read_csv(DATA_DIR / f'{pair.lower()}_5m.csv', parse_dates=['time'])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values('time').reset_index(drop=True)
    df = df[(df['time'] >= s) & (df['time'] <= e)].copy()
    return df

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
    # Extra
    for w in[12,24,48]:
        rm=df[f'ret_{w}'].rolling(96).mean(); rs=df[f'ret_{w}'].rolling(96).std()
        df[f'zret_{w}']=(df[f'ret_{w}']-rm)/rs.replace(0,np.nan)
    df['price_pos']=(c-l.rolling(48).min())/(h.rolling(48).max()-l.rolling(48).min()).replace(0,np.nan)
    vm=v.rolling(48).mean(); vs2=v.rolling(48).std(); df['vol_z']=(v-vm)/vs2.replace(0,np.nan)
    return df

def sim_full(entry, direction, future, tp=TP, sl=SL):
    """Simulate trade and return (outcome_pnl, hitted_tp, hitted_sl)."""
    ent = entry * (1 + direction * SLIPPAGE)
    for p in future:
        pnl = (p/ent-1) if direction==1 else (ent/p-1)
        if pnl >= tp: return tp-2*COMMISSION-2*SLIPPAGE, True, False
        if pnl <= -sl: return -sl-2*COMMISSION-2*SLIPPAGE, False, True
    return 0.0, False, False  # timeout

# Load all data
gs = pd.Timestamp('2024-06-01'); ge = pd.Timestamp('2026-06-16 23:55')
all_data = {}
for p in pairs:
    df = load_pair(p, gs, ge)
    if df is not None and len(df) >= 50000: all_data[p] = features(df)

ct = all_data[pairs[0]].index
for df in all_data.values(): ct = ct.intersection(df.index)

# Check horizon-wise TP/SL hitting rates
print("=== What % of trades actually hit TP/SL in 24 candles? ===")
horizons = [6, 12, 24, 48, 96]
for h in horizons:
    rates = []
    for p in pairs[:5]:  # sample of pairs
        df = all_data[p].reindex(ct)
        c = df['close'].values
        successes = 0
        total = 0
        for i in range(len(c) - h - 1):
            entry = c[i]
            future = c[i+1:i+1+h]
            pnl, hit_tp, hit_sl = sim_full(entry, 1, future)
            if hit_tp: successes += 1
            if hit_sl: successes -= 1
            total += 1
        net = successes / max(total, 1)
        rates.append(net)
    print(f'  Horizon {h} candles ({h*5}min): avg net TP-SL rate = {np.mean(rates)*100:.2f}% (random long)')

# Check average TP hit rate per pair
print("\n=== TP/SL hit rates per pair (24 candles, long only) ===")
pair_stats = {}
for p in pairs:
    df = all_data[p].reindex(ct)
    c = df['close'].values
    tp_hits = 0; sl_hits = 0; total = 0
    h = 24
    for i in range(0, len(c) - h - 1, 10):  # sample every 10th
        entry = c[i]; future = c[i+1:i+1+h]
        pnl, hit_tp, hit_sl = sim_full(entry, 1, future)
        if hit_tp: tp_hits += 1
        if hit_sl: sl_hits += 1
        total += 1
    if total > 0:
        pair_stats[p] = {'tp_rate': tp_hits/total, 'sl_rate': sl_hits/total, 'total': total}
        print(f'  {p:12s}: TP={tp_hits/total*100:.1f}%  SL={sl_hits/total*100:.1f}%  Net={ (tp_hits-sl_hits)/total*100:.1f}%')

# Build dataset for model training
excl = set(PRICE_COLS+['time','pair'])
fcols = [c for c in all_data[pairs[0]].columns if c not in excl and pd.api.types.is_numeric_dtype(all_data[pairs[0]][c])]

# Sample same number from each pair
rows = []
for p, df in all_data.items():
    dff = df.reindex(ct).dropna(subset=fcols).reset_index()
    dff['pair'] = p
    rows.append(dff)
stacked = pd.concat(rows, ignore_index=False)

# Train on 2024-2025, test on 2026
tr_mask = stacked['time'] < pd.Timestamp('2026-01-01')
te_mask = stacked['time'] >= pd.Timestamp('2026-01-01')
train_df = stacked[tr_mask].dropna(subset=fcols)
test_df = stacked[te_mask].dropna(subset=fcols)

tc = 'ret_1'  # not a real target, we'll compute targets separately

print(f"\n=== Building classification targets: TP hit vs SL hit ===")
# For each pair, add targets: did it hit TP before SL in next N candles?
for N in [12, 24, 48]:
    print(f"\n--- Horizon {N} ---")
    # Compute targets efficiently
    for p in pairs:
        mask = stacked['pair'] == p
        idxs = stacked[mask].index
        times = stacked.loc[idxs, 'time'].values
        closes = stacked.loc[idxs, 'close'].values
        
        tp_hit = np.zeros(len(idxs), dtype=int)
        sl_hit = np.zeros(len(idxs), dtype=int)
        tp_first = np.zeros(len(idxs), dtype=int)  # 1 if TP hit before SL, -1 if SL, 0 if neither
        
        for i in range(len(idxs) - N - 1):
            entry = closes[i]
            fut = closes[i+1:i+1+N]
            _, h_tp, h_sl = sim_full(entry, 1, fut)
            if h_tp and not h_sl:
                tp_first[i] = 1
            elif h_sl and not h_tp:
                tp_first[i] = -1
            # else 0
        stacked.loc[idxs, f'tp_hit_{N}'] = tp_hit
        stacked.loc[idxs, f'sl_hit_{N}'] = sl_hit
        stacked.loc[idxs, f'tp_first_{N}'] = tp_first

    # Train classifier to predict tp_first (1 = TP wins, -1 = SL wins, 0 = neither)
    target_col = f'tp_first_{N}'
    train_t = train_df[train_df[target_col] != 0].dropna(subset=fcols + [target_col]).copy()
    test_t = test_df[test_df[target_col] != 0].dropna(subset=fcols + [target_col]).copy()
    
    if len(train_t) < 1000 or len(test_t) < 1000:
        print(f'  Skipping: only {len(train_t)} train, {len(test_t)} test non-zero samples')
        continue
    
    print(f'  Train samples (non-zero): {len(train_t)}')
    print(f'  Test samples (non-zero): {len(test_t)}')
    print(f'  TP-first rate train: {(train_t[target_col]==1).mean():.2%}')
    print(f'  TP-first rate test: {(test_t[target_col]==1).mean():.2%}')
    
    clf = LGBMClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        num_leaves=16, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1, class_weight='balanced',
        random_state=42, n_jobs=4, verbose=-1,
    )
    # Map -1,1 to 0,1
    y_train = (train_t[target_col].values + 1) // 2
    y_test = (test_t[target_col].values + 1) // 2
    
    clf.fit(train_t[fcols].fillna(0).values, y_train)
    preds = clf.predict(test_t[fcols].fillna(0).values)
    acc = accuracy_score(y_test, preds)
    # Check class balance of predictions
    print(f'  Accuracy: {acc:.4f}')
    print(f'  Pred TP-first rate: {(preds==1).mean():.2%}')
    print(f'  Actual TP-first rate: {(y_test==1).mean():.2%}')

print("\n=== Analysis complete ===")
print("If TP-first rates are near 50% and model accuracy is near 50%, the problem is fundamental.")
print("The 5-min data simply lacks predictability for TP=2%/SL=1.2%.")
