#!/usr/bin/env python3
"""Try training on MUCH more data + simpler models on 2026."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from lightgbm import LGBMRegressor, LGBMClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
HORIZON = 12; TOP_K = 3; SIGNAL_FREQ_HOURS = 2
COMMISSION = 0.0004; SLIPPAGE = 0.0004; MAX_DD_LIMIT = 0.20
CONF_PERCENTILE = 75; ADX_THRESHOLD = 20; ADX_PERIOD = 14
TP = 0.020; SL = 0.012; TRAIL = 0.012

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
    # Extra stationary-ish features
    for w in[12,24,48]:
        rm=df[f'ret_{w}'].rolling(96).mean(); rs=df[f'ret_{w}'].rolling(96).std()
        df[f'zret_{w}']=(df[f'ret_{w}']-rm)/rs.replace(0,np.nan)
    df['price_pos']=(c-l.rolling(48).min())/(h.rolling(48).max()-l.rolling(48).min()).replace(0,np.nan)
    # Target
    df[f'target_{HORIZON}']=c.shift(-HORIZON)/c-1
    df['target_dir']=np.where(df[f'target_{HORIZON}']>0,1,-1).astype(int)
    return df

# Load ALL data from 2024-06 to 2026-06
gs=pd.Timestamp('2024-06-01'); ge=pd.Timestamp('2026-06-16 23:55')
all_data={}
for p in pairs:
    df=load_pair(p,gs,ge)
    if df is not None: all_data[p]=features(df)

ct=all_data[pairs[0]].index
for df in all_data.values(): ct=ct.intersection(df.index)
ct=pd.DatetimeIndex(sorted(ct))
print(f'Common timeline: {len(ct)} candles')

rows=[]
for p,df in all_data.items():
    df=df.reindex(ct); df[PRICE_COLS]=df[PRICE_COLS].ffill(limit=3)
    df=df.dropna(subset=PRICE_COLS); df['pair']=p; rows.append(df)

stacked=pd.concat(rows,ignore_index=False).reset_index().rename(columns={'index':'time'})
excl=set(PRICE_COLS+['time','pair',f'target_{HORIZON}','target_dir'])
fcols=[c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]
tc=f'target_{HORIZON}'
dir_cols=[c for c in fcols]

print(f'Features: {len(fcols)}, Total rows: {len(stacked)}')

# Separate into train (all 2024-2025) and test (Jan-Jun 2026)
tr_mask=stacked['time']<pd.Timestamp('2026-01-01')
te_mask=stacked['time']>=pd.Timestamp('2026-01-01')
train_all=stacked[tr_mask].dropna(subset=dir_cols+[tc,'target_dir'])
test_all=stacked[te_mask].dropna(subset=dir_cols+[tc,'target_dir'])
print(f'Train: {len(train_all)} rows (2024-06 to 2025-12)')
print(f'Test: {len(test_all)} rows (2026-01 to 2026-06)')

# =====================================================
# Compare models trained on ALL historical data
# =====================================================
print(f'\n{"="*80}')
print(f'  Direction accuracy on Jan-Jun 2026 (single train on ALL data)')
print(f'{"="*80}')

y_train = train_all['target_dir'].values
y_test = test_all['target_dir'].values
X_train = train_all[dir_cols].fillna(0).values
X_test = test_all[dir_cols].fillna(0).values

# 1. Logistic Regression (simple, less overfitting)
print('\n--- Logistic Regression ---')
lr = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', random_state=42, n_jobs=4)
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)
acc_lr = accuracy_score(y_test, pred_lr)
proba_lr = lr.predict_proba(X_test)
print(f'  Accuracy: {acc_lr:.4f}')
print(f'  % long preds: {(pred_lr==1).mean():.2%}')

# 2. LGBMClassifier trained on ALL data
print('\n--- LGBMClassifier (ALL data) ---')
clf_all = LGBMClassifier(
    n_estimators=300, learning_rate=0.05, max_depth=4,
    num_leaves=16, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.5, reg_lambda=0.5, class_weight='balanced',
    random_state=42, n_jobs=4, verbose=-1,
)
clf_all.fit(X_train, y_train)
pred_clf = clf_all.predict(X_test)
acc_clf = accuracy_score(y_test, pred_clf)
proba_clf = clf_all.predict_proba(X_test)
print(f'  Accuracy: {acc_clf:.4f}')
print(f'  % long preds: {(pred_clf==1).mean():.2%}')

# 3. LGBMRegressor trained on ALL data
print('\n--- LGBMRegressor (ALL data) ---')
reg_all = LGBMRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=5,
    num_leaves=31, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.5, reg_lambda=0.5,
    random_state=42, n_jobs=4, verbose=-1,
)
reg_all.fit(X_train, train_all[tc].astype(float).values)
pred_reg = reg_all.predict(X_test)
pred_reg_dir = np.sign(pred_reg)
acc_reg = accuracy_score(y_test, pred_reg_dir)
print(f'  Direction Accuracy: {acc_reg:.4f}')
print(f'  % long preds: {(pred_reg_dir==1).mean():.2%}')

# 4. LGBMClassifier trained on 90-day rolling windows (simulating actual strategy)
print('\n--- LGBMClassifier (90d rolling, retrain 7d) ---')
# Quick simulation: for each month score on that month
ts=pd.Timestamp('2026-01-01'); te=pd.Timestamp('2026-06-16 23:55')
months=pd.date_range(ts,te,freq='ME')
all_preds=[]; all_actuals=[]
for m_start in months:
    m_end=m_start+pd.Timedelta(days=35)
    if m_start>te: break
    tr_end=m_start-pd.Timedelta(days=1); tr_start=tr_end-pd.Timedelta(days=90)
    mask_tr=(stacked['time']>=tr_start)&(stacked['time']<=tr_end)
    mask_te=(stacked['time']>=m_start)&(stacked['time']<=m_end)
    train_m=stacked.loc[mask_tr].dropna(subset=dir_cols+[tc,'target_dir'])
    test_m=stacked.loc[mask_te].dropna(subset=dir_cols+[tc,'target_dir'])
    if len(train_m)<5000 or len(test_m)<1000: continue
    clf_r=LGBMClassifier(n_estimators=200,learning_rate=0.05,max_depth=4,num_leaves=16,subsample=0.8,colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=0.1,class_weight='balanced',random_state=42,n_jobs=4,verbose=-1)
    clf_r.fit(train_m[dir_cols].fillna(0).values,train_m['target_dir'].astype(int).values)
    p=clf_r.predict(test_m[dir_cols].fillna(0).values)
    a=test_m['target_dir'].values
    all_preds.extend(p.tolist()); all_actuals.extend(a.tolist())
    acc_m=accuracy_score(a,p)
    print(f'  {str(m_start.year)+"-"+str(m_start.month):>7}: acc={acc_m:.4f}  train={len(train_m):,}  test={len(test_m):,}')
acc_r=accuracy_score(np.array(all_actuals),np.array(all_preds))
print(f'  Overall: {acc_r:.4f}')

# 5. Try CatBoost
try:
    from catboost import CatBoostClassifier
    print('\n--- CatBoostClassifier (ALL data) ---')
    cb = CatBoostClassifier(
        iterations=300, learning_rate=0.05, depth=4,
        l2_leaf_reg=3, subsample=0.8,
        class_weights=[1, 1], verbose=0, random_seed=42,
    )
    cb.fit(X_train, y_train)
    pred_cb = cb.predict(X_test).ravel()
    acc_cb = accuracy_score(y_test, pred_cb)
    proba_cb = cb.predict_proba(X_test)
    print(f'  Accuracy: {acc_cb:.4f}')
    print(f'  % long preds: {(pred_cb==1).mean():.2%}')
except ImportError:
    print('\n  (CatBoost not installed)')

# Compare all  
print(f'\n{"="*80}')
print(f'  SUMMARY')
print(f'{"="*80}')
print(f'  {"Model":<40} {"Acc":>8} {"%Long":>8}')
print(f'  {"-"*56}')
print(f'  {"LogisticRegression (ALL data)":<40} {acc_lr:>7.2%} {(pred_lr==1).mean():>7.2%}')
print(f'  {"LGBMClassifier (ALL data)":<40} {acc_clf:>7.2%} {(pred_clf==1).mean():>7.2%}')
print(f'  {"LGBMRegressor (ALL data, dir)":<40} {acc_reg:>7.2%} {(pred_reg_dir==1).mean():>7.2%}')
print(f'  {"LGBMClassifier (90d rolling)":<40} {acc_r:>7.2%} {(np.array(all_preds)==1).mean():>7.2%}')
try:
    print(f'  {"CatBoostClassifier (ALL data)":<40} {acc_cb:>7.2%} {(pred_cb==1).mean():>7.2%}')
except:
    pass
print(f'  {"Random (always long)":<40} {(y_test==1).mean():>7.2%} {"100%":>7}')
print(f'  {"Random (always short)":<40} {(y_test==-1).mean():>7.2%} {"0%":>7}')
print(f'  {"Min required for break-even":<40} {"50.0%":>8}')
print(f'{"="*80}')
print(f'\nNote: With symmetric TP/SL, need >50% dir accuracy to be profitable.')
print(f'With TP=2%/SL=1.2%, break-even is ~37.5%.')
print(f'Current best: ~{max(acc_lr, acc_clf, acc_reg, acc_r)*100:.1f}% direction accuracy.')
