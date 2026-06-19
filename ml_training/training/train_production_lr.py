#!/usr/bin/env python3
"""Тренировка финальной LogisticRegression модели для продакшена.
Обучает на 15-мин данных c полным набором признаков (32),
сохраняет model + feature_names + metadata в pickle.

Использует 17 пар (TRX+LTC исключены)."""

import warnings, pickle, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
MODEL_DIR = Path('/home/rus/AIprojectFree/backend/app/ml/saved_models')
MODEL_DIR.mkdir(parents=True, exist_ok=True)

PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
ADX_PERIOD = 14

# 17 пар (TRX+LTC исключены)
all_pairs = sorted([f.stem.replace('_5m', '') for f in DATA_DIR.glob('*_5m.csv') if f.stem.replace('_5m', '') != 'maticusdt'])
pairs = sorted([p for p in all_pairs if p not in ('trxusdt', 'ltcusdt')])
print(f'Используем {len(pairs)} пар: {pairs}')

def load_pair(pair, s, e):
    df = pd.read_csv(DATA_DIR / f'{pair.lower()}_5m.csv', parse_dates=['time'])
    df.columns = [c.lower() for c in df.columns]
    return df[(df['time']>=s)&(df['time']<=e)].sort_values('time').reset_index(drop=True)

def resample_15min(df):
    return df.set_index('time').sort_index().resample('15min').agg({
        'open':'first','high':'max','low':'min','close':'last','volume':'sum'
    }).dropna().reset_index()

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

def compute_features(df, HORIZON=48):
    """Полный набор признаков (32) как в бэктесте."""
    df=df.copy().set_index('time').sort_index()
    c,h,l,v=df['close'],df['high'],df['low'],df['volume']
    
    for w in[1,2,4,8,16,32,64]: df[f'ret_{w}']=c/c.shift(w)-1
    
    df['rsi_14']=rsi(c,14); df['rsi_28']=rsi(c,28)
    
    e12=c.ewm(span=12,adjust=False).mean()
    e26=c.ewm(span=26,adjust=False).mean()
    e48=c.ewm(span=48,adjust=False).mean()
    df['macd']=e12-e26
    df['macd_sig']=df['macd'].ewm(span=9,adjust=False).mean()
    df['close_ema12']=c/e12.replace(0,np.nan)
    df['close_ema48']=c/e48.replace(0,np.nan)
    df['ema_12_48']=e12/e48.replace(0,np.nan)
    
    s20=c.rolling(20).mean(); sd20=c.rolling(20).std()
    df['bb_width']=(4*sd20)/s20.replace(0,np.nan)
    df['bb_pctb']=(c-s20+2*sd20)/(4*sd20).replace(0,np.nan)
    
    df['atr_14']=atr(df,14); df['atr_pct']=df['atr_14']/c.replace(0,np.nan)
    df['adx']=adx_(df,ADX_PERIOD)
    
    lr=np.log(c/c.shift(1))
    df['vol_12']=lr.rolling(12).std(); df['vol_48']=lr.rolling(48).std()
    
    vs=v.rolling(24).mean()
    df['vol_ratio']=v/vs.replace(0,np.nan)
    df['range_24']=(h.rolling(24).max()-l.rolling(24).min())/c.replace(0,np.nan)
    
    for w in[8,16,32]:
        rm=df[f'ret_{w}'].rolling(96).mean()
        rs=df[f'ret_{w}'].rolling(96).std()
        df[f'zret_{w}']=(df[f'ret_{w}']-rm)/rs.replace(0,np.nan)
    
    df['price_pos']=(c-l.rolling(48).min())/(h.rolling(48).max()-l.rolling(48).min()).replace(0,np.nan)
    
    vm=v.rolling(48).mean(); vs2=v.rolling(48).std()
    df['vol_z']=(v-vm)/vs2.replace(0,np.nan)
    
    df['ema20']=c.ewm(span=20,adjust=False).mean()
    df['ema50']=c.ewm(span=50,adjust=False).mean()
    df['ema_cross']=df['ema20']/df['ema50'].replace(0,np.nan)-1
    df['price_vs_ema50']=c/df['ema50'].replace(0,np.nan)-1
    df['ret_40']=c/c.shift(40)-1; df['ret_80']=c/c.shift(80)-1
    
    df['target']=np.where(c.shift(-HORIZON)/c-1>0,1,-1).astype(int)
    return df, HORIZON

# Загрузка всех данных
print('Загрузка данных...', flush=True)
gs=pd.Timestamp('2024-01-01'); ge=pd.Timestamp('2026-06-16 23:55')
all_data={}; HORIZON=None

for p in pairs:
    df=load_pair(p,gs,ge)
    if df is not None and len(df)>=10000:
        df15=resample_15min(df)
        fdf,hz=compute_features(df15,48)
        if HORIZON is None: HORIZON=hz
        all_data[p]=fdf

ct=all_data[pairs[0]].index
for df in all_data.values(): ct=ct.intersection(df.index)

rows=[]
for p,df in all_data.items():
    df=df.reindex(ct)
    df[PRICE_COLS]=df[PRICE_COLS].ffill(limit=3)
    df=df.dropna(subset=PRICE_COLS)
    df['pair']=p
    rows.append(df)

stacked=pd.concat(rows,ignore_index=False).reset_index().rename(columns={'index':'time'})

# Список признаков (исключаем технические колонки, target, pair)
excl=set(PRICE_COLS+['time','pair','target','ema20','ema50','atr_14','atr_pct'])
fcols=[c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]
print(f'Признаков: {len(fcols)}', flush=True)

# Обучаем на данных 2024-01 до 2026-01
train_mask=(stacked['time']>=pd.Timestamp('2024-01-01'))&(stacked['time']<pd.Timestamp('2026-01-01'))
train_df=stacked.loc[train_mask].dropna(subset=fcols+['target'])
print(f'Обучающих примеров: {len(train_df):,}', flush=True)

if len(train_df)>200000:
    train_df=train_df.sample(200000,random_state=42)

print('Тренировка LogisticRegression...', flush=True)
model=LogisticRegression(max_iter=2000, C=0.5, class_weight='balanced', random_state=42, n_jobs=4)
model.fit(train_df[fcols].fillna(0).values, train_df['target'].astype(int).values)

# Оценка на тесте (2026)
test_mask=stacked['time']>=pd.Timestamp('2026-01-01')
test_df=stacked.loc[test_mask].dropna(subset=fcols+['target'])
if len(test_df)>0:
    preds=model.predict(test_df[fcols].fillna(0).values)
    acc=(preds==test_df['target'].values).mean()*100
    print(f'Accuracy на 2026: {acc:.1f}% ({len(test_df):,} примеров)', flush=True)

# Median ATR для каждой пары (для adaptive SL)
pair_median_atr={}
for p in pairs:
    pdf=all_data[p]
    pdf_pre=pdf[pdf.index<pd.Timestamp('2026-01-01')]
    pair_median_atr[p]=float(pdf_pre['atr_pct'].median()) if len(pdf_pre)>0 else 0.003
print(f'Pair median ATR: {len(pair_median_atr)} пар', flush=True)

# Сохраняем модель
model_data={
    'model': model,
    'feature_names': fcols,
    'n_samples': len(train_df),
    'pairs': pairs,
    'pair_median_atr': pair_median_atr,
    'horizon': HORIZON,
    'model_type': 'LogisticRegression',
    'version': 'production_v2',
    'trained_on': '2024-01 to 2026-01',
    'accuracy_2026': f'{acc:.1f}%' if 'acc' in locals() else 'unknown',
    'training_date': pd.Timestamp.now().isoformat(),
}

save_path=MODEL_DIR/'crypto_production_model_lr.pkl'
with open(save_path,'wb') as f:
    pickle.dump(model_data, f)
print(f'\n✅ Модель сохранена: {save_path}')
print(f'   Размер: {save_path.stat().st_size/1024:.0f} KB')
print(f'   Признаков: {len(fcols)}')
print(f'   Примеров: {len(train_df):,}')
print(f'   Пар: {len(pairs)}')

# ====== ТЕСТ ЗАГРУЗКИ ======
print(f'\n=== Тест загрузки модели ===')
with open(save_path,'rb') as f:
    loaded=pickle.load(f)
print(f'Модель: {loaded["model"]}')
print(f'Признаков: {len(loaded["feature_names"])}')
print(f'Пары: {len(loaded["pairs"])}')
print(f'Median ATR (BTC): {loaded["pair_median_atr"].get("btcusdt", "N/A")}')

# Тест предсказания
test_sample=train_df[fcols].fillna(0).iloc[:5].values
test_preds=loaded['model'].predict(test_sample)
test_proba=loaded['model'].predict_proba(test_sample)
print(f'\nТест предсказания (5 строк):')
for i,(p,prob) in enumerate(zip(test_preds,test_proba)):
    class_1_idx=list(loaded['model'].classes_).index(1) if 1 in loaded['model'].classes_ else 1
    conf=np.abs(prob[class_1_idx]-0.5)*2
    print(f'  {i}: pred={"+1" if p>0 else "-1"} | conf={conf:.3f}')
print('\n✅ Всё работает!')
