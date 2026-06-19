#!/usr/bin/env python3
"""15-min candles, staged trailing TP, no timeout, ADAPTIVE SL based on ATR.
Сохраняет все сделки для анализа."""

import warnings, numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
TOP_K = 1; SIGNAL_FREQ_HOURS = 2; RETRAIN_FREQ_DAYS = 30; MIN_TRAIN_ROWS = 10000
COMMISSION = 0.0004; SLIPPAGE = 0.0004; LEVERAGE = 1.0; ADX_PERIOD = 14
SL_BASE = 0.015; TP_BASE = 0.05

pairs = sorted([f.stem.replace('_5m', '') for f in DATA_DIR.glob('*_5m.csv') if f.stem.replace('_5m', '') != 'maticusdt'])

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

def get_adaptive_sl(sl_base, atr_pct, median_atr):
    ratio = atr_pct / max(median_atr, 0.001)
    return np.clip(sl_base * ratio, 0.013, 0.025)

gs=pd.Timestamp('2024-10-01'); ge=pd.Timestamp('2026-06-16 23:55')
all_data_raw={}; HORIZON=None
for p in pairs:
    df=load_pair(p,gs,ge)
    if df is not None and len(df)>=10000:
        df15=resample_15min(df); fdf,hz=features(df15,48)
        if HORIZON is None: HORIZON=hz
        all_data_raw[p]=fdf

ct=all_data_raw[pairs[0]].index
for df in all_data_raw.values(): ct=ct.intersection(df.index)
rows=[]
for p,df in all_data_raw.items():
    df=df.reindex(ct); df[PRICE_COLS]=df[PRICE_COLS].ffill(limit=3)
    df=df.dropna(subset=PRICE_COLS); df['pair']=p; rows.append(df)
stacked=pd.concat(rows,ignore_index=False).reset_index().rename(columns={'index':'time'})
excl=set(PRICE_COLS+['time','pair','target','ema20','ema50','atr_14','atr_pct'])
fcols=[c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]

pair_median_atr = {}
for p in pairs:
    pdf=stacked[stacked['pair']==p]
    pdf_2024=pdf[pdf['time']<pd.Timestamp('2026-01-01')]
    pair_median_atr[p]=pdf_2024['atr_pct'].median() if len(pdf_2024)>0 else 0.003

ts=pd.Timestamp('2026-01-01'); te=pd.Timestamp('2026-06-16 23:55')
days=pd.date_range(ts,te,freq='D')
pair_dfs={p:stacked[stacked['pair']==p].sort_values('time').reset_index(drop=True) for p in pairs}
pair_closes={p:pair_dfs[p]['close'].values for p in pairs}
pair_times={p:pair_dfs[p]['time'].values.astype(np.int64) for p in pairs}

# Сохраняем atr_pct во всех данных для анализа
pair_atr_dict = {}
for p in pairs:
    pdf = stacked[stacked['pair']==p].sort_values('time')
    pair_atr_dict[p] = {
        'time': pdf['time'].values.astype(np.int64),
        'atr_pct': pdf['atr_pct'].values,
        'adx': pdf['adx'].values if 'adx' in pdf.columns else np.full(len(pdf), 25),
        'ema_cross': pdf['ema_cross'].values if 'ema_cross' in pdf.columns else np.zeros(len(pdf)),
        'price_vs_ema50': pdf['price_vs_ema50'].values if 'price_vs_ema50' in pdf.columns else np.zeros(len(pdf)),
    }

model=None; last_tr=-999; trades=[]; eq=1.0; peak=1.0

for i, day in enumerate(days):
    if i%30==0:
        print(f'  День {i+1}/{len(days)} | EQ: ${eq*20000:,.0f} | DD: {(peak-eq)/peak*100:.1f}% | {len(trades)} сделок', flush=True)
    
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
            atr_pct=row.get('atr_pct',SL_BASE)
            median_atr=pair_median_atr.get(p,0.003)
            sl_adaptive=get_adaptive_sl(SL_BASE,atr_pct,median_atr)
            trail_levels=[0.025,0.03,0.04,0.05]
            
            idx=np.searchsorted(pair_times[p],et.value); fp=pair_closes[p][idx+1:]
            if len(fp)<5: continue
            
            ent=ep*(1+d_*SLIPPAGE); max_pnl=0.0; raw=0.0; reason='end'; exit_level=0.0
            for pv in fp:
                pnl=(pv/ent-1) if d_==1 else (ent/pv-1)
                max_pnl=max(max_pnl,pnl)
                if max_pnl<trail_levels[0] and pnl<=-sl_adaptive:
                    raw=-sl_adaptive-2*COMMISSION-2*SLIPPAGE; reason='sl'; exit_level=-sl_adaptive; break
                for ti in range(len(trail_levels)-1,-1,-1):
                    if max_pnl>=trail_levels[ti] and pnl<trail_levels[ti]:
                        raw=trail_levels[ti]-2*COMMISSION-2*SLIPPAGE
                        reason=f'trail_{int(trail_levels[ti]*1000)}'; exit_level=trail_levels[ti]; break
                if reason!='end': break
            else:
                raw=max_pnl-2*COMMISSION-2*SLIPPAGE; exit_level=max_pnl
            
            fpnl=raw*LEVERAGE*ps; batch+=fpnl
            
            # Достаём контекстные метрики для анализа
            atr_ctx = pair_atr_dict[p]
            ctx_idx = np.searchsorted(atr_ctx['time'], et.value)
            ctx_adx = atr_ctx['adx'][ctx_idx] if ctx_idx < len(atr_ctx['adx']) else 25
            ctx_ema_cross = atr_ctx['ema_cross'][ctx_idx] if ctx_idx < len(atr_ctx['ema_cross']) else 0
            ctx_price_vs_ema50 = atr_ctx['price_vs_ema50'][ctx_idx] if ctx_idx < len(atr_ctx['price_vs_ema50']) else 0
            
            trades.append({
                'date':day,'time':et,'pair':p,'direction':d_,
                'confidence':float(row['confidence']),'leverage':LEVERAGE,
                'raw_pnl':raw,'ps':ps,'final_pnl':fpnl,'exit_reason':reason,
                'is_win':fpnl>0,
                'sl_adaptive':sl_adaptive,'atr_pct':atr_pct,'median_atr':median_atr,
                'exit_level':exit_level,'adx':float(ctx_adx),
                'ema_cross':float(ctx_ema_cross),'price_vs_ema50':float(ctx_price_vs_ema50),
                'prediction':int(d_*1), # 1=long, -1=short
            })

        if batch!=0.0:
            eq=sig_eq*(1+batch); peak=max(peak,eq)

tdf=pd.DataFrame(trades)
if len(tdf)==0: print('\nНет сделок!'); exit()

# Сохраняем
tdf.to_parquet('/tmp/trades_adaptive_sl.parquet', index=False)
print(f'\nСохранено {len(tdf)} сделок в /tmp/trades_adaptive_sl.parquet', flush=True)

# ========== АНАЛИЗ ==========
print('\n' + '='*80)
print('  АНАЛИЗ СТРАТЕГИИ')
print('='*80)

INITIAL=20000.0; eq_val=eq*INITIAL
profit=(eq-1)*INITIAL
eq_series=[1.0]
for _,t in tdf.iterrows(): eq_series.append(eq_series[-1]*(1+t['final_pnl']))
eq_arr=np.array(eq_series); peak_arr=np.maximum.accumulate(eq_arr)
dd_arr=(peak_arr-eq_arr)/peak_arr; max_dd=np.max(dd_arr)

print(f'\nОбщие метрики:')
print(f'  Прибыль: ${profit:,.0f} ({eq*100-100:+.2f}%)')
print(f'  Max DD: {max_dd*100:.1f}%')
print(f'  Всего сделок: {len(tdf)}')
print(f'  WR: {len(tdf[tdf["is_win"]])/len(tdf)*100:.1f}%')

# 1. Анализ по парам
print(f'\n--- 1. АНАЛИЗ ПО ПАРАМ ---')
pair_stats = tdf.groupby('pair').agg(
    trades=('final_pnl','count'),
    wr=('is_win','mean'),
    total_pnl=('final_pnl','sum'),
    avg_pnl=('final_pnl','mean'),
    avg_conf=('confidence','mean'),
).sort_values('total_pnl', ascending=False)
pair_stats['wr'] *= 100
pair_stats['total_pnl_pct'] = pair_stats['total_pnl'] * 100
for p, row in pair_stats.iterrows():
    s = '+' if row['total_pnl_pct'] >= 0 else ''
    print(f'  {p:12s}: {int(row["trades"]):>4} сделок | WR={row["wr"]:>5.1f}% | PnL={s}{row["total_pnl_pct"]:>+8.2f}% | ср={row["avg_pnl"]*100:+.2f}% | conf={row["avg_conf"]:.3f}')

worst_pairs = pair_stats[pair_stats['total_pnl'] < 0]
best_pairs = pair_stats[pair_stats['total_pnl'] > 0]
print(f'  Прибыльных пар: {len(best_pairs)}/{len(pair_stats)}')
print(f'  Убыточных пар: {len(worst_pairs)}/{len(pair_stats)}')
if len(worst_pairs) > 0:
    total_loss_from_pairs = worst_pairs['total_pnl'].sum()
    print(f'  Суммарный убыток от плохих пар: {total_loss_from_pairs*100:.2f}%')

# 2. Анализ по ADX
print(f'\n--- 2. АНАЛИЗ ПО ADX ---')
adx_bins = [20, 25, 30, 40, 50, 100]
adx_labels = ['20-25', '25-30', '30-40', '40-50', '50+']
tdf['adx_bin'] = pd.cut(tdf['adx'], bins=adx_bins, labels=adx_labels)
adx_stats = tdf.groupby('adx_bin', observed=True).agg(
    trades=('final_pnl','count'),
    wr=('is_win','mean'),
    total_pnl=('final_pnl','sum'),
    avg_pnl=('final_pnl','mean'),
).sort_index()
adx_stats['wr'] *= 100
adx_stats['total_pnl_pct'] = adx_stats['total_pnl'] * 100
for label, row in adx_stats.iterrows():
    s = '+' if row['total_pnl_pct'] >= 0 else ''
    print(f'  ADX {label:6s}: {int(row["trades"]):>4} сделок | WR={row["wr"]:>5.1f}% | PnL={s}{row["total_pnl_pct"]:>+8.2f}% | ср={row["avg_pnl"]*100:+.2f}%')

# 3. Анализ по направлению (лонг/шорт)
print(f'\n--- 3. АНАЛИЗ ПО НАПРАВЛЕНИЮ ---')
for d_, label in [(1,'LONG'),(-1,'SHORT')]:
    sub = tdf[tdf['direction']==d_]
    if len(sub)==0: continue
    wr = len(sub[sub['is_win']])/len(sub)*100
    total = sub['final_pnl'].sum()*100
    avg = sub['final_pnl'].mean()*100
    print(f'  {label:6s}: {len(sub):>4} сделок | WR={wr:>5.1f}% | PnL={total:>+8.2f}% | ср={avg:+.2f}%')

# 4. Анализ по exit reason
print(f'\n--- 4. АНАЛИЗ ПО EXIT REASON ---')
for reason, grp in tdf.groupby('exit_reason'):
    wr = len(grp[grp['is_win']])/len(grp)*100
    total = grp['final_pnl'].sum()*100
    avg = grp['final_pnl'].mean()*100
    name = {'sl':'SL','trail_25':'Trail 2.5%','trail_30':'Trail 3%','trail_40':'Trail 4%','trail_50':'Trail 5%','end':'No data'}.get(reason, reason)
    print(f'  {name:15s}: {len(grp):>4} шт | WR={wr:>5.1f}% | PnL={total:>+8.2f}% | ср={avg:+.2f}%')

# 5. Анализ по confidence
print(f'\n--- 5. АНАЛИЗ ПО УРОВНЮ УВЕРЕННОСТИ ---')
conf_bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
conf_labels = ['0-0.2','0.2-0.4','0.4-0.6','0.6-0.8','0.8-1.0']
tdf['conf_bin'] = pd.cut(tdf['confidence'], bins=conf_bins, labels=conf_labels)
conf_stats = tdf.groupby('conf_bin', observed=True).agg(
    trades=('final_pnl','count'),
    wr=('is_win','mean'),
    total_pnl=('final_pnl','sum'),
    avg_pnl=('final_pnl','mean'),
)
conf_stats['wr'] *= 100
conf_stats['total_pnl_pct'] = conf_stats['total_pnl'] * 100
for label, row in conf_stats.iterrows():
    s = '+' if row['total_pnl_pct'] >= 0 else ''
    print(f'  Conf {label:8s}: {int(row["trades"]):>4} сделок | WR={row["wr"]:>5.1f}% | PnL={s}{row["total_pnl_pct"]:>+8.2f}% | ср={row["avg_pnl"]*100:+.2f}%')

# 6. Анализ по regime (ema_cross)
print(f'\n--- 6. АНАЛИЗ ПО РЕЖИМУ (ema_cross >0 = uptrend) ---')
tdf['regime'] = tdf['ema_cross'].apply(lambda x: 'uptrend' if x > 0 else 'downtrend')
for regime, grp in tdf.groupby('regime'):
    wr = len(grp[grp['is_win']])/len(grp)*100
    total = grp['final_pnl'].sum()*100
    print(f'  {regime:10s}: {len(grp):>4} сделок | WR={wr:>5.1f}% | PnL={total:>+8.2f}%')

# 7. Анализ апреля
print(f'\n--- 7. АНАЛИЗ АПРЕЛЯ 2026 (ХУДШИЙ МЕСЯЦ) ---')
tdf['month'] = tdf['date'].dt.to_period('M')
april = tdf[tdf['month']=='2026-04']
if len(april) > 0:
    print(f'  Всего сделок: {len(april)}')
    wr_apr = len(april[april['is_win']])/len(april)*100
    print(f'  WR: {wr_apr:.1f}%')
    print(f'  Средний SL: {april["sl_adaptive"].mean()*100:.2f}%')
    print(f'  Средняя ATR: {april["atr_pct"].mean()*100:.3f}%')
    print(f'  Средний ADX: {april["adx"].mean():.1f}')
    
    for d_, label in [(1,'LONG'),(-1,'SHORT')]:
        sub = april[april['direction']==d_]
        if len(sub)==0: continue
        wr_s = len(sub[sub['is_win']])/len(sub)*100
        total_s = sub['final_pnl'].sum()*100
        print(f'  {label:6s}: {len(sub):>3} сделок WR={wr_s:.1f}% PnL={total_s:+.2f}%')
    
    # По парам в апреле
    apr_pairs = april.groupby('pair').agg(
        trades=('final_pnl','count'),
        wr=('is_win','mean'),
        total_pnl=('final_pnl','sum'),
    )
    apr_pairs['wr'] *= 100
    apr_pairs['total_pnl_pct'] = apr_pairs['total_pnl'] * 100
    worst_apr = apr_pairs.sort_values('total_pnl')
    print(f'  Топ-5 худших пар в апреле:')
    for p, row in worst_apr.head(5).iterrows():
        print(f'    {p:12s}: {int(row["trades"]):>3} сделок WR={row["wr"]:.0f}% PnL={row["total_pnl_pct"]:+.2f}%')

# 8. Корреляция confidence vs PnL
from scipy.stats import pearsonr
corr, pval = pearsonr(tdf['confidence'], tdf['final_pnl'])
print(f'\n--- 8. КОРРЕЛЯЦИЯ ---')
print(f'  Confidence vs PnL: r={corr:.3f} (p={pval:.4f})')
print(f'  {'Слабая' if abs(corr)<0.1 else 'Умеренная' if abs(corr)<0.3 else 'Сильная'} корреляция')

# 9. Скользящая WR (rolling win rate)
print(f'\n--- 9. СКОЛЬЗЯЩАЯ WR (окно 50 сделок) ---')
tdf_sorted = tdf.sort_values('time').reset_index(drop=True)
tdf_sorted['rolling_wr'] = tdf_sorted['is_win'].rolling(50, min_periods=10).mean()
print(f'  Средняя rolling WR: {tdf_sorted["rolling_wr"].mean()*100:.1f}%')
print(f'  Мин rolling WR: {tdf_sorted["rolling_wr"].min()*100:.1f}%')
print(f'  Макс rolling WR: {tdf_sorted["rolling_wr"].max()*100:.1f}%')

# Серии поражений
loss_streak = 0; max_loss_streak = 0
for _, t in tdf_sorted.iterrows():
    if not t['is_win']:
        loss_streak += 1
        max_loss_streak = max(max_loss_streak, loss_streak)
    else: loss_streak = 0
print(f'  Макс серия поражений: {max_loss_streak}')

# 10. Влияние SL уровня на результат
print(f'\n--- 10. АНАЛИЗ SL УРОВНЯ ---')
sl_bins = [0.013, 0.015, 0.018, 0.020, 0.025, 0.030]
sl_labels = ['1.3-1.5%','1.5-1.8%','1.8-2.0%','2.0-2.5%','2.5%+']
tdf['sl_bin'] = pd.cut(tdf['sl_adaptive'], bins=sl_bins, labels=sl_labels)
sl_stats = tdf.groupby('sl_bin', observed=True).agg(
    trades=('final_pnl','count'),
    wr=('is_win','mean'),
    total_pnl=('final_pnl','sum'),
    avg_pnl=('final_pnl','mean'),
)
sl_stats['wr'] *= 100
sl_stats['total_pnl_pct'] = sl_stats['total_pnl'] * 100
for label, row in sl_stats.iterrows():
    s = '+' if row['total_pnl_pct'] >= 0 else ''
    print(f'  SL {label:10s}: {int(row["trades"]):>4} сделок | WR={row["wr"]:>5.1f}% | PnL={s}{row["total_pnl_pct"]:>+8.2f}% | ср={row["avg_pnl"]*100:+.2f}%')

print(f'\nАнализ завершён.')
