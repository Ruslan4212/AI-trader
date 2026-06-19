#!/usr/bin/env python3
"""Стратегия с детекцией режима рынка и адаптацией под него."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
TOP_K = 1; SIGNAL_FREQ_HOURS = 2; RETRAIN_FREQ_DAYS = 30; MIN_TRAIN_ROWS = 10000
COMMISSION = 0.0004; SLIPPAGE = 0.0004; LEVERAGE = 1.0; ADX_PERIOD = 14

pairs = [f.stem.replace('_5m', '') for f in sorted(DATA_DIR.glob('*_5m.csv')) if f.stem.replace('_5m', '') != 'maticusdt']

def load_pair(pair, s, e):
    df = pd.read_csv(DATA_DIR / f'{pair.lower()}_5m.csv', parse_dates=['time'])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values('time').reset_index(drop=True)
    df = df[(df['time'] >= s) & (df['time'] <= e)].copy()
    return df

def resample_15min(df):
    df = df.set_index('time').sort_index()
    resampled = df.resample('15min').agg({
        'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
    }).dropna()
    return resampled.reset_index()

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

    # --- Новые фичи для детекции режима ---
    # EMA кроссовер для тренда
    df['ema20']=c.ewm(span=20,adjust=False).mean()
    df['ema50']=c.ewm(span=50,adjust=False).mean()
    df['ema_cross']=df['ema20']/df['ema50'].replace(0,np.nan)-1  # >0 = бычий, <0 = медвежий
    df['ema_cross_5']=df['ema_cross'].rolling(5).mean()  # EMA кросс сглаженный

    # Тренд по цене: положение цены относительно EMA50
    df['price_vs_ema50']=c/df['ema50'].replace(0,np.nan)-1

    # Моментум на разных горизонтах
    df['ret_40'] = c/c.shift(40)-1  # 10 часов
    df['ret_80'] = c/c.shift(80)-1  # 20 часов  
    df['ret_160'] = c/c.shift(160)-1  # 40 часов

    # Directional index 
    df['pdi_14'] = 100 * (h.diff().where((h.diff()>l.diff())&(h.diff()>0), 0)).ewm(alpha=1/14,adjust=False).mean() / atr(df,14).replace(0,np.nan)
    df['ndi_14'] = 100 * (l.diff().abs().where((l.diff()>h.diff())&(l.diff()<0), 0)).ewm(alpha=1/14,adjust=False).mean() / atr(df,14).replace(0,np.nan)
    df['di_diff'] = df['pdi_14'] - df['ndi_14']  # >0 = бычий, <0 = медвежий

    df['target']=np.where(c.shift(-HORIZON)/c-1>0,1,-1).astype(int)
    return df, HORIZON

# === Детектор режима ===
def detect_regime(pair_close_series, pair_adx_series=None):
    """
    Определяет режим рынка для одной пары.
    Возвращает: 'bull', 'bear', 'sideways'
    + score от -3 до +3
    """
    c = pair_close_series
    adx = pair_adx_series if pair_adx_series is not None else pd.Series([30]*len(c))

    # 1. EMA тренд
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    
    # 2. Система голосования
    score = 0
    
    # Короткий тренд (5 свечей = 75 мин)
    if len(c) >= 5:
        if c.iloc[-1] > c.iloc[-5]: score += 1
        else: score -= 1
    
    # Средний тренд (20 свечей = 300 мин)  
    if len(c) >= 20:
        if c.iloc[-1] > c.iloc[-20]: score += 1
        else: score -= 1
    
    # Длинный тренд (40 свечей = 10 часов)
    if len(c) >= 40:
        if c.iloc[-1] > c.iloc[-40]: score += 1
        else: score -= 1
    
    # EMA кроссовер
    if len(c) >= 50:
        if ema20.iloc[-1] > ema50.iloc[-1]: score += 1
        else: score -= 1
    
    # ADX — сила тренда
    current_adx = adx.iloc[-1] if len(adx) > 0 else 25
    if current_adx < 22:
        score = 0  # force sideways if no trend strength
    
    # Определяем режим
    if score >= 2: regime = 'bull'
    elif score <= -2: regime = 'bear'
    else: regime = 'sideways'
    
    return regime, score

def sim_trade(entry, direction, future):
    ent=entry*(1+direction*SLIPPAGE)
    max_pnl=0.0
    for p in future:
        pnl=(p/ent-1) if direction==1 else (ent/p-1)
        max_pnl=max(max_pnl, pnl)
        if max_pnl<0.025:
            if pnl<=-0.015: return -0.015-2*COMMISSION-2*SLIPPAGE, 'sl'
        if max_pnl>=0.05 and pnl<0.05: return 0.05-2*COMMISSION-2*SLIPPAGE, 'tp_5'
        if pnl>=0.05: return 0.05-2*COMMISSION-2*SLIPPAGE, 'tp_5'
        if max_pnl>=0.04 and pnl<0.04: return 0.04-2*COMMISSION-2*SLIPPAGE, 'trail_4'
        if max_pnl>=0.03 and pnl<0.03: return 0.03-2*COMMISSION-2*SLIPPAGE, 'trail_3'
        if max_pnl>=0.025 and pnl<0.025: return 0.025-2*COMMISSION-2*SLIPPAGE, 'trail_25'
    return max_pnl-2*COMMISSION-2*SLIPPAGE, 'end'

def get_ps_regime(dd_level, regime):
    """Размер позиции зависит от режима и просадки."""
    base = 1.0 / TOP_K
    if regime == 'sideways': base *= 0.5  # в боковике вдвое меньше
    if dd_level > 0.10: base *= 0.6
    if dd_level > 0.20: base *= 0.3
    if dd_level > 0.30: base *= 0.1
    return base

# === Загрузка данных ===
gs = pd.Timestamp('2024-10-01'); ge = pd.Timestamp('2026-06-16 23:55')
all_data_raw = {}; HORIZON = None
print('Загрузка 15-мин данных...', flush=True)
for p in pairs:
    df = load_pair(p, gs, ge)
    if df is not None and len(df) >= 10000:
        df15 = resample_15min(df); fdf, hz = features(df15, 48)
        if HORIZON is None: HORIZON = hz
        all_data_raw[p] = fdf

ct = all_data_raw[pairs[0]].index
for df in all_data_raw.values(): ct = ct.intersection(df.index)

rows = []
for p, df in all_data_raw.items():
    df = df.reindex(ct); df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
    df = df.dropna(subset=PRICE_COLS); df['pair'] = p; rows.append(df)
stacked = pd.concat(rows, ignore_index=False).reset_index().rename(columns={'index': 'time'})
excl = set(PRICE_COLS + ['time', 'pair', 'target', 'ema20', 'ema50'])
fcols = [c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]
print(f'Данные: {len(stacked):,} строк, {len(fcols)} признаков, {stacked["pair"].nunique()} пар', flush=True)

# === Бэктест с адаптацией ===
ts = pd.Timestamp('2026-01-01'); te = pd.Timestamp('2026-06-16 23:55')
days = pd.date_range(ts, te, freq='D')

pair_dfs = {p: stacked[stacked['pair']==p].sort_values('time').reset_index(drop=True) for p in pairs}
pair_closes = {p: pair_dfs[p]['close'].values for p in pairs}
pair_times = {p: pair_dfs[p]['time'].values.astype(np.int64) for p in pairs}
pair_adx = {p: pair_dfs[p]['adx'].values for p in pairs}

model = None; last_tr = -999; trades = []; eq = 1.0; peak = 1.0

print('Бэктест с детекцией режима...', flush=True)

for i, day in enumerate(days):
    if i % 30 == 0:
        dd_pct = (peak - eq) / peak * 100
        print(f'  День {i+1}/{len(days)} | EQ: ${eq*20000:,.0f} | DD: {dd_pct:.1f}% | Сделок: {len(trades)}', flush=True)

    dd_level = (peak - eq) / peak

    # === ДЕТЕКЦИЯ РЕЖИМА РЫНКА ===
    # Определяем режим для КАЖДОЙ пары, затем берём среднее
    regime_scores = {}
    for p in pairs:
        idx = np.searchsorted(pair_times[p], day.value) if hasattr(day, 'value') else np.searchsorted(pair_times[p], np.datetime64(day))
        idx = max(idx, 200)  # минимум 200 свечей для стабильности
        if idx >= len(pair_closes[p]): continue
        close_series = pd.Series(pair_closes[p][:idx])
        adx_series = pd.Series(pair_adx[p][:idx]) if idx <= len(pair_adx[p]) else pd.Series([30]*idx)
        regime, score = detect_regime(close_series, adx_series)
        regime_scores[p] = {'regime': regime, 'score': score}

    # Агрегированный режим рынка
    if regime_scores:
        scores = [rs['score'] for rs in regime_scores.values()]
        avg_score = np.mean(scores)
        if avg_score >= 1.5: market_regime = 'bull'
        elif avg_score <= -1.5: market_regime = 'bear'
        else: market_regime = 'sideways'
    else:
        market_regime = 'sideways'; avg_score = 0.0

    # === ОБУЧЕНИЕ МОДЕЛИ ===
    if model is None or (i-last_tr) >= RETRAIN_FREQ_DAYS:
        tr_end = day - pd.Timedelta(days=1); tr_start = pd.Timestamp('2024-10-01')
        mask = (stacked['time'] >= tr_start) & (stacked['time'] <= tr_end)
        tdf = stacked.loc[mask].dropna(subset=fcols + ['target'])
        if len(tdf) >= MIN_TRAIN_ROWS:
            if len(tdf) > 100000: tdf = tdf.sample(100000, random_state=i)
            model = LogisticRegression(max_iter=1000, C=0.5, class_weight='balanced', random_state=42, n_jobs=4)
            model.fit(tdf[fcols].fillna(0).values, tdf['target'].astype(int).values)
            last_tr = i
    if model is None: continue

    # === ТОРГОВЛЯ ===
    for hour in range(0, 24, SIGNAL_FREQ_HOURS):
        st = day + pd.Timedelta(hours=hour); se = st + pd.Timedelta(hours=SIGNAL_FREQ_HOURS)
        mask = (stacked['time'] >= st) & (stacked['time'] < se)
        window = stacked.loc[mask]
        if len(window) < len(pairs): continue

        X = window[fcols].fillna(0).values; proba = model.predict_proba(X)
        idx_1 = list(model.classes_).index(1) if 1 in model.classes_ else 1
        preds = model.classes_[np.argmax(proba, axis=1)]
        conf = np.abs(proba[:, idx_1] - 0.5) * 2
        window = window.copy(); window['prediction'] = preds; window['confidence'] = conf

        # ADX фильтр
        if 'adx' in window.columns: window = window[window['adx'] > 20]
        if len(window) < TOP_K: continue

        # === АДАПТАЦИЯ К РЕЖИМУ ===
        window['regime_score'] = 0.0
        window['regime_ok'] = True
        for idx_row in window.index:
            p = window.loc[idx_row, 'pair']
            if p in regime_scores:
                rs = regime_scores[p]
                window.loc[idx_row, 'regime_score'] = rs['score']
                # Проверка: совпадает ли направление сделки с режимом?
                pred_dir = window.loc[idx_row, 'prediction']
                if market_regime == 'bull' and pred_dir == -1:
                    window.loc[idx_row, 'regime_ok'] = False  # не шортим на бычьем
                elif market_regime == 'bear' and pred_dir == 1:
                    window.loc[idx_row, 'regime_ok'] = False  # не лонгуем на медвежьем
                # В боковике — всё ок, но риск снижен через get_ps_regime

        # Сортируем: сначала те, что совпадают с режимом, потом остальные
        candidates = window[window['regime_ok']].copy()
        if len(candidates) == 0:
            candidates = window.copy()  # если нет совпадений — берём любые

        sel = candidates.sort_values('confidence', ascending=False).head(TOP_K)
        sig_eq = eq; batch = 0.0
        ps = get_ps_regime(dd_level, market_regime)
        if ps == 0.0: continue

        for _, row in sel.iterrows():
            d_ = 1 if row['prediction'] > 0 else -1
            ep = row['close']; et = pd.Timestamp(row['time']); p = row['pair']
            idx = np.searchsorted(pair_times[p], et.value)
            fp = pair_closes[p][idx + 1:]
            if len(fp) < 5: continue
            raw, reason = sim_trade(ep, d_, fp)
            fpnl = raw * LEVERAGE * ps
            batch += fpnl
            trades.append({
                'date': day, 'time': et, 'pair': p, 'direction': d_,
                'confidence': float(row['confidence']),
                'raw_pnl': raw, 'final_pnl': fpnl, 'exit_reason': reason,
                'regime': market_regime, 'regime_score': float(row.get('regime_score', 0)),
                'regime_ok': row.get('regime_ok', True), 'ps': ps,
            })

        if batch != 0.0:
            eq = sig_eq * (1 + batch)
            peak = max(peak, eq)

# === ВЫВОД РЕЗУЛЬТАТОВ ===
tdf = pd.DataFrame(trades)
if len(tdf) == 0: print('\nНет сделок!'); exit()

tdf['month'] = tdf['date'].dt.to_period('M')
INITIAL = 20000.0

print(f'\n{"="*100}')
print(f'  АДАПТИВНАЯ СТРАТЕГИЯ (с детекцией режима)')
print(f'{"="*100}')
print(f'{"Месяц":<10} {"Доход%":>9} {"Сделок":>7} {"Win%":>6} {"/день":>6} {"Сред.%":>9} {"Капитал $":>12}')
print(f'{"-"*62}')
eq_m = 1.0
for mo, grp in tdf.groupby('month'):
    ms = eq_m; win = grp[grp['final_pnl'] > 0]; nd = grp['date'].nunique()
    for _, t in grp.iterrows(): eq_m *= (1 + t['final_pnl'])
    ret = (eq_m / ms - 1) * 100; wr_ = len(win) / len(grp) * 100
    tpd_ = len(grp) / max(nd, 1); apnl = grp['final_pnl'].mean() * 100
    s = '+' if ret >= 0 else ''
    usd = eq_m * INITIAL
    print(f'{str(mo):<10} {s}{ret:>8.2f}% {len(grp):>7} {wr_:>5.1f}% {tpd_:>5.1f} {apnl:>+8.4f}% ${usd:>11,.0f}')

tr_ = (eq - 1) * 100; tt = len(tdf); tw = len(tdf[tdf['final_pnl'] > 0]); twr = tw / tt * 100
nd_total = (te - ts).days; atpd = tt / max(nd_total, 1)
pm = sum(1 for mo, grp in tdf.groupby('month') if grp['final_pnl'].sum() > 0)
nm_ = sum(1 for mo, grp in tdf.groupby('month') if grp['final_pnl'].sum() <= 0)

eq_arr = [1.0]
for _, t in tdf.iterrows(): eq_arr.append(eq_arr[-1] * (1 + t['final_pnl']))
eq_arr = np.array(eq_arr)
peak_arr = np.maximum.accumulate(eq_arr)
dd_arr = (peak_arr - eq_arr) / peak_arr
max_dd = np.max(dd_arr)
max_dd_usd = max_dd * INITIAL

final_usd = eq * INITIAL
profit_usd = (eq - 1) * INITIAL

print(f'{"-"*62}')
print(f'Итого:   {tr_:>+8.2f}% {tt:>7} {twr:>5.1f}% {atpd:>5.1f}')

print(f'\n{"="*70}')
print(f'  ИТОГИ')
print(f'{"="*70}')
print(f'  Стартовый капитал: ${INITIAL:,.0f}')
print(f'  Финальный капитал: ${final_usd:,.2f}')
print(f'  Прибыль: ${profit_usd:,.2f}')
print(f'  Макс просадка: {max_dd*100:.1f}% (${max_dd_usd:,.0f})')
print(f'  Прибыльных месяцев: {pm} из {pm+nm_}')
print(f'  {"✅ ПРИБЫЛЬНО" if tr_ > 0 else "❌ УБЫТОЧНО"}')

# Анализ по режимам
print(f'\n  --- Анализ по режимам рынка ---')
for regime_name, color in [('bull', '🐂'), ('bear', '🐻'), ('sideways', '➡️')]:
    sub = tdf[tdf['regime'] == regime_name]
    if len(sub) > 0:
        wr_sub = len(sub[sub['final_pnl'] > 0]) / len(sub) * 100
        pnl_sub = sub['final_pnl'].sum() * 100
        print(f'  {color} {regime_name}: {len(sub):>4} сделок | WR={wr_sub:.1f}% | доход={pnl_sub:+.2f}%')

# Анализ июня
june = tdf[tdf['month'] == '2026-06']
if len(june) > 0:
    print(f'\n  --- ИЮНЬ 2026 (детально) ---')
    june_regimes = june['regime'].value_counts()
    for regime_name, count in june_regimes.items():
        sub = june[june['regime'] == regime_name]
        wr_sub = len(sub[sub['final_pnl'] > 0]) / len(sub) * 100
        pnl_sub = sub['final_pnl'].sum() * 100
        print(f'    {regime_name:10s}: {count:>3} сделок | WR={wr_sub:.1f}% | доход={pnl_sub:+.2f}%')

    # Первая неделя июня
    june_sorted = june.sort_values('time')
    first_5_days = june_sorted[june_sorted['time'].dt.day <= 5]
    if len(first_5_days) > 0:
        wr_first5 = len(first_5_days[first_5_days['final_pnl'] > 0]) / len(first_5_days) * 100
        pnl_first5 = first_5_days['final_pnl'].sum() * 100
        max_loss_streak = 0; cur_loss = 0
        for _, t in first_5_days.iterrows():
            if t['final_pnl'] <= 0: cur_loss += 1
            else: cur_loss = 0
            max_loss_streak = max(max_loss_streak, cur_loss)
        print(f'    Первые 5 дней июня: {len(first_5_days)} сделок, WR={wr_first5:.1f}%, PnL={pnl_first5:.2f}%')
        print(f'    Макс серия поражений: {max_loss_streak}')
