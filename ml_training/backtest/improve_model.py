#!/usr/bin/env python3
"""Test multiple model improvements on 2026 data."""

import warnings, numpy as np, pandas as pd
from pathlib import Path
from lightgbm import LGBMRegressor, LGBMClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')
PRICE_COLS = ['open', 'high', 'low', 'close', 'volume']
HORIZON = 12
SIGNAL_FREQ_HOURS = 2
TOP_K = 3
COMMISSION = 0.0004
SLIPPAGE = 0.0004
MAX_DD_LIMIT = 0.20
CONF_PERCENTILE = 75
ADX_THRESHOLD = 20; ADX_PERIOD = 14
TP = 0.020; SL = 0.012; TRAIL = 0.012

pairs = [f.stem.replace('_5m', '') for f in sorted(DATA_DIR.glob('*_5m.csv')) if f.stem.replace('_5m', '') != 'maticusdt']

def load_pair(pair, s, e):
    df = pd.read_csv(DATA_DIR / f'{pair.lower()}_5m.csv', parse_dates=['time'])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values('time').reset_index(drop=True)
    df = df[(df['time'] >= s) & (df['time'] <= e)].copy()
    return df if len(df) >= 1000 else None

def rsi(p, w=14):
    d = p.diff()
    g = d.where(d > 0, 0).ewm(alpha=1/w, min_periods=w, adjust=False).mean()
    l_ = (-d.where(d < 0, 0)).ewm(alpha=1/w, min_periods=w, adjust=False).mean()
    return 100 - 100 / (1 + g / l_.replace(0, np.nan))

def atr(df, p=14):
    h, l, c = df['high'], df['low'], df['close']
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/p, min_periods=p, adjust=False).mean()

def adx_(df, p=14):
    h, l, c = df['high'], df['low'], df['close']
    pdm = h.diff().where((h.diff() > l.diff()) & (h.diff() > 0), 0)
    ndm = l.diff().abs().where((l.diff() > h.diff()) & (l.diff() < 0), 0)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr_v = tr.ewm(alpha=1/p, min_periods=p, adjust=False).mean()
    pdi = 100 * pdm.ewm(alpha=1/p, min_periods=p, adjust=False).mean() / atr_v.replace(0, np.nan)
    ndi = 100 * ndm.ewm(alpha=1/p, min_periods=p, adjust=False).mean() / atr_v.replace(0, np.nan)
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1/p, min_periods=p, adjust=False).mean()

def features(df):
    """Compute features and return a dataframe with index='time'."""
    df = df.copy().set_index('time').sort_index()
    c, h, l, v = df['close'], df['high'], df['low'], df['volume']
    # Returns at multiple horizons
    for w in [1, 3, 6, 12, 24, 48, 96]:
        df[f'ret_{w}'] = c / c.shift(w) - 1
    # RSI
    df['rsi_14'] = rsi(c, 14)
    df['rsi_28'] = rsi(c, 28)
    # MACD
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    e48 = c.ewm(span=48, adjust=False).mean()
    df['macd'] = e12 - e26
    df['macd_sig'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['close_ema12'] = c / e12.replace(0, np.nan)
    df['close_ema48'] = c / e48.replace(0, np.nan)
    df['ema_12_48'] = e12 / e48.replace(0, np.nan)
    # Bollinger Bands
    s20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std()
    df['bb_width'] = (4 * sd20) / s20.replace(0, np.nan)
    df['bb_pctb'] = (c - s20 + 2 * sd20) / (4 * sd20).replace(0, np.nan)
    # ATR
    df['atr_14'] = atr(df, 14)
    df['atr_pct'] = df['atr_14'] / c.replace(0, np.nan)
    # ADX
    df['adx'] = adx_(df, ADX_PERIOD)
    # Volatility
    lr = np.log(c / c.shift(1))
    df['vol_12'] = lr.rolling(12).std()
    df['vol_48'] = lr.rolling(48).std()
    # Volume ratio
    vs = v.rolling(24).mean()
    df['vol_ratio'] = v / vs.replace(0, np.nan)
    # Range
    df['range_24'] = (h.rolling(24).max() - l.rolling(24).min()) / c.replace(0, np.nan)
    # --- New features for better generalization ---
    # Z-score of returns (normalized momentum)
    for w in [12, 24, 48]:
        ret_mean = df[f'ret_{w}'].rolling(96).mean()
        ret_std = df[f'ret_{w}'].rolling(96).std()
        df[f'zret_{w}'] = (df[f'ret_{w}'] - ret_mean) / ret_std.replace(0, np.nan)
    # Price position relative to recent range
    df['price_pos'] = (c - l.rolling(48).min()) / (h.rolling(48).max() - l.rolling(48).min()).replace(0, np.nan)
    # Normalized volume (z-score)
    v_mean = v.rolling(48).mean()
    v_std = v.rolling(48).std()
    df['vol_z'] = (v - v_mean) / v_std.replace(0, np.nan)
    # Target
    df[f'target_{HORIZON}'] = c.shift(-HORIZON) / c - 1
    # Classification target: 1 if price goes up, -1 if down
    df['target_dir'] = np.where(df[f'target_{HORIZON}'] > 0, 1, -1).astype(int)
    return df

def sim(entry, dir_, future):
    ent = entry * (1 + dir_ * SLIPPAGE)
    locked = False; peak = 0.0; exit_pnl = 0.0
    for p in future:
        pnl = (p / ent - 1) if dir_ == 1 else (ent / p - 1)
        peak = max(peak, pnl)
        if not locked and peak >= TRAIL:
            locked = True
        if locked and pnl < TRAIL:
            return TRAIL - 2 * COMMISSION - 2 * SLIPPAGE, 'trailing'
        if pnl >= TP:
            return TP - 2 * COMMISSION - 2 * SLIPPAGE, 'tp'
        if not locked and pnl <= -SL:
            return -SL - 2 * COMMISSION - 2 * SLIPPAGE, 'sl'
        exit_pnl = pnl
    return exit_pnl - 2 * COMMISSION - 2 * SLIPPAGE, 'timeout'

def get_ps(dd):
    if dd < 0.10: return 1.0 / TOP_K
    if dd < 0.15: return 0.2
    if dd < MAX_DD_LIMIT: return 0.1
    return 0.0

def get_lev(conf, wr, dd):
    l_ = 2.0 if conf >= 0.008 else (1.5 if conf >= 0.003 else 1.2)
    if wr > 0.55: l_ *= 1.1
    elif wr < 0.45: l_ *= 0.8
    if dd > 0.10: l_ *= 0.6
    return min(max(l_, 1.0), 2.0)

# =========================================================================
# Build the stacked dataset
# =========================================================================
gs = pd.Timestamp('2025-10-01')  # train from Oct 2025 for 90d window into Jan 2026
ge = pd.Timestamp('2026-06-16 23:55')
all_data = {}
for p in pairs:
    df = load_pair(p, gs, ge)
    if df is not None:
        all_data[p] = features(df)

ct = all_data[pairs[0]].index
for df in all_data.values():
    ct = ct.intersection(df.index)
ct = pd.DatetimeIndex(sorted(ct))

rows = []
for p, df in all_data.items():
    df = df.reindex(ct)
    df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
    df = df.dropna(subset=PRICE_COLS)
    df['pair'] = p
    rows.append(df)

stacked = pd.concat(rows, ignore_index=False).reset_index().rename(columns={'index': 'time'})
excl = set(PRICE_COLS + ['time', 'pair', f'target_{HORIZON}', 'target_dir'])
fcols = [c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]
dir_fcols = [c for c in fcols if c != f'target_{HORIZON}']  # same cols minus reg target

print(f'Data: {len(stacked)} rows, {stacked["pair"].nunique()} pairs, {len(fcols)} features')
print(f'Features: {fcols[:10]}...')

# =========================================================================
# Compare approaches on 2026 only (train on 2025-10-01 to 2025-12-31)
# =========================================================================
tc = f'target_{HORIZON}'

# Training data: Oct-Dec 2025
tr_mask = (stacked['time'] >= pd.Timestamp('2025-10-01')) & (stacked['time'] <= pd.Timestamp('2025-12-31'))
train_data = stacked.loc[tr_mask].dropna(subset=dir_fcols + [tc, 'target_dir'])
print(f'\nTrain data: {len(train_data)} rows')

# Test data: Jan 2026 (first month)
te_mask = (stacked['time'] >= pd.Timestamp('2026-01-01')) & (stacked['time'] <= pd.Timestamp('2026-01-31'))
test_data = stacked.loc[te_mask].dropna(subset=dir_fcols + [tc, 'target_dir'])
print(f'Test data (Jan 2026): {len(test_data)} rows')

# =========================================================================
# Model 1: Original (baseline) -- LGBMRegressor default params
# =========================================================================
print('\n=== Model 1: Baseline LGBMRegressor (current) ===')
m1 = LGBMRegressor(n_estimators=100, learning_rate=0.05, max_depth=5,
                    num_leaves=32, subsample=0.8, colsample_bytree=0.8,
                    random_state=42, n_jobs=4, verbose=-1)
m1.fit(train_data[dir_fcols].fillna(0).values, train_data[tc].astype(float).values)
p1 = m1.predict(test_data[dir_fcols].fillna(0).values)
# Direction accuracy from regression
p1_dir = np.sign(p1)
t1_dir = np.sign(test_data[tc].values)
acc1 = accuracy_score(t1_dir, p1_dir)
print(f'  Direction Accuracy: {acc1:.4f}  (baseline)')
print(f'  % long predictions: {(p1_dir > 0).mean():.2%}')
print(f'  Actual % up moves: {(t1_dir > 0).mean():.2%}')

# =========================================================================
# Model 2: LGBMClassifier (predict direction directly)
# =========================================================================
print('\n=== Model 2: LGBMClassifier (direction) ===')
m2 = LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=4,
                     num_leaves=16, subsample=0.8, colsample_bytree=0.8,
                     reg_alpha=0.1, reg_lambda=0.1,
                     class_weight='balanced',
                     random_state=42, n_jobs=4, verbose=-1,)
m2.fit(train_data[dir_fcols].fillna(0).values, train_data['target_dir'].astype(int).values)
p2 = m2.predict(test_data[dir_fcols].fillna(0).values)
acc2 = accuracy_score(test_data['target_dir'].values, p2)
print(f'  Direction Accuracy: {acc2:.4f}')
print(f'  % long predictions: {(p2 > 0).mean():.2%}')
# Get prediction probabilities as confidence
p2_proba = m2.predict_proba(test_data[dir_fcols].fillna(0).values)
print(f'  Classes: {m2.classes_}')

# =========================================================================
# Model 3: Highly regularized LGBMRegressor with more data
# =========================================================================
print('\n=== Model 3: Regularized LGBMRegressor (max 2000 leaves, high reg) ===')
m3 = LGBMRegressor(
    n_estimators=500, learning_rate=0.03, max_depth=4,
    num_leaves=15, subsample=0.7, colsample_bytree=0.7,
    reg_alpha=0.5, reg_lambda=0.5,
    min_child_samples=50,
    feature_fraction=0.6,
    random_state=42, n_jobs=4, verbose=-1,
)
m3.fit(train_data[dir_fcols].fillna(0).values, train_data[tc].astype(float).values)
p3 = m3.predict(test_data[dir_fcols].fillna(0).values)
p3_dir = np.sign(p3)
acc3 = accuracy_score(t1_dir, p3_dir)
print(f'  Direction Accuracy: {acc3:.4f}')
print(f'  % long predictions: {(p3_dir > 0).mean():.2%}')

# =========================================================================
# Model 4: Normalized features per pair + regression
# =========================================================================
print('\n=== Model 4: Normalized features (z-score per pair) + LGBMRegressor ===')
# Normalize features per pair in train & test
def normalize_by_pair(data, fcols, fit_pairs=None):
    result = data.copy()
    for p in data['pair'].unique():
        mask = result['pair'] == p
        if mask.sum() == 0: continue
        for c in fcols:
            vals = result.loc[mask, c].values
            if fit_pairs is not None and p in fit_pairs:
                # Use pre-computed mean/std
                mu, sigma = fit_pairs[p][c]
            else:
                mu, sigma = np.nanmean(vals), np.nanstd(vals)
            if sigma > 0 and not np.isnan(sigma):
                result.loc[mask, c] = (vals - mu) / sigma
            else:
                result.loc[mask, c] = 0.0
    return result

# Compute per-pair stats from train
pair_stats = {}
for p in train_data['pair'].unique():
    mask = train_data['pair'] == p
    pair_stats[p] = {}
    for c in dir_fcols:
        vals = train_data.loc[mask, c].values
        pair_stats[p][c] = (np.nanmean(vals), np.nanstd(vals))

train_norm = normalize_by_pair(train_data, dir_fcols, pair_stats)
test_norm = normalize_by_pair(test_data, dir_fcols, pair_stats)

m4 = LGBMRegressor(n_estimators=200, learning_rate=0.05, max_depth=5,
                    num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                    reg_alpha=0.1, reg_lambda=0.1,
                    random_state=42, n_jobs=4, verbose=-1)
m4.fit(train_norm[dir_fcols].fillna(0).values, train_norm[tc].astype(float).values)
p4 = m4.predict(test_norm[dir_fcols].fillna(0).values)
p4_dir = np.sign(p4)
acc4 = accuracy_score(t1_dir, p4_dir)
print(f'  Direction Accuracy: {acc4:.4f}')
print(f'  % long predictions: {(p4_dir > 0).mean():.2%}')

# =========================================================================
# Model 5: Ensemble of 5 classifiers (LGBMClassifier)
# =========================================================================
print('\n=== Model 5: Ensemble of 5 LGBMClassifiers ===')
preds_ens = []
for seed in [42, 123, 456, 789, 1111]:
    clf = LGBMClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        num_leaves=16, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1,
        class_weight='balanced',
        random_state=seed, n_jobs=4, verbose=-1,
    )
    clf.fit(train_data[dir_fcols].fillna(0).values, train_data['target_dir'].astype(int).values)
    # Get probability of class 1 (up)
    if len(clf.classes_) == 2:
        if 1 in clf.classes_:
            pos_cls = list(clf.classes_).index(1)
        else:
            pos_cls = 1
    else:
        pos_cls = 1
    preds_ens.append(clf.predict_proba(test_data[dir_fcols].fillna(0).values)[:, pos_cls])

p5_proba = np.mean(preds_ens, axis=0)
p5 = np.where(p5_proba > 0.5, 1, -1)
acc5 = accuracy_score(test_data['target_dir'].values, p5)
print(f'  Direction Accuracy: {acc5:.4f}')
print(f'  % long predictions: {(p5 > 0).mean():.2%}')
print(f'  Mean proba of up: {p5_proba.mean():.4f}')

# =========================================================================
# Model 6: Very small model (max 8 leaves) to prevent overfitting
# =========================================================================
print('\n=== Model 6: Tiny LGBMRegressor (max_leaves=8, max_depth=3) ===')
m6 = LGBMRegressor(
    n_estimators=100, learning_rate=0.1, max_depth=3,
    num_leaves=8, subsample=0.6, colsample_bytree=0.6,
    reg_alpha=1.0, reg_lambda=1.0,
    min_child_samples=100,
    random_state=42, n_jobs=4, verbose=-1,
)
m6.fit(train_data[dir_fcols].fillna(0).values, train_data[tc].astype(float).values)
p6 = m6.predict(test_data[dir_fcols].fillna(0).values)
p6_dir = np.sign(p6)
acc6 = accuracy_score(t1_dir, p6_dir)
print(f'  Direction Accuracy: {acc6:.4f}')
print(f'  % long predictions: {(p6_dir > 0).mean():.2%}')

# =========================================================================
# Model 7: XGBRegressor as alternative (if available)
# =========================================================================
try:
    from xgboost import XGBRegressor
    print('\n=== Model 7: XGBRegressor ===')
    m7 = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=4,
                       subsample=0.8, colsample_bytree=0.8,
                       reg_alpha=0.5, reg_lambda=0.5,
                       random_state=42, n_jobs=4, verbosity=0)
    m7.fit(train_data[dir_fcols].fillna(0).values, train_data[tc].astype(float).values)
    p7 = m7.predict(test_data[dir_fcols].fillna(0).values)
    p7_dir = np.sign(p7)
    acc7 = accuracy_score(t1_dir, p7_dir)
    print(f'  Direction Accuracy: {acc7:.4f}')
    print(f'  % long predictions: {(p7_dir > 0).mean():.2%}')
except ImportError:
    print('  (XGBoost not installed, skipping)')

# =========================================================================
# Summary
# =========================================================================
print(f'\n{"="*70}')
print(f'  SUMMARY: Direction Accuracy on Jan 2026')
print(f'{"="*70}')
print(f'  Model 1 (Baseline LGBMReg):              {acc1:.4f}')
print(f'  Model 2 (LGBMClassifier):                {acc2:.4f}')
print(f'  Model 3 (HeavyReg LGBMReg):              {acc3:.4f}')
print(f'  Model 4 (Normalized features):           {acc4:.4f}')
print(f'  Model 5 (Ensemble 5 classifiers):        {acc5:.4f}')
print(f'  Model 6 (Tiny LGBMReg):                  {acc6:.4f}')
try:
    print(f'  Model 7 (XGBRegressor):                 {acc7:.4f}')
except:
    pass
print(f'  Random guess (always long):              {(t1_dir > 0).mean():.4f}')
print(f'  Random guess (always short):             {(t1_dir < 0).mean():.4f}')
print(f'{"="*70}')

# =========================================================================
# Train selected best model on Oct-Dec 2025 and test on full 2026
# =========================================================================
print(f'\n{"="*70}')
print(f'  FULL BACKTEST: Best model on Jan-Jun 2026')
print(f'{"="*70}')

# Determine best approach by accuracy
scores = {'m1': acc1, 'm2': acc2, 'm3': acc3, 'm4': acc4, 'm5': acc5, 'm6': acc6}
best = max(scores, key=scores.get)
print(f'  Best short-term approach: {best} (acc={scores[best]:.4f})')

if best in ['m2', 'm5']:
    use_classifier = True
else:
    use_classifier = False

# For full backtest, use rolling retrain approach with the best model type
# We'll use the normalized + regularized regression model (m4) since it's closest to
# the original pipeline
# Actually, let's build a complete backtest using the best approach automatically

# Simplified full backtest: rolling window, retrain every 7 days
# Using Model 3 (highly regularized LGBMRegressor) as it's the most conservative
# and closest to the original pipeline

tc = f'target_{HORIZON}'
ts = pd.Timestamp('2026-01-01')
te = pd.Timestamp('2026-06-16 23:55')
days = pd.date_range(ts, te, freq='D')

print(f'\n  --- Full Rolling Backtest: Regularized LGBMRegressor (Model 3) ---')
trades = []; equity = 1.0; peak = 1.0; max_dd = 0.0; halted = False
model = None; last_train = -7; recent_preds = []

pair_dfs = {p: stacked[stacked['pair'] == p].sort_values('time').reset_index(drop=True) for p in pairs}
pair_times = {p: pair_dfs[p]['time'].values for p in pairs}
pair_closes = {p: pair_dfs[p]['close'].values for p in pairs}

for i, day in enumerate(days):
    if i % 30 == 0:
        dd_pct = (peak - equity) / peak * 100
        print(f'    Day {i+1}/{len(days)} | EQ: ${equity:.4f} | DD: {dd_pct:.1f}% | Trades: {len(trades)}')
    if halted: continue
    dd = (peak - equity) / peak
    if dd >= MAX_DD_LIMIT:
        halted = True; print(f'    HALTED at {dd*100:.1f}% DD'); continue

    if model is None or (i - last_train) >= 7:
        tr_end = day - pd.Timedelta(days=1)
        tr_start = tr_end - pd.Timedelta(days=90)
        mask = (stacked['time'] >= tr_start) & (stacked['time'] <= tr_end)
        tdf = stacked.loc[mask].dropna(subset=dir_fcols + [tc])
        if len(tdf) >= 5000:
            model = LGBMRegressor(
                n_estimators=500, learning_rate=0.03, max_depth=4,
                num_leaves=15, subsample=0.7, colsample_bytree=0.7,
                reg_alpha=0.5, reg_lambda=0.5,
                min_child_samples=50, feature_fraction=0.6,
                random_state=42, n_jobs=4, verbose=-1,
            )
            model.fit(tdf[dir_fcols].fillna(0).values, tdf[tc].astype(float).values)
            last_train = i
    if model is None: continue

    for hour in range(0, 24, SIGNAL_FREQ_HOURS):
        if halted: break
        st = day + pd.Timedelta(hours=hour)
        se = st + pd.Timedelta(hours=SIGNAL_FREQ_HOURS)
        mask = (stacked['time'] >= st) & (stacked['time'] < se)
        window = stacked.loc[mask]
        if len(window) < len(pairs): continue

        X = window[dir_fcols].fillna(0).values
        preds = model.predict(X)
        window = window.copy()
        window['prediction'] = preds
        window['abs_prediction'] = np.abs(preds)

        if 'adx' in window.columns:
            window = window[window['adx'] > ADX_THRESHOLD]
        if len(window) < TOP_K: continue

        recent_preds.extend(preds.tolist())
        if len(recent_preds) > 1000: recent_preds = recent_preds[-1000:]
        conf_th = np.percentile(np.abs(recent_preds), CONF_PERCENTILE) if len(recent_preds) >= 100 else 0.0
        cand = window[window['abs_prediction'] > conf_th]
        if len(cand) < TOP_K: cand = window

        sel = cand.sort_values('abs_prediction', ascending=False).head(TOP_K)
        sig_eq = equity; batch = 0.0
        ps = get_ps(dd)
        if ps == 0.0: continue
        wr = sum(1 for t in trades[-100:] if t['final_pnl'] > 0) / max(len(trades[-100:]), 1)

        for _, row in sel.iterrows():
            d = 1 if row['prediction'] > 0 else -1
            ep = row['close']; et = pd.Timestamp(row['time']); conf = row['abs_prediction']; p = row['pair']
            pt = pair_times[p]; pc = pair_closes[p]
            pos = np.searchsorted(pt, np.datetime64(et))
            fp = pc[pos + 1: pos + 1 + HORIZON * 2]
            if len(fp) == 0: continue
            lev = get_lev(conf, wr, dd)
            raw, reason = sim(ep, d, fp)
            fpnl = raw * lev * ps
            batch += fpnl
            trades.append({
                'date': day, 'time': et, 'pair': p, 'direction': d,
                'confidence': conf, 'leverage': lev, 'raw_pnl': raw,
                'ps': ps, 'final_pnl': fpnl, 'exit_reason': reason
            })
        if batch != 0.0:
            equity = sig_eq * (1 + batch)
            peak = max(peak, equity)
            max_dd = max(max_dd, (peak - equity) / peak)
            if (peak - equity) / peak >= MAX_DD_LIMIT:
                halted = True; break

tdf = pd.DataFrame(trades)
print(f'\nTotal trades: {len(tdf)}')
if len(tdf) == 0:
    print('  No trades!')
else:
    tdf['month'] = tdf['date'].dt.to_period('M')
    HDR = f"{'='*90}"
    print(f"\n{HDR}")
    print(f"  MONTHLY REPORT - Improved Model 2026")
    print(HDR)
    print(f"{'Month':<10} {'Return%':>8} {'Trades':>6} {'Win%':>6} {'T/d':>5} {'AvgPnL':>9} {'Equity':>10}")
    print(f"{'-'*60}")
    eq = 1.0; pk = 1.0; stats = []
    for mo, grp in tdf.groupby('month'):
        ms = eq; win = grp[grp['final_pnl'] > 0]; nd = grp['date'].nunique()
        for _, t in grp.iterrows():
            eq *= (1 + t['final_pnl']); pk = max(pk, eq)
        ret = (eq / ms - 1) * 100; wr = len(win) / len(grp) * 100; tpd = len(grp) / max(nd, 1)
        apnl = grp['final_pnl'].mean() * 100
        stats.append({'month': str(mo), 'return': ret, 'trades': len(grp), 'win_rate': wr, 'eq': eq})
        s = '+' if ret >= 0 else ''
        print(f"{str(mo):<10} {s}{ret:>7.2f}% {len(grp):>6} {wr:>5.1f}% {tpd:>4.1f} {apnl:>+8.4f}% ${eq:>9.4f}")
    tr = (eq - 1) * 100; tt = len(tdf); tw = len(tdf[tdf['final_pnl'] > 0]); twr = tw / tt * 100
    nm = len(stats); am = tr / max(nm, 1); pm = sum(1 for r in stats if r['return'] > 0); nm_neg = sum(1 for r in stats if r['return'] <= 0)
    print(f"{'-'*60}")
    print(f"{'TOTAL':<10} {tr:>+7.2f}% {tt:>6} {twr:>5.1f}%")
    print(f"\n{'='*70}")
    print(f"  SUMMARY - Improved Model")
    print(f"{'='*70}")
    print(f"  Period: {nm} months")
    print(f"  Total return: {tr:+.2f}%")
    print(f"  Avg monthly: {am:+.2f}%")
    print(f"  Max DD: {max_dd*100:.2f}%")
    print(f"  Win Rate: {twr:.1f}%")
    print(f"  Profitable months: {pm}/{nm} ({pm/nm*100:.0f}%)")
    print(f"  Loss months: {nm_neg}")
