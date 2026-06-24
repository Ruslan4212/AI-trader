#!/usr/bin/env python3
"""
Train SMC XGBoost model — 23 features, POI-aware labels.
Usage:
  docker exec ai_quant_backend python3 /app/app/ml/train_smc_model.py
"""

import os, sys, pickle, warnings, gc
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

warnings.filterwarnings('ignore')

DATA_DIR = Path('/app/data/moex')
MODEL_PATH = Path('/app/data/moex/results/smc_xgb_model.pkl')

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

FORWARD_BARS = 5
RET_THRESHOLD = 0.002  # 0.2% minimum move for label


def compute_features(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    feat = np.zeros((n, len(FEATURE_NAMES)))
    fmap = {name: i for i, name in enumerate(FEATURE_NAMES)}
    c = df['close'].values.astype(float)
    h = df['high'].values.astype(float)
    l_vals = df['low'].values.astype(float)
    o = df['open'].values.astype(float)
    v = df['volume'].values.astype(float)

    def fi(name):
        return fmap.get(name)

    idx = fi('ret_1')
    if idx is not None:
        feat[1:, idx] = c[1:] / c[:-1] - 1
    for name, period in [('ret_3', 3), ('ret_5', 5), ('ret_10', 10)]:
        idx = fi(name)
        if idx is not None and n > period:
            feat[period:, idx] = c[period:] / c[:-period] - 1

    lr = np.zeros(n)
    lr[1:] = np.log(c[1:] / c[:-1])
    for name, p in [('vol_5', 5), ('vol_10', 10)]:
        idx = fi(name)
        if idx is not None:
            feat[:, idx] = np.nan_to_num(pd.Series(lr).rolling(p).std().values)

    cr = h - l_vals
    cr_safe = np.where(cr > 0, cr, np.nan)
    for name, calc in [
        ('candle_range_ratio', lambda: cr_safe / np.where(c > 0, c, np.nan)),
        ('body_ratio', lambda: np.abs(c - o) / cr_safe),
        ('upper_wick', lambda: (h - np.maximum(o, c)) / cr_safe),
        ('lower_wick', lambda: (np.minimum(o, c) - l_vals) / cr_safe),
    ]:
        idx = fi(name)
        if idx is not None:
            feat[:, idx] = np.nan_to_num(calc())

    idx = fi('is_bear')
    if idx is not None:
        feat[:, idx] = (c < o).astype(float)

    for name, p in [('vol_ratio_5', 5), ('vol_ratio_20', 20)]:
        idx = fi(name)
        if idx is not None:
            ma = pd.Series(v).rolling(p, min_periods=1).mean().values
            feat[:, idx] = v / np.where(ma > 0, ma, np.nan)
            feat[:, idx] = np.nan_to_num(feat[:, idx], nan=1.0)

    idx = fi('vol_trend')
    if idx is not None:
        v5 = pd.Series(v).rolling(5, min_periods=1).mean().values
        v20 = pd.Series(v).rolling(20, min_periods=1).mean().values
        feat[:, idx] = v5 / np.where(v20 > 0, v20, np.nan)
        feat[:, idx] = np.nan_to_num(feat[:, idx], nan=1.0)

    idx = fi('atr_ratio')
    if idx is not None:
        tr = np.maximum(np.maximum(np.abs(h - l_vals),
                                   np.abs(h - np.roll(c, 1))),
                        np.abs(l_vals - np.roll(c, 1)))
        tr[0] = np.nan
        feat[:, idx] = np.nan_to_num(
            pd.Series(tr).rolling(14, min_periods=1).mean().values / np.where(c > 0, c, np.nan))

    idx = fi('rsi')
    if idx is not None:
        delta = c - np.roll(c, 1)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        ag = pd.Series(gain).ewm(alpha=1/14, adjust=False).mean().values
        al = pd.Series(loss).ewm(alpha=1/14, adjust=False).mean().values
        feat[:, idx] = np.nan_to_num(100 - 100 / (1 + ag / np.where(al > 0, al, np.nan)), nan=50.0)

    idx = fi('price_position_20')
    if idx is not None:
        h20 = pd.Series(h).rolling(20, min_periods=1).max().values
        l20 = pd.Series(l_vals).rolling(20, min_periods=1).min().values
        rng = h20 - l20
        feat[:, idx] = np.where(rng > 0, (c - l20) / rng, 0.5)

    # Swing labels
    def find_swings(hv, lv):
        n = len(hv)
        lb = 3
        sh = np.zeros(n, dtype=bool)
        sl = np.zeros(n, dtype=bool)
        for i in range(lb, n - lb):
            if hv[i] == max(hv[i - lb:i + lb + 1]):
                sh[i] = True
            if lv[i] == min(lv[i - lb:i + lb + 1]):
                sl[i] = True
        return sh, sl

    swings_high, swings_low = find_swings(h, l_vals)

    idx = fi('is_swing_high')
    if idx is not None:
        feat[:, idx] = swings_high.astype(float)

    idx = fi('is_swing_low')
    if idx is not None:
        feat[:, idx] = swings_low.astype(float)

    idx = fi('hh_break')
    if idx is not None:
        h20 = pd.Series(h).rolling(20, min_periods=1).max().values
        feat[1:, idx] = (c[1:] > h20[:-1]).astype(float)

    idx = fi('ll_break')
    if idx is not None:
        l20 = pd.Series(l_vals).rolling(20, min_periods=1).min().values
        feat[1:, idx] = (c[1:] < l20[:-1]).astype(float)

    idx = fi('rsi_slope')
    if idx is not None:
        delta = c - np.roll(c, 1)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        ag = pd.Series(gain).ewm(alpha=1/14, adjust=False).mean().values
        al = pd.Series(loss).ewm(alpha=1/14, adjust=False).mean().values
        rsi = np.nan_to_num(100 - 100 / (1 + ag / np.where(al > 0, al, np.nan)), nan=50.0)
        rsi_slope = np.zeros(n)
        rsi_slope[3:] = (rsi[3:] - rsi[:-3]) / 3
        feat[:, idx] = np.nan_to_num(rsi_slope)

    idx = fi('hour')
    if idx is not None:
        if 'time' in df.columns:
            feat[:, idx] = pd.to_datetime(df['time']).dt.hour.astype(float)

    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    return feat


def create_labels(df: pd.DataFrame) -> np.ndarray:
    """Create labels: 1=SHORT, -1=LONG, 0=neutral, based on forward return."""
    c = df['close'].values.astype(float)
    n = len(c)
    labels = np.zeros(n, dtype=int)
    for i in range(n - FORWARD_BARS):
        fwd_ret = c[i + FORWARD_BARS] / c[i] - 1
        if fwd_ret > RET_THRESHOLD:
            labels[i] = -1  # LONG
        elif fwd_ret < -RET_THRESHOLD:
            labels[i] = 1   # SHORT
        else:
            labels[i] = 0   # neutral
    return labels


def main():
    print('=' * 60)
    print('  SMC XGBoost Training Pipeline')
    print(f'  Date: {datetime.now().strftime("%Y-%m-%d %H:%M")}')
    print('=' * 60)

    symbol_files = sorted(DATA_DIR.glob('*.parquet'))
    print(f'\nSymbols: {len(symbol_files)}')

    all_features = []
    all_labels = []
    symbol_count = 0

    for i, f in enumerate(symbol_files):
        try:
            df = pd.read_parquet(f)
            df['time'] = pd.to_datetime(df['time'])
            df = df.sort_values('time').reset_index(drop=True)
            if len(df) < 200:
                continue
            feat = compute_features(df)
            labels = create_labels(df)
            # Filter neutral labels
            mask = labels != 0
            if mask.sum() < 10:
                continue
            all_features.append(feat[mask])
            all_labels.append(labels[mask])
            symbol_count += 1
        except Exception as e:
            print(f'  Error {f.stem}: {e}')
            continue

        if (i + 1) % 20 == 0:
            print(f'  Progress: {i+1}/{len(symbol_files)}, symbols: {symbol_count}, samples: {sum(len(l) for l in all_labels)}')

    if not all_labels:
        print('No training data!')
        return

    X = np.vstack(all_features)
    y = np.hstack(all_labels)
    # Binary labels: 1=SHORT, 0=LONG
    y_bin = (y == 1).astype(int)
    print(f'\nTraining samples: {len(y_bin)}')
    print(f'  SHORT (1): {(y_bin==1).sum()}, LONG (0): {(y_bin==0).sum()}')
    print(f'  Ratio SHORT/LONG: {(y_bin==1).sum()/((y_bin==0).sum() or 1):.2f}')

    split = int(len(y_bin) * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y_bin[:split], y_bin[split:]
    print(f'Train: {len(y_train)}, Val: {len(y_val)}')

    # Train model
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    proba = model.predict_proba(X_val)
    # proba[:, 1] = probability of SHORT (class 1)
    short_proba = proba[:, 1]

    best_pf = 0
    best_threshold = 0.3
    best_st = 0.25

    for threshold in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        for st in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]:
            preds = np.zeros(len(y_val))
            # SHORT: proba > 0.5 + st with confidence > threshold
            short_qual = (short_proba - 0.5) * 2
            preds[(short_proba > 0.5 + st) & (short_qual > threshold)] = 1  # SHORT
            # LONG: proba < 0.5 - st (i.e., 1-proba > 0.5 + st)
            long_qual = (1 - short_proba - 0.5) * 2  # same as (0.5 - short_proba) * 2
            preds[(short_proba < 0.5 - st) & (long_qual > threshold)] = 0  # LONG

            mask = preds != -1  # preds is 0 or 1 (or -1 as flag)
            # Re-map: keep only entries where we have a prediction
            active = (preds == 1) | (preds == 0)
            if active.sum() < 10:
                continue
            tp = ((preds == 1) & (y_val == 1)).sum()
            fp = ((preds == 1) & (y_val == 0)).sum()
            tn = ((preds == 0) & (y_val == 0)).sum()
            fn = ((preds == 0) & (y_val == 1)).sum()
            pf = (tp / max(fp, 1)) if fp > 0 else float('inf')
            wr = ((tp + tn) / active.sum() * 100) if active.sum() > 0 else 0
            trades = active.sum()

            if pf > best_pf:
                best_pf = pf
                best_threshold = threshold
                best_st = st
                print(f'  threshold={threshold}, st={st}: PF={pf:.2f}, WR={wr:.1f}%, trades={trades}')

    print(f'\nBest: threshold={best_threshold}, st={best_st}, PF={best_pf:.2f}')

    final_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1,
    )
    final_model.fit(X, y_bin)

    model_data = {
        'model': final_model,
        'feature_names': FEATURE_NAMES,
        'threshold': best_threshold,
        'score_threshold': best_st,
        'version': f'smc_retrain_{datetime.now().strftime("%Y%m%d_%H%M")}',
        'date': datetime.now().isoformat(),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_data, f)
    print(f'\nModel saved: {MODEL_PATH}')
    print(f'  Version: {model_data["version"]}')
    print(f'  Features: {len(FEATURE_NAMES)}')
    print(f'  Threshold: {best_threshold}')
    print(f'  Score threshold: {best_st}')


if __name__ == '__main__':
    main()
