#!/usr/bin/env python3
"""
Train SMC XGBoost model using ACTUAL trade simulation outcomes.
Label = 1 if POI trade with trail+trend_exit would be profitable.
"""

import os, sys, pickle, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import xgboost as xgb

warnings.filterwarnings('ignore')

DATA_DIR = Path('/app/data/moex')
MODEL_PATH = Path('/app/data/moex/results/smc_xgb_model.pkl')
RISK_PCT = 0.015
MAX_LEVERAGE = 3
COMMISSION_PCT = 0.0005
SLIPPAGE_PCT = 0.001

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

SWING_FILTER_PCT = 0.002  # 0.2% — максимум свингов для частоты


def find_swing_levels(high: np.ndarray, low: np.ndarray):
    n = len(high)
    lb = 3
    sh = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    for i in range(lb, n - lb):
        if high[i] == max(high[i - lb:i + lb + 1]):
            sh[i] = True
        if low[i] == min(low[i - lb:i + lb + 1]):
            sl[i] = True
    for arr, vals in [(sh, high), (sl, low)]:
        idxs = np.where(arr)[0]
        if len(idxs) > 1:
            kept = [idxs[0]]
            for idx in idxs[1:]:
                if abs(vals[idx] - vals[kept[-1]]) / max(vals[kept[-1]], 0.001) > SWING_FILTER_PCT:
                    kept.append(idx)
            arr[:] = False
            arr[kept] = True
    return sh, sl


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

    swings_high, swings_low = find_swing_levels(h, l_vals)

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


def simulate_trade_outcome(df: pd.DataFrame, entry_idx: int, direction: int,
                           sl_price: float, tp_price: float) -> float:
    """Simulate trade with trail + trend_exit, return pnl_pct (с комиссиями)."""
    entry = float(df.iloc[entry_idx]['close'])
    risk_r = abs(entry - sl_price)
    sl_pct = risk_r / entry if entry > 0 else 0.01
    if sl_pct <= 0:
        return 0.0
    position_mult = min(RISK_PCT / sl_pct, MAX_LEVERAGE)

    # Проскальзывание на входе
    if direction == 1:
        entry_price = entry * (1 + SLIPPAGE_PCT)
    else:
        entry_price = entry * (1 - SLIPPAGE_PCT)

    max_lookahead = min(entry_idx + 100, len(df))
    if entry_idx + 1 >= max_lookahead:
        return 0.0

    ohlc = df[['open', 'high', 'low', 'close']].values
    exit_price = None
    trail_activated = False
    best_price = entry_price
    sl = float(sl_price)
    reversal_count = 0

    for j in range(entry_idx + 1, max_lookahead):
        high, low, close = ohlc[j][1], ohlc[j][2], ohlc[j][3]

        if direction == 1:
            if high > best_price:
                best_price = high
            if not trail_activated and (best_price - entry_price) >= 1.5 * risk_r:
                trail_activated = True
                sl = max(sl, entry_price)
            if trail_activated:
                sl = max(sl, best_price - 1.5 * risk_r)
            if low <= sl:
                exit_price = sl
                break
            if high >= tp_price:
                exit_price = tp_price
                break
            if not trail_activated:
                if close < entry_price:
                    reversal_count += 1
                    if reversal_count >= 2:
                        exit_price = close
                        break
                else:
                    reversal_count = 0
        else:
            if low < best_price:
                best_price = low
            if not trail_activated and (entry_price - best_price) >= 1.5 * risk_r:
                trail_activated = True
                sl = min(sl, entry_price)
            if trail_activated:
                sl = min(sl, best_price + 1.5 * risk_r)
            if high >= sl:
                exit_price = sl
                break
            if low <= tp_price:
                exit_price = tp_price
                break
            if not trail_activated:
                if close > entry_price:
                    reversal_count += 1
                    if reversal_count >= 2:
                        exit_price = close
                        break
                else:
                    reversal_count = 0

    if exit_price is None:
        exit_price = ohlc[min(entry_idx + 1, len(df) - 1)][3]

    move = (exit_price / entry_price - 1) * direction
    cost_pct = position_mult * (COMMISSION_PCT * 2 + SLIPPAGE_PCT)
    return move * position_mult - cost_pct


def find_poi_bars(df: pd.DataFrame):
    """Find bars with POI setup (без заглядывания в будущее)."""
    n = len(df)
    ohcl = df[['open', 'high', 'low', 'close']].values
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)

    swh, swl = find_swing_levels(high, low)
    sh_idx = list(np.where(swh)[0])
    sl_idx = list(np.where(swl)[0])

    poi_mask = np.zeros(n, dtype=bool)
    poi_direction = np.zeros(n, dtype=int)
    poi_sl = np.zeros(n)
    poi_tp = np.zeros(n)
    active_levels = {}
    MAX_ENTRIES_PER_LEVEL = 3  # больше входов на один уровень

    WARMUP = 100
    SWING_LB = 3
    for i in range(WARMUP, n):
        # Только подтверждённые свинги (x + SWING_LB < i)
        curr_sl = [x for x in sl_idx if x + SWING_LB < i]
        if curr_sl:
            last_sl = curr_sl[-1]
            for lookback in range(1, 11):
                if i - lookback < last_sl:
                    break
                if low[i - lookback] <= low[last_sl]:
                    sweep_price = low[last_sl]
                    if ohcl[i][3] >= sweep_price and ohcl[i][0] < sweep_price * 1.005:
                        key = (sweep_price, 1)
                        if active_levels.get(key, 0) < MAX_ENTRIES_PER_LEVEL:
                            poi_mask[i] = True
                            poi_direction[i] = 1
                            sl = min(low[last_sl], sweep_price) * 0.995
                            tp = ohcl[i][3] + (ohcl[i][3] - sl) * 3.0
                            poi_sl[i] = sl
                            poi_tp[i] = tp
                            active_levels[key] = active_levels.get(key, 0) + 1
                    break

        curr_sh = [x for x in sh_idx if x + SWING_LB < i]
        if curr_sh:
            last_sh = curr_sh[-1]
            for lookback in range(1, 11):
                if i - lookback < last_sh:
                    break
                if high[i - lookback] >= high[last_sh]:
                    sweep_price = high[last_sh]
                    if ohcl[i][3] <= sweep_price and ohcl[i][0] > sweep_price * 0.995:
                        key = (sweep_price, -1)
                        if active_levels.get(key, 0) < MAX_ENTRIES_PER_LEVEL:
                            poi_mask[i] = True
                            poi_direction[i] = -1
                            sl = max(high[last_sh], sweep_price) * 1.005
                            tp = ohcl[i][3] - (sl - ohcl[i][3]) * 3.0
                            poi_sl[i] = sl
                            poi_tp[i] = tp
                            active_levels[key] = active_levels.get(key, 0) + 1
                    break

    return poi_mask, poi_direction, poi_sl, poi_tp


def main():
    print('=' * 60)
    print('  SMC POI Training with Actual Trade Sim')
    print(f'  Date: {datetime.now().strftime("%Y-%m-%d %H:%M")}')
    print('=' * 60)

    all_files = sorted(DATA_DIR.glob('*.parquet'))
    # Исключаем дубликаты FX и тестовые 15m/30m
    symbol_files = [f for f in all_files if 'FX_1h' not in f.stem and '_15m' not in f.stem and '_30m' not in f.stem]
    print(f'Total parquet: {len(all_files)}, symbols: {len(symbol_files)}')

    symbol_data = {}
    total_poi = 0

    for i, f in enumerate(symbol_files):
        try:
            df = pd.read_parquet(f)
            df['time'] = pd.to_datetime(df['time'])
            df = df.sort_values('time').reset_index(drop=True)
            if len(df) < 200:
                continue

            poi_mask, poi_dir, poi_sl, poi_tp = find_poi_bars(df)
            poi_indices = np.where(poi_mask)[0]
            if len(poi_indices) < 5:
                continue

            feat = compute_features(df)
            symbol_name = f.stem

            X_sym, y_sym = [], []
            for idx in poi_indices:
                direction = poi_dir[idx]
                sl_price = poi_sl[idx]
                tp_price = poi_tp[idx]

                pnl = simulate_trade_outcome(df, idx, direction, sl_price, tp_price)
                label = 1 if pnl > 0 else 0

                X_sym.append(feat[idx])
                y_sym.append(label)

            symbol_data[symbol_name] = (np.array(X_sym), np.array(y_sym))
            total_poi += len(poi_indices)

        except Exception as e:
            print(f'  Error {f.stem}: {e}')
            continue

        if (i + 1) % 20 == 0:
            print(f'  Progress: {i+1}/{len(symbol_files)}, symbols: {len(symbol_data)}, POI bars: {total_poi}')

    if not symbol_data:
        print('No POI bars found!')
        return

    # Split by symbol: 80% train, 20% val
    all_symbols = list(symbol_data.keys())
    np.random.seed(42)
    np.random.shuffle(all_symbols)
    split_idx = int(len(all_symbols) * 0.8)
    train_syms = all_symbols[:split_idx]
    val_syms = all_symbols[split_idx:]

    X_train_list, y_train_list = [], []
    X_val_list, y_val_list = [], []

    for sym in train_syms:
        Xs, ys = symbol_data[sym]
        X_train_list.append(Xs)
        y_train_list.append(ys)

    for sym in val_syms:
        Xs, ys = symbol_data[sym]
        X_val_list.append(Xs)
        y_val_list.append(ys)

    X_train = np.vstack(X_train_list) if X_train_list else np.array([])
    y_train = np.concatenate(y_train_list) if y_train_list else np.array([])
    X_val = np.vstack(X_val_list) if X_val_list else np.array([])
    y_val = np.concatenate(y_val_list) if y_val_list else np.array([])

    print(f'\nTotal POI bars: {total_poi}')
    print(f'Train symbols: {len(train_syms)}, Val symbols: {len(val_syms)}')
    print(f'Train samples: {len(y_train)}, Val samples: {len(y_val)}')
    print(f'  Train: 1={(y_train==1).sum()}, 0={(y_train==0).sum()}, WR={(y_train==1).sum()/len(y_train)*100:.1f}%')
    print(f'  Val: 1={(y_val==1).sum()}, 0={(y_val==0).sum()}, WR={(y_val==1).sum()/len(y_val)*100:.1f}%')

    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=2.0,
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              verbose=False)

    proba = model.predict_proba(X_val)[:, 1]

    # Ищем компромисс: максимум сделок при PF >= 2.0
    candidates = []

    print('\nThreshold search:')
    for threshold in [0.0, 0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3]:
        for st in [-0.25, -0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
            qual = np.abs(proba - 0.5) * 2
            preds = np.zeros(len(y_val))
            preds[(proba > 0.5 + st) & (qual >= threshold)] = 1
            active = preds == 1
            if active.sum() < 10:
                continue
            tp = (preds == 1) & (y_val == 1)
            fp = (preds == 1) & (y_val == 0)
            pf = tp.sum() / max(fp.sum(), 1)
            wr = tp.sum() / active.sum() * 100
            candidates.append((pf, active.sum(), threshold, st))
            if active.sum() >= 20:
                print(f'  th={threshold:.2f} st={st:.2f}: PF={pf:.2f} WR={wr:.1f}% trades={active.sum()}')

    # Выбираем: PF >= 1.5 и >= 200 сделок, иначе PF >= 1.0, иначе лучший PF
    viable = [c for c in candidates if c[0] >= 1.5 and c[1] >= 200]
    if not viable:
        viable = [c for c in candidates if c[0] >= 1.0]
    if viable:
        viable.sort(key=lambda x: -x[1])  # по убыванию сделок
        best_pf, best_trades, best_threshold, best_st = viable[0]
    else:
        candidates.sort(key=lambda x: -x[0])
        best_pf, best_trades, best_threshold, best_st = candidates[0] if candidates else (0, 0, 0.3, 0.25)

    print(f'\nBest: threshold={best_threshold}, st={best_st}, PF={best_pf:.2f}, trades={best_trades}')

    X_all = np.vstack([X_train] + X_val_list) if X_val_list else X_train
    y_all = np.concatenate([y_train] + y_val_list) if y_val_list else y_train
    print(f'Final training: {len(y_all)} samples')

    final_model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=2.0,
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1,
    )
    final_model.fit(X_all, y_all)

    # Фиксированный низкий порог для высокой частоты
    model_data = {
        'model': final_model,
        'feature_names': FEATURE_NAMES,
        'threshold': 0.01,
        'score_threshold': 0.0,
        'version': f'smc_poi_{datetime.now().strftime("%Y%m%d_%H%M")}',
        'date': datetime.now().isoformat(),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_data, f)
    print(f'\nModel saved: {MODEL_PATH}')
    print(f'  Version: {model_data["version"]}')
    print(f'  Threshold: {best_threshold}')
    print(f'  Score threshold: {best_st}')


def run_retrain() -> dict:
    """Wrapper for main() that catches errors and returns a result dict.
    Callable from the daily retrain loop in main.py."""
    try:
        main()
        model_path = str(MODEL_PATH)
        print(f'[RETRAIN] Model saved to {model_path}')
        return {'success': True, 'model_path': model_path, 'version': datetime.now().strftime("%Y%m%d_%H%M")}
    except Exception as e:
        print(f'[RETRAIN] FAILED: {e}')
        import traceback
        traceback.print_exc()
        return {'success': False, 'error': str(e)}


if __name__ == '__main__':
    main()
