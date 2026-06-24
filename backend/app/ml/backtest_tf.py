#!/usr/bin/env python3
"""Backtest SMC POI + XGBoost on specified timeframe (15m/30m)."""

import sys, json, pickle, warnings
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

TF = sys.argv[1] if len(sys.argv) > 1 else '15m'
DATA_DIR = Path('/app/data/moex')
SWING_FILTER_PCT = 0.002
RISK_PCT = 0.025
MAX_LEVERAGE = 5
COMMISSION_PCT = 0.0005
SLIPPAGE_PCT = 0.001

with open(DATA_DIR / 'results/smc_xgb_model.pkl', 'rb') as f:
    model = pickle.load(f)['model']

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
fmap = {n: i for i, n in enumerate(FEATURE_NAMES)}


def find_swing_levels(high, low):
    n, lb = len(high), 3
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


def compute_features(df):
    n = len(df)
    feat = np.zeros((n, len(FEATURE_NAMES)))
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
        ag = pd.Series(gain).ewm(alpha=1 / 14, adjust=False).mean().values
        al = pd.Series(loss).ewm(alpha=1 / 14, adjust=False).mean().values
        feat[:, idx] = np.nan_to_num(100 - 100 / (1 + ag / np.where(al > 0, al, np.nan)), nan=50.0)

    idx = fi('price_position_20')
    if idx is not None:
        h20 = pd.Series(h).rolling(20, min_periods=1).max().values
        l20 = pd.Series(l_vals).rolling(20, min_periods=1).min().values
        rng = h20 - l20
        feat[:, idx] = np.where(rng > 0, (c - l20) / rng, 0.5)

    swh, swl = find_swing_levels(h, l_vals)
    idx = fi('is_swing_high')
    if idx is not None:
        feat[:, idx] = swh.astype(float)
    idx = fi('is_swing_low')
    if idx is not None:
        feat[:, idx] = swl.astype(float)

    idx = fi('hh_break')
    if idx is not None:
        h20_ = pd.Series(h).rolling(20, min_periods=1).max().values
        feat[1:, idx] = (c[1:] > h20_[:-1]).astype(float)

    idx = fi('ll_break')
    if idx is not None:
        l20_ = pd.Series(l_vals).rolling(20, min_periods=1).min().values
        feat[1:, idx] = (c[1:] < l20_[:-1]).astype(float)

    idx = fi('rsi_slope')
    if idx is not None:
        delta = c - np.roll(c, 1)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        ag = pd.Series(gain).ewm(alpha=1 / 14, adjust=False).mean().values
        al = pd.Series(loss).ewm(alpha=1 / 14, adjust=False).mean().values
        rsi_vals = np.nan_to_num(100 - 100 / (1 + ag / np.where(al > 0, al, np.nan)), nan=50.0)
        rsi_slope = np.zeros(n)
        rsi_slope[3:] = (rsi_vals[3:] - rsi_vals[:-3]) / 3
        feat[:, idx] = np.nan_to_num(rsi_slope)

    idx = fi('hour')
    if idx is not None and 'time' in df.columns:
        feat[:, idx] = pd.to_datetime(df['time']).dt.hour.astype(float)

    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)


def find_poi_bars(df):
    n = len(df)
    high = df['high'].values.astype(float)
    low = df['low'].values.astype(float)
    oc = df['open'].values.astype(float)
    cc = df['close'].values.astype(float)
    swh, swl = find_swing_levels(high, low)
    sh_idx = np.where(swh)[0]
    sl_idx = np.where(swl)[0]
    poi_mask = np.zeros(n, dtype=bool)
    poi_dir = np.zeros(n, dtype=int)
    poi_sl = np.zeros(n)
    poi_tp = np.zeros(n)
    active = {}
    for i in range(100, n):
        cand_sl = sl_idx[sl_idx + 3 < i]
        if len(cand_sl) > 0:
            last_sl = cand_sl[-1]
            if low[i - 1] <= low[last_sl] or low[i - 2] <= low[last_sl] or low[i - 3] <= low[last_sl]:
                for lb in range(1, 11):
                    bidx = i - lb
                    if bidx < last_sl:
                        break
                    if low[bidx] <= low[last_sl]:
                        sp = low[last_sl]
                        if cc[i] >= sp and oc[i] < sp * 1.005:
                            key = (sp, 1)
                            if active.get(key, 0) < 3:
                                poi_mask[i] = True
                                poi_dir[i] = 1
                                sl_ = min(low[last_sl], sp) * 0.995
                                poi_sl[i] = sl_
                                poi_tp[i] = cc[i] + (cc[i] - sl_) * 3.0
                                active[key] = active.get(key, 0) + 1
                        break
        cand_sh = sh_idx[sh_idx + 3 < i]
        if len(cand_sh) > 0:
            last_sh = cand_sh[-1]
            if high[i - 1] >= high[last_sh] or high[i - 2] >= high[last_sh] or high[i - 3] >= high[last_sh]:
                for lb in range(1, 11):
                    bidx = i - lb
                    if bidx < last_sh:
                        break
                    if high[bidx] >= high[last_sh]:
                        sp = high[last_sh]
                        if cc[i] <= sp and oc[i] > sp * 0.995:
                            key = (sp, -1)
                            if active.get(key, 0) < 3:
                                poi_mask[i] = True
                                poi_dir[i] = -1
                                sl_ = max(high[last_sh], sp) * 1.005
                                poi_sl[i] = sl_
                                poi_tp[i] = cc[i] - (sl_ - cc[i]) * 3.0
                                active[key] = active.get(key, 0) + 1
                        break
    return poi_mask, poi_dir, poi_sl, poi_tp


def simulate_trade(df, entry_idx, direction, sl_price, tp_price):
    entry = float(df.iloc[entry_idx]['close'])
    risk_r = abs(entry - sl_price)
    sl_pct = risk_r / entry if entry > 0 else 0.01
    if sl_pct <= 0:
        return None
    pos_mult = min(RISK_PCT / sl_pct, MAX_LEVERAGE)
    if direction == 1:
        entry_price = entry * (1 + SLIPPAGE_PCT)
    else:
        entry_price = entry * (1 - SLIPPAGE_PCT)
    max_lk = min(entry_idx + 200, len(df))
    if entry_idx + 1 >= max_lk:
        return None
    hh = df['high'].values[entry_idx + 1:max_lk].astype(float)
    ll = df['low'].values[entry_idx + 1:max_lk].astype(float)
    cc2 = df['close'].values[entry_idx + 1:max_lk].astype(float)
    jlen = len(hh)
    sl = float(sl_price)
    tp = float(tp_price)
    trail = False
    best = entry_price
    rev = 0
    for j in range(jlen):
        high, low, close = hh[j], ll[j], cc2[j]
        if direction == 1:
            if high > best:
                best = high
            if not trail and (best - entry_price) >= 1.5 * risk_r:
                trail = True
                sl = max(sl, entry_price)
            if trail:
                sl = max(sl, best - 1.5 * risk_r)
            if low <= sl:
                return {'pnl_pct': (sl / entry_price - 1) * pos_mult - pos_mult * (COMMISSION_PCT * 2 + SLIPPAGE_PCT),
                        'exit_time': df.iloc[entry_idx + 1 + j]['time']}
            if high >= tp:
                return {'pnl_pct': (tp / entry_price - 1) * pos_mult - pos_mult * (COMMISSION_PCT * 2 + SLIPPAGE_PCT),
                        'exit_time': df.iloc[entry_idx + 1 + j]['time']}
            if not trail:
                rev = 0 if close >= entry_price else rev + 1
                if rev >= 2:
                    return {'pnl_pct': (close / entry_price - 1) * pos_mult - pos_mult * (COMMISSION_PCT * 2 + SLIPPAGE_PCT),
                            'exit_time': df.iloc[entry_idx + 1 + j]['time']}
        else:
            if low < best:
                best = low
            if not trail and (entry_price - best) >= 1.5 * risk_r:
                trail = True
                sl = min(sl, entry_price)
            if trail:
                sl = min(sl, best + 1.5 * risk_r)
            if high >= sl:
                return {'pnl_pct': (sl / entry_price - 1) * pos_mult - pos_mult * (COMMISSION_PCT * 2 + SLIPPAGE_PCT),
                        'exit_time': df.iloc[entry_idx + 1 + j]['time']}
            if low <= tp:
                return {'pnl_pct': (tp / entry_price - 1) * pos_mult - pos_mult * (COMMISSION_PCT * 2 + SLIPPAGE_PCT),
                        'exit_time': df.iloc[entry_idx + 1 + j]['time']}
            if not trail:
                rev = 0 if close <= entry_price else rev + 1
                if rev >= 2:
                    return {'pnl_pct': (close / entry_price - 1) * pos_mult - pos_mult * (COMMISSION_PCT * 2 + SLIPPAGE_PCT),
                            'exit_time': df.iloc[entry_idx + 1 + j]['time']}
    return {'pnl_pct': (cc2[-1] / entry_price - 1) * pos_mult - pos_mult * (COMMISSION_PCT * 2 + SLIPPAGE_PCT),
            'exit_time': df.iloc[entry_idx + 1 + jlen - 1]['time']}


def main():
    print(f'TF={TF}, SWING_FILTER_PCT={SWING_FILTER_PCT}')
    files = sorted(DATA_DIR.glob(f'*_{TF}.parquet'))
    print(f'Files: {len(files)}')

    all_signals = []
    for f in files:
        sym = f.stem.replace(f'_{TF}', '')
        try:
            df = pd.read_parquet(f)
            df['time'] = pd.to_datetime(df['time'])
            df = df.sort_values('time').reset_index(drop=True)
            if len(df) < 200:
                continue
            pm, pd_, ps, pt = find_poi_bars(df)
            poi_idxs = np.where(pm)[0]
            if len(poi_idxs) == 0:
                continue
            feat = compute_features(df)
            # Batch predict
            fv_batch = feat[poi_idxs]
            probas = model.predict_proba(fv_batch)[:, 1]
            for j, idx in enumerate(poi_idxs):
                all_signals.append({
                    'symbol': sym, 'idx': int(idx), 'direction': int(pd_[idx]),
                    'sl': float(ps[idx]), 'tp': float(pt[idx]),
                    'proba': float(probas[j]), 'time': df.iloc[idx]['time'],
                    'entry_price': float(df.iloc[idx]['close']), 'df': df
                })
        except Exception as e:
            print(f'  Error {sym}: {e}')
        print(f'  {sym}: {len(poi_idxs)} POI, {len(all_signals)} total signals')

    print(f'\nTotal raw signals: {len(all_signals)}')

    daily_signals = defaultdict(list)
    for s in all_signals:
        day = s['time'].date() if pd.notna(s['time']) else None
        if day:
            daily_signals[day].append(s)

    TRADES_PER_DAY = 3
    all_trades = []
    for day in sorted(daily_signals.keys()):
        sigs = daily_signals[day]
        sigs.sort(key=lambda x: -x['proba'])
        for s in sigs[:TRADES_PER_DAY]:
            trade = simulate_trade(s['df'], s['idx'], s['direction'], s['sl'], s['tp'])
            if trade:
                trade['symbol'] = s['symbol']
                trade['entry_time'] = s['time']
                trade['proba'] = s['proba']
                all_trades.append(trade)

    print(f'Total trades: {len(all_trades)}')
    if not all_trades:
        print('No trades.')
        return

    df_trades = pd.DataFrame(all_trades).sort_values('entry_time').reset_index(drop=True)
    total = len(df_trades)
    wins = df_trades[df_trades['pnl_pct'] > 0]
    losses = df_trades[df_trades['pnl_pct'] <= 0]
    wr = len(wins) / total * 100
    pf = abs(wins['pnl_pct'].sum() / losses['pnl_pct'].sum()) if len(losses) and losses['pnl_pct'].sum() != 0 else float('inf')

    equity = 1.0
    eq_curve = []
    for _, t in df_trades.iterrows():
        equity *= (1 + t['pnl_pct'])
        eq_curve.append(equity)
    total_ret = (equity - 1) * 100
    peak = np.maximum.accumulate(np.array(eq_curve))
    dd = (np.array(eq_curve) - peak) / peak * 100
    mdd = dd.min()

    dates = df_trades['entry_time']
    days_range = (dates.max() - dates.min()).days if len(dates) > 1 else 1
    months = days_range / 30.44 if days_range > 0 else 1
    monthly_ret = ((1 + total_ret / 100) ** (1 / max(months, 1)) - 1) * 100

    print(f'\n{"=" * 60}')
    print(f'  {TF.upper()} CRYPTO BACKTEST')
    print(f'  {datetime.now().strftime("%Y-%m-%d %H:%M")}')
    print(f'{"=" * 60}')
    print(f'  Symbols: {len(files)}')
    print(f'  Trades: {total}')
    print(f'  Return: {total_ret:.2f}%')
    print(f'  WR: {wr:.1f}%')
    print(f'  PF: {pf:.2f}')
    print(f'  MDD: {mdd:.2f}%')
    print(f'  Monthly: {monthly_ret:.2f}%')
    print(f'  Trades/day: {total / max(days_range, 1):.2f}')
    print(f'  Period: {days_range} days')


if __name__ == '__main__':
    main()
