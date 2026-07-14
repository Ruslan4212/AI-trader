#!/usr/bin/env python3
"""
ML Daily Signal Filter Backtest (2024 → present)
Walk-forward LightGBM on SMC POI trades.
Reads from backend/data/moex/, does NOT modify backend/frontend.
"""

import os, sys, warnings
from pathlib import Path
from datetime import date
from collections import defaultdict
from typing import Optional, List, Tuple
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

BASE = Path(__file__).parent
DATA_DIR = BASE / 'backend' / 'data' / 'moex'

sys.path.insert(0, str(BASE))
from backend.app.ml.train_smc_poi import (
    find_poi_bars, simulate_trade_outcome, compute_features,
)

INITIAL_CAPITAL = 20_000.0
START_DATE = date(2024, 1, 1)
END_DATE = date.today()
MIN_TRADES_FOR_TRAIN = 30


def load_all_data():
    files = sorted(DATA_DIR.glob('*_1h.parquet')) or sorted(DATA_DIR.glob('*.parquet'))
    result = {}
    for f in files:
        try:
            df = pd.read_parquet(f)
            if 'time' not in df.columns:
                continue
            df['time'] = pd.to_datetime(df['time'])
            df = df.sort_values('time').reset_index(drop=True)
            cols = {c: c for c in ['open', 'high', 'low', 'close', 'volume'] if c in df.columns}
            if any(k not in cols for k in ['open', 'high', 'low', 'close']):
                continue
            df = df[['time'] + list(cols.keys())]
            if len(df) < 200:
                continue
            result[f.stem] = df
        except Exception as e:
            print(f'  Error {f.name}: {e}')
    return result


class DailySignalFilter:
    def __init__(self):
        self.model = None
        self.threshold = 0.5
        self._X = []
        self._y = []

    def add_trade(self, features: np.ndarray, outcome: int):
        self._X.append(features.copy())
        self._y.append(outcome)

    @property
    def n_trades(self):
        return len(self._y)

    def retrain(self):
        if len(self._y) < MIN_TRADES_FOR_TRAIN:
            return {'status': 'insufficient', 'samples': len(self._y)}
        X = np.array(self._X)
        y = np.array(self._y)
        split = int(len(X) * 0.8)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        try:
            import lightgbm as lgb
            model = lgb.LGBMClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0, class_weight='balanced',
                random_state=42, verbose=-1, n_jobs=-1,
            )
            model.fit(X_train, y_train)
        except Exception:
            from xgboost import XGBClassifier
            model = XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0,
                eval_metric='logloss', random_state=42, n_jobs=-1,
            )
            model.fit(X_train, y_train)

        proba = model.predict_proba(X_val)[:, 1]
        best_thresh, best_precision = 0.5, 0.0
        for thresh in np.arange(0.35, 0.90, 0.025):
            preds = (proba >= thresh).astype(int)
            tp = (preds == 1) & (y_val == 1)
            fp = (preds == 1) & (y_val == 0)
            fn = (preds == 0) & (y_val == 1)
            precision = tp.sum() / max(tp.sum() + fp.sum(), 1)
            recall = tp.sum() / max(tp.sum() + fn.sum(), 1)
            if precision >= 0.50 and recall >= 0.03 and (preds == 1).sum() >= 3:
                if precision > best_precision:
                    best_precision, best_thresh = precision, thresh

        self.model = model
        self.threshold = best_thresh
        return {'status': 'ok', 'samples': len(y), 'threshold': best_thresh,
                'val_precision': best_precision}

    def predict(self, features: np.ndarray) -> Tuple[bool, float]:
        if self.model is None:
            return True, 0.5
        proba = self.model.predict_proba(features.reshape(1, -1))[0, 1]
        return bool(proba >= self.threshold), float(proba)


def run_backtest(symbol_subset: Optional[List[str]] = None):
    print('=' * 66)
    print('  ML DAILY SIGNAL FILTER — WALK-FORWARD BACKTEST')
    print(f'  Period: {START_DATE} to {END_DATE}')
    print('=' * 66)

    print('\n[1] Loading data...')
    all_data = load_all_data()
    print(f'  Loaded {len(all_data)} symbols')

    crypto_syms = {s: df for s, df in all_data.items() if 'USDT' in s}
    if symbol_subset:
        crypto_syms = {s: df for s, df in crypto_syms.items() if s in symbol_subset}
    print(f'  Symbols: {len(crypto_syms)}')
    for s in list(crypto_syms)[:5]:
        d = crypto_syms[s]
        print(f'    {s}: {len(d)} bars, {d["time"].min().date()} to {d["time"].max().date()}')

    print('\n[2] Computing POI bars...')
    all_poi_flat = []
    for i, (sym, df) in enumerate(crypto_syms.items()):
        try:
            print(f'  {i+1}/{len(crypto_syms)} {sym}... ', end='', flush=True)
            poi_mask, poi_dir, poi_sl, poi_tp = find_poi_bars(df)
            poi_indices = np.where(poi_mask)[0]
            print(f'{len(poi_indices)} POIs')
            if len(poi_indices) < 3:
                continue
            feat = compute_features(df)
            for idx in poi_indices:
                all_poi_flat.append({
                    'symbol': sym, 'idx': idx,
                    'time': df.iloc[idx]['time'],
                    'direction': int(poi_dir[idx]),
                    'sl': float(poi_sl[idx]),
                    'tp': float(poi_tp[idx]),
                    'features': feat[idx].copy(),
                })
        except Exception as e:
            print(f'  Error {sym}: {e}')
    print(f'  Total POI signals: {len(all_poi_flat)}')

    all_poi_flat.sort(key=lambda x: x['time'])
    start_ts = pd.Timestamp(START_DATE)
    end_ts = pd.Timestamp(END_DATE) + pd.Timedelta(days=1)
    all_poi_flat = [r for r in all_poi_flat if start_ts <= r['time'] <= end_ts]
    print(f'  In period: {len(all_poi_flat)}')

    if not all_poi_flat:
        print('  No signals!')
        return

    print(f'\n[3] Walk-forward ({START_DATE} → {END_DATE})...')
    daily_signals = defaultdict(list)
    for r in all_poi_flat:
        daily_signals[r['time'].date()].append(r)
    all_days = sorted(daily_signals)
    print(f'  Trading days: {len(all_days)}')

    filt = DailySignalFilter()
    approved = []
    unfiltered = []
    equity = INITIAL_CAPITAL
    peak_equity = equity
    monthly_pnl = defaultdict(float)
    model_trained_days = []

    for day_idx, day in enumerate(all_days):
        signals = daily_signals[day]

        if day_idx > 0 and filt.n_trades >= MIN_TRADES_FOR_TRAIN:
            if not model_trained_days or day_idx - model_trained_days[-1] > 1:
                stats = filt.retrain()
                if stats['status'] == 'ok':
                    model_trained_days.append(day_idx)
                    if stats['val_precision'] > 0.65:
                        if (day_idx + 1) % 60 == 0:
                            print(f'  [train] day {day_idx} th={stats["threshold"]:.3f} '
                                  f'prec={stats["val_precision"]:.2f} n={stats["samples"]}')

        for sig in signals:
            df = crypto_syms[sig['symbol']]
            pnl_ratio = simulate_trade_outcome(
                df, sig['idx'], sig['direction'], sig['sl'], sig['tp']
            )
            outcome = 1 if pnl_ratio > 0 else 0

            unfiltered.append({'outcome': outcome})

            approved_signal, proba = filt.predict(sig['features'])
            if not approved_signal:
                continue

            pnl_value = equity * pnl_ratio
            equity += pnl_value
            peak_equity = max(peak_equity, equity)

            approved.append({
                'outcome': outcome, 'pnl_value': pnl_value,
                'pnl_ratio': pnl_ratio, 'proba': proba,
            })
            monthly_pnl[f'{day.year}-{day.month:02d}'] += pnl_value
            filt.add_trade(sig['features'], outcome)

        if (day_idx + 1) % 30 == 0 or day_idx == 0:
            ret = (equity - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
            dd = (equity - peak_equity) / peak_equity * 100
            print(f'  {day}  Eq:{equity:>8.0f}  Ret:{ret:>+6.2f}%  '
                  f'Trades:{len(approved):>4d}  DD:{dd:>5.2f}%  '
                  f'Retrains:{len(model_trained_days)}', flush=True)

    # Results
    n_a = len(approved)
    n_u = len(unfiltered)
    wins_a = [t for t in approved if t['outcome'] == 1]
    wins_u = [t for t in unfiltered if t['outcome'] == 1]
    wr_a = len(wins_a) / max(n_a, 1) * 100
    wr_u = len(wins_u) / max(n_u, 1) * 100

    peak_val = INITIAL_CAPITAL
    eq_run = INITIAL_CAPITAL
    max_dd = 0.0
    for t in approved:
        eq_run += t['pnl_value']
        peak_val = max(peak_val, eq_run)
        max_dd = min(max_dd, (eq_run - peak_val) / peak_val)

    total_ret = (equity - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    gross_w = sum(t['pnl_value'] for t in wins_a) or 0
    gross_l = abs(sum(t['pnl_value'] for t in approved if t['outcome'] == 0)) or 1
    pf = gross_w / gross_l
    avg_pnl = sum(t['pnl_value'] for t in approved) / max(n_a, 1)
    avg_w = gross_w / max(len(wins_a), 1)
    avg_l = gross_l / max(n_a - len(wins_a), 1)
    months_active = max(sum(1 for v in monthly_pnl.values() if v != 0), 1)
    avg_mo_pct = sum(monthly_pnl.values()) / max(len(monthly_pnl), 1) / INITIAL_CAPITAL * 100

    print(f'''
  {"="*54}
  RESULTS
  {"="*54}

  Period: {START_DATE} → {END_DATE} ({len(all_days)} days)
  Model retrains: {len(model_trained_days)}

  {"Metric":<22} {"Unfiltered":>12} {"ML-Filtered":>12}
  {"-"*46}
  Trades            {n_u:>12d} {n_a:>12d}
  Win Rate          {wr_u:>11.1f}% {wr_a:>11.1f}%
  Wins              {len(wins_u):>12d} {len(wins_a):>12d}
  Losses            {n_u-len(wins_u):>12d} {n_a-len(wins_a):>12d}

  Total Return: {total_ret:+.2f}%
  Final Equity: {equity:,.0f}
  Max Drawdown: {max_dd*100:.2f}%
  Profit Factor: {pf:.2f}
  Avg Trade: {avg_pnl:+.2f}
  Avg Win: {avg_w:.2f}  |  Avg Loss: {avg_l:.2f}  |  W/L: {abs(avg_w)/max(abs(avg_l),1):.2f}
  Avg Monthly: {avg_mo_pct:+.2f}%
  Trades/Month: {n_a/months_active:.1f}
  Profitable Months: {sum(1 for v in monthly_pnl.values() if v > 0)}/{months_active}
''')
    print('  Monthly PnL:')
    for mo in sorted(monthly_pnl):
        pct = monthly_pnl[mo] / INITIAL_CAPITAL * 100
        print(f'    {mo}: {monthly_pnl[mo]:+,.0f} ({pct:+.2f}%)')


if __name__ == '__main__':
    run_backtest(symbol_subset=[
        'BTCUSDT_1h', 'ETHUSDT_1h', 'SOLUSDT_1h',
        'BNBUSDT_1h', 'XRPUSDT_1h',
    ])
