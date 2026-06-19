#!/usr/bin/env python3
"""Test universal strategy module can load model and generate predictions."""

import sys, os, pandas as pd, numpy as np
sys.path.insert(0, '/home/rus/AIprojectFree/backend')

from datetime import datetime, timezone
from app.ml.production_strategy import strategy

print('=== Universal Soldier Strategy Test ===')
print(f'Status: {strategy.status()}')

if strategy.model is None:
    print('Model not loaded!')
    sys.exit(1)

print(f'Model loaded: {strategy.model_version}')
print(f'Pairs: {len(strategy.pairs)}')
print(f'Features: {len(strategy.feature_names)}')

# Feed synthetic 5-min klines in stages
symbol = 'btcusdt'
np.random.seed(42)
price = 67000.0

print(f'\nFeeding data for {symbol}...')
for stage in range(4):
    for i in range(200):
        idx = stage * 200 + i
        t = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc) + pd.Timedelta(minutes=5*idx)
        o = price * (1 + np.random.normal(0, 0.001))
        h = price * (1 + abs(np.random.normal(0, 0.002)))
        l = price * (1 - abs(np.random.normal(0, 0.002)))
        c = price * (1 + np.random.normal(0, 0.001))
        v = np.random.uniform(100, 1000)
        strategy.update_kline(symbol, t, o, h, l, c, v)
        price = c
    strategy.resample_to_15min()
    n_bars = len(strategy.feature_engine.bars.get(symbol, []))
    print(f'  Stage {stage+1}: {n_bars} 15-min bars')

# Predict
signal = strategy.predict(symbol)
if signal:
    print(f'\nSignal: {"LONG" if signal.direction==1 else "SHORT"}')
    print(f'  Confidence: {signal.confidence:.3f}')
    print(f'  SL: {signal.sl_adaptive*100:.2f}%')
    print(f'  Regime: {signal.regime}, ADX: {signal.adx:.1f}')
    print(f'  Entry: {signal.entry_price:.2f}')
else:
    bars = list(strategy.feature_engine.bars.get(symbol, []))
    print(f'\nNo signal. Bars: {len(bars)}, has_min: {strategy.feature_engine.has_min_bars(symbol, 100)}')

# Test more pairs
print()
for sym in ['ethusdt', 'solusdt', 'bnbusdt']:
    s = strategy.predict(sym)
    if s:
        print(f'{sym}: {"LONG" if s.direction==1 else "SHORT"} conf={s.confidence:.3f} SL={s.sl_adaptive*100:.1f}%')
    else:
        bars = len(strategy.feature_engine.bars.get(sym, []))
        print(f'{sym}: no signal ({bars} bars)')

# Best signal
best = strategy.get_best_signal()
if best:
    print(f'\nBest: {best.symbol} {"LONG" if best.direction==1 else "SHORT"} conf={best.confidence:.3f}')

print('\n=== Test Complete ===')
