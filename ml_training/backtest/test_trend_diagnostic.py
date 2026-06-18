#!/usr/bin/env python3
"""Diagnostic: which pairs are in trends during 2026?"""

import os, sys, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

files = []
for d in ["ml_training/data/crypto20", "ml_training/data/crypto"]:
    if os.path.exists(d):
        files.extend(glob.glob(os.path.join(d, "*_1d.csv")) or glob.glob(os.path.join(d, "*_daily.csv")))
files = sorted(set(files))

pairs = {}
for fpath in files:
    name = os.path.basename(fpath).replace("_1d.csv", "").replace("_daily.csv", "").upper()
    try:
        df = pd.read_csv(fpath, parse_dates=["time"]).dropna(subset=["close"])
        df = df.sort_values("time").reset_index(drop=True)
        if len(df) >= 200: pairs[name] = df
    except: pass

print(f"{'Pair':<12} {'2026Ret':>9} {'Trend%':>7} {'Cross':>7} {'N':>4} {'Win%':>6} {'AvgWin':>8} {'AvgLoss':>8}")
print(f"{'-'*12} {'-'*9} {'-'*7} {'-'*7} {'-'*4} {'-'*6} {'-'*8} {'-'*8}")

for name, df in sorted(pairs.items()):
    mask = (df["time"] >= "2024-01-01") & (df["time"] <= "2026-06-17")
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < 100: continue

    close = data["close"].values.astype(float)
    high = data["high"].values.astype(float)
    low = data["low"].values.astype(float)

    ema5 = pd.Series(close).ewm(span=5, adjust=False).mean().values
    ema20 = pd.Series(close).ewm(span=20, adjust=False).mean().values
    ema50 = pd.Series(close).ewm(span=50, adjust=False).mean().values

    tr = np.maximum(high[1:]-low[1:], np.maximum(abs(high[1:]-close[:-1]), abs(low[1:]-close[:-1])))
    atr = pd.Series(tr).ewm(span=14, adjust=False).mean().values
    atr = np.concatenate([[np.nan]*14, atr[13:]])
    if len(atr) < len(close): atr = np.concatenate([[atr[0]]*(len(close)-len(atr)), atr])

    # 2026 performance
    m2026 = data["time"].between("2026-01-01", "2026-06-17")
    close_2026 = close[m2026.values]
    perf2026 = (close[-1] / close_2026[0] - 1) * 100 if len(close_2026) > 0 else 0

    # Trend days: price > EMA50
    trend_days = sum(1 for i in range(len(close)) if close[i] > ema50[i])
    trend_pct = trend_days / len(close) * 100

    # EMA crossovers in 2026
    cross_ups = 0; cross_downs = 0
    wins = []; losses = []
    active = False; entry_p = 0; entry_cap = 1000

    for day in pd.date_range("2026-01-01", "2026-06-17", freq="D"):
        mask_d = data["time"].dt.date == day.date()
        if not mask_d.any(): continue
        i = data[mask_d].index[0]
        if i < 1 or i >= len(close): continue
        price = close[i]
        atr_val = atr[i] if not np.isnan(atr[i]) else price * 0.05

        bull = ema5[i] > ema20[i]
        bull_prev = ema5[i-1] > ema20[i-1]

        if active:
            if not bull or price < (entry_p - 5 * atr_val):
                pnl = (price / entry_p - 1) * 100
                (wins if pnl > 0 else losses).append(pnl)
                active = False
        if not active and bull and not bull_prev:
            entry_p = price; active = True
            cross_ups += 1

    n_trades = len(wins) + len(losses)
    wr = len(wins) / n_trades * 100 if n_trades else 0
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0

    print(f"  {name:<12} {perf2026:>+8.1f}% {trend_pct:>5.0f}%   {cross_ups:>3d}    {n_trades:>3d}  {wr:>4.0f}%  {avg_win:>+7.1f}%  {avg_loss:>+7.1f}%")

# Also show best pairs for simple long-only: buy and hold 2026
print(f"\n{'='*100}")
print("  Simple Buy & Hold 2026 returns + EMA Crossover return comparison")
print(f"{'='*100}")
print(f"  {'Pair':<12} {'B&H 2026':>10} {'EMA Ret':>10} {'Best':>6}")
print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*6}")
for name, df in sorted(pairs.items()):
    mask = df["time"].between("2026-01-01", "2026-06-17")
    d = df[mask].copy()
    if len(d) < 10: continue
    bh_ret = (d["close"].iloc[-1] / d["close"].iloc[0] - 1) * 100

    # Run quick EMA backtest
    c = d["close"].values.astype(float)
    h = d["high"].values.astype(float)
    l = d["low"].values.astype(float)
    ema5 = pd.Series(c).ewm(span=5, adjust=False).mean().values
    ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().values

    tr = np.maximum(h[1:]-l[1:], np.maximum(abs(h[1:]-c[:-1]), abs(l[1:]-c[:-1])))
    atr = pd.Series(tr).ewm(span=14, adjust=False).mean().values
    atr = np.concatenate([[np.nan]*14, atr[13:]])
    if len(atr) < len(c): atr = np.concatenate([[atr[0]]*(len(c)-len(atr)), atr])

    cap = 1000; active = False; ep = 0; sl = 0
    for i in range(1, len(c)):
        av = atr[i] if not np.isnan(atr[i]) else c[i] * 0.05
        bull = ema5[i] > ema20[i]; bull_prev = ema5[i-1] > ema20[i-1]
        if active:
            if c[i] < sl or not bull:
                cap = cap * (1 + (c[i]/ep - 1) * 0.997)
                active = False
        if not active and bull and not bull_prev and c[i] > ema20[i]:
            ep = c[i]; sl = c[i] - 5 * av; active = True
        if active:
            sl = max(sl, c[i] - 5 * av)
    if active:
        cap = cap * (1 + (c[-1]/ep - 1) * 0.997)

    ema_ret = (cap/1000 - 1) * 100
    best = "BH" if bh_ret > ema_ret else "EMA"
    print(f"  {name:<12} {bh_ret:>+9.1f}% {ema_ret:>+9.1f}%  {best:>4}")
