#!/usr/bin/env python3
"""TRXUSDT: Multi-timeframe + optimized 4h parameters for more trades."""

import os, sys, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.002

# ====== LOAD DATA ======
def load_data(daily_path=None, hourly_path=None):
    """Load daily and hourly/4h TRX data."""
    
    # Daily
    df_d = None
    if daily_path and os.path.exists(daily_path):
        df_d = pd.read_csv(daily_path, parse_dates=["time"]).dropna(subset=["close"])
    else:
        for p in ["ml_training/data/crypto20/trxusdt_1d.csv", "ml_training/data/crypto/trxusdt_1d.csv"]:
            if os.path.exists(p):
                df_d = pd.read_csv(p, parse_dates=["time"]).dropna(subset=["close"])
                break
    
    if df_d is not None:
        df_d = df_d.sort_values("time").reset_index(drop=True)
        print(f"Daily: {len(df_d)} rows ({df_d['time'].min().date()} to {df_d['time'].max().date()})")
    
    # Hourly -> 4h
    df_4h = None
    if hourly_path and os.path.exists(hourly_path):
        df_h = pd.read_csv(hourly_path, parse_dates=["time"]).dropna(subset=["close"])
    else:
        # Try to find hourly file
        hf = glob.glob("ml_training/data/crypto_hourly/*trx*")
        if hf:
            df_h = pd.read_csv(hf[0], parse_dates=["time"]).dropna(subset=["close"])
        else:
            return None, None
    
    df_h = df_h.sort_values("time").reset_index(drop=True)
    print(f"Hourly: {len(df_h)} rows ({df_h['time'].min().date()} to {df_h['time'].max().date()})")
    
    # Resample to 4h
    df_h = df_h.set_index("time")
    df_4h = df_h.resample("4h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    }).dropna().reset_index()
    df_4h = df_4h.sort_values("time").reset_index(drop=True)
    print(f"Resampled to 4h: {len(df_4h)} rows")
    
    return df_d, df_4h

df_daily, df_4h = load_data()
if df_daily is None or df_4h is None:
    print("ERROR: No data found")
    sys.exit(1)

def compute_indicators(close, high=None, low=None):
    """Compute EMAs, RSI, ATR."""
    n = len(close)
    close = np.array(close)
    high = np.array(high) if high is not None else close
    low = np.array(low) if low is not None else close
    
    ema5 = pd.Series(close).ewm(span=5, adjust=False).mean().values
    ema20 = pd.Series(close).ewm(span=20, adjust=False).mean().values
    
    # RSI
    delta = np.diff(close)
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_g = pd.Series(gain).rolling(14).mean().values
    avg_l = pd.Series(loss).rolling(14).mean().values
    rsi = np.full(n, 50.0)
    for i in range(14, n):
        rsi[i] = 100 - 100 / (1 + avg_g[i] / max(avg_l[i], 1e-10))
    
    # ATR
    tr = np.maximum(high[1:] - low[1:], np.maximum(abs(high[1:] - close[:-1]), abs(low[1:] - close[:-1])))
    atr = np.full(n, np.nan)
    atr[14:] = pd.Series(tr).ewm(span=14).mean().values[13:]
    
    return ema5, ema20, rsi, atr


# ====== 1. DAILY EMA(5,20) BASELINE ======
print("=" * 100)
print("  BASELINE: Daily EMA(5,20) on TRX")
print("=" * 100)

def backtest_simple(df, ema_fast=5, ema_slow=20, start="2026-01-01", end="2026-06-17", leverage=1.0):
    """EMA crossover backtest."""
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    close = data["close"].values
    
    efast = pd.Series(close).ewm(span=ema_fast, adjust=False).mean().values
    eslow = pd.Series(close).ewm(span=ema_slow, adjust=False).mean().values
    
    capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0
    trades = []
    
    for i in range(ema_slow, len(data)):
        price = close[i]
        cross_up = efast[i] > eslow[i] and efast[i-1] <= eslow[i-1]
        cross_down = efast[i] < eslow[i] and efast[i-1] >= eslow[i-1]
        
        if pos == 1:
            if cross_down:
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                pnl = (capital / entry_c - 1) * 100
                trades.append({"pnl": pnl, "date": data["time"].iloc[i]})
                pos = 0; shares = 0; loan = 0
        
        if pos == 0 and cross_up:
            pos = 1; entry_c = capital
            tb = capital * leverage; loan = tb - capital
            shares = (tb - tb * COM_RATE) / (price * (1 + SLIP_RATE))
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        pnl = (capital / entry_c - 1) * 100
        trades.append({"pnl": pnl, "date": data["time"].iloc[-1]})
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)
    
    closed = [t for t in trades]
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]
    wr = len(wins) / len(closed) * 100 if closed else 0
    gp = sum(t["pnl"] for t in wins); gl = abs(sum(t["pnl"] for t in losses))
    pf = gp / gl if gl > 0 else 0
    
    return ret, monthly, len(closed), wr, pf

for lev in [1, 2, 3]:
    ret, monthly, nt, wr, pf = backtest_simple(df_daily, leverage=lev)
    print(f"  {lev}x: {ret:+.2f}% total, {monthly:+.2f}%/mo, {nt} trades, WR {wr:.1f}%")


# ====== 2. MULTI-TIMEFRAME: 4h EMA filtered by daily trend ======
print(f"\n{'='*100}")
print("  MULTI-TIMEFRAME: 4h EMA(5,20) with Daily EMA(5,20) trend filter")
print(f"{'='*100}")

def backtest_multitf(df_d, df_4h, start="2026-01-01", end="2026-06-17", leverage=1.0):
    """
    Multi-TF strategy:
    - Daily: EMA(5) > EMA(20) = bull market filter
    - 4h: EMA(5,20) crossover for entry/exit
    - Only trade 4h signals when daily trend is up
    """
    # Daily trend signal
    d_close = df_d["close"].values
    d_ema5 = pd.Series(d_close).ewm(span=5, adjust=False).mean().values
    d_ema20 = pd.Series(d_close).ewm(span=20, adjust=False).mean().values
    
    # Map daily trend to 4h candles
    daily_dates = df_d["time"].values
    daily_trend = np.zeros(len(df_d))
    for i in range(20, len(df_d)):
        daily_trend[i] = 1 if d_ema5[i] > d_ema20[i] else 0
    
    # 4h trading
    data = df_4h.copy()
    mask = (data["time"] >= start) & (data["time"] <= end)
    data = data[mask].reset_index(drop=True)
    
    close = data["close"].values
    e5 = pd.Series(close).ewm(span=5, adjust=False).mean().values
    e20 = pd.Series(close).ewm(span=20, adjust=False).mean().values
    
    # Get daily trend for each 4h candle
    trend_for_4h = np.zeros(len(data))
    for idx, t in enumerate(data["time"]):
        # Find the most recent daily close
        td = pd.Timestamp(t).date()
        for di in range(len(df_d)-1, -1, -1):
            if df_d["time"].iloc[di].date() <= td:
                trend_for_4h[idx] = daily_trend[di]
                break
    
    capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0
    trades = []
    
    for i in range(20, len(data)):
        price = close[i]
        cross_up = e5[i] > e20[i] and e5[i-1] <= e20[i-1]
        cross_down = e5[i] < e20[i] and e5[i-1] >= e20[i-1]
        in_daily_trend = trend_for_4h[i] == 1
        
        if pos == 1:
            if cross_down or not in_daily_trend:
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                pnl = (capital / entry_c - 1) * 100
                trades.append({"pnl": pnl, "date": data["time"].iloc[i]})
                pos = 0; shares = 0; loan = 0
        
        if pos == 0 and cross_up and in_daily_trend:
            pos = 1; entry_c = capital
            tb = capital * leverage; loan = tb - capital
            shares = (tb - tb * COM_RATE) / (price * (1 + SLIP_RATE))
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        pnl = (capital / entry_c - 1) * 100
        trades.append({"pnl": pnl, "date": data["time"].iloc[-1]})
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)
    
    closed = [t for t in trades]
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]
    wr = len(wins) / len(closed) * 100 if closed else 0
    gp = sum(t["pnl"] for t in wins); gl = abs(sum(t["pnl"] for t in losses))
    pf = gp / gl if gl > 0 else 0
    
    return ret, monthly, len(closed), wr, pf, trades

for lev in [1, 2, 3]:
    ret, monthly, nt, wr, pf, trades = backtest_multitf(df_daily, df_4h, leverage=lev)
    print(f"  {lev}x: {ret:+.2f}% total, {monthly:+.2f}%/mo, {nt} trades, WR {wr:.1f}% PF {pf:.2f}")

# Show trade log at 2x
print(f"\n  Trade log (2x):")
ret, monthly, nt, wr, pf, trades = backtest_multitf(df_daily, df_4h, leverage=2)
for t in trades:
    if t["pnl"] != 0:
        print(f"  {t['date']} | PnL: {t['pnl']:+.2f}%")


# ====== 3. OPTIMIZED 4h EMA PARAMETERS GRID ======
print(f"\n{'='*100}")
print("  GRID SEARCH: Best EMA parameters for 4h TRX")
print(f"{'='*100}")

from itertools import product

best_results = []

for fast, slow in product([3,5,8,10,13], [15,20,30,40,50]):
    if fast >= slow: continue
    
    ret, monthly, nt, wr, pf = backtest_simple(df_4h, fast, slow, leverage=1.0)
    
    if nt >= 3:  # min trades to be meaningful
        best_results.append((fast, slow, ret, monthly, nt, wr, pf))

# Sort by monthly return
best_results.sort(key=lambda r: r[3], reverse=True)

print(f"\n  Top 10 parameter sets (4h, 1x, min 3 trades):")
print(f"  {'Fast':>5} {'Slow':>5} {'Ret%':>8} {'Mo%':>8} {'Trades':>7} {'WR%':>6} {'PF':>6}")
print(f"  {'-'*5} {'-'*5} {'-'*8} {'-'*8} {'-'*7} {'-'*6} {'-'*6}")
for r in best_results[:10]:
    print(f"  {r[0]:>5d} {r[1]:>5d} {r[2]:>+7.2f}% {r[3]:>+7.2f}% {r[4]:>7d} {r[5]:>5.1f}% {r[6]:>5.2f}")

# Best config on 4h with leverage
if best_results:
    best = best_results[0]
    print(f"\n  Best 4h config: EMA({best[0]},{best[1]})")
    for lev in [1.0, 2.0, 3.0]:
        ret, monthly, nt, wr, pf = backtest_simple(df_4h, best[0], best[1], leverage=lev)
        print(f"  {lev}x: {ret:+.2f}% total, {monthly:+.2f}%/mo, {nt} trades")


# ====== 4. OPTIMIZED DAILY EMA PARAMETERS ======
print(f"\n{'='*100}")
print("  GRID SEARCH: Best EMA parameters for DAILY TRX")
print(f"{'='*100}")

daily_results = []

for fast, slow in product([3,5,8,10,13,15], [15,20,30,40,50,60,80]):
    if fast >= slow: continue
    
    ret, monthly, nt, wr, pf = backtest_simple(df_daily, fast, slow, leverage=1.0)
    
    if nt >= 1:
        daily_results.append((fast, slow, ret, monthly, nt, wr, pf))

daily_results.sort(key=lambda r: r[3], reverse=True)

print(f"\n  Top 10 (daily, 1x):")
print(f"  {'Fast':>5} {'Slow':>5} {'Ret%':>8} {'Mo%':>8} {'Trades':>7} {'WR%':>6} {'PF':>6}")
print(f"  {'-'*5} {'-'*5} {'-'*8} {'-'*8} {'-'*7} {'-'*6} {'-'*6}")
for r in daily_results[:10]:
    print(f"  {r[0]:>5d} {r[1]:>5d} {r[2]:>+7.2f}% {r[3]:>+7.2f}% {r[4]:>7d} {r[5]:>5.1f}% {r[6]:>5.2f}")


# ====== 5. DONCHIAN BREAKOUT ON TRX ======
print(f"\n{'='*100}")
print("  DONCHIAN BREAKOUT on Daily TRX (another approach for more trades)")
print(f"{'='*100}")

def backtest_donchian(df, period=20, start="2026-01-01", end="2026-06-17", leverage=1.0):
    """
    Donchian breakout:
    - Buy when price > highest high of last 20 days
    - Sell when price < lowest low of last 10 days
    - This naturally gives more trades than EMA crossover
    """
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    
    close = data["close"].values
    high = data["high"].values
    low = data["low"].values
    
    capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0
    trades = []
    
    for i in range(period, len(data)):
        price = close[i]
        
        # Channel
        upper = np.max(high[i-period:i])
        lower = np.min(low[i-period:i])
        
        # Exit channel (faster)
        exit_lower = np.min(low[i-10:i]) if i >= 10 else lower
        
        if pos == 1:
            if price < exit_lower:
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                pnl = (capital / entry_c - 1) * 100
                trades.append({"pnl": pnl, "date": data["time"].iloc[i]})
                pos = 0; shares = 0; loan = 0
        
        if pos == 0 and price > upper:
            pos = 1; entry_c = capital
            tb = capital * leverage; loan = tb - capital
            shares = (tb - tb * COM_RATE) / (price * (1 + SLIP_RATE))
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        pnl = (capital / entry_c - 1) * 100
        trades.append({"pnl": pnl, "date": data["time"].iloc[-1]})
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)
    
    closed = [t for t in trades]
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]
    wr = len(wins) / len(closed) * 100 if closed else 0
    gp = sum(t["pnl"] for t in wins); gl = abs(sum(t["pnl"] for t in losses))
    pf = gp / gl if gl > 0 else 0
    
    return ret, monthly, len(closed), wr, pf

# Try different Donchian periods
for p in [10, 15, 20, 30]:
    for lev in [1, 2]:
        ret, monthly, nt, wr, pf = backtest_donchian(df_daily, period=p, leverage=lev)
        print(f"  Donchian({p}) {lev}x: {ret:+.2f}% total, {monthly:+.2f}%/mo, {nt} trades, WR {wr:.1f}% PF {pf:.2f}")


# ====== 6. SUMMING UP ======
print(f"\n{'='*100}")
print("  STRATEGY RANKING — TRXUSDT (2026, 2x leverage)")
print(f"{'='*100}")

all_strats = []

# Daily EMA(5,20)
r, m, nt, wr, pf = backtest_simple(df_daily, leverage=2)
all_strats.append(("Daily EMA(5,20)", r, m, nt, wr, pf))

# Multi-TF 4h + daily filter
r, m, nt, wr, pf, _ = backtest_multitf(df_daily, df_4h, leverage=2)
all_strats.append(("Multi-TF 4h+daily", r, m, nt, wr, pf))

# Best daily EMA from grid
if daily_results:
    bf, bs = daily_results[0][0], daily_results[0][1]
    r, m, nt, wr, pf = backtest_simple(df_daily, bf, bs, leverage=2)
    all_strats.append((f"Daily EMA({bf},{bs})", r, m, nt, wr, pf))

# Best 4h EMA from grid
if best_results:
    bf, bs = best_results[0][0], best_results[0][1]
    r, m, nt, wr, pf = backtest_simple(df_4h, bf, bs, leverage=2)
    all_strats.append((f"4h EMA({bf},{bs})", r, m, nt, wr, pf))

# Donchian(20)
r, m, nt, wr, pf = backtest_donchian(df_daily, period=20, leverage=2)
all_strats.append(("Donchian(20)", r, m, nt, wr, pf))

all_strats.sort(key=lambda x: x[2], reverse=True)

print(f"  {'Strategy':<25} {'Ret%':>8} {'Mo%':>8} {'Trades':>7} {'WR%':>6} {'PF':>6} {'Goal':>6}")
print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*7} {'-'*6} {'-'*6} {'-'*6}")
for name, ret, monthly, nt, wr, pf in all_strats:
    goal = "✅" if monthly >= 10 else ""
    print(f"  {name:<25} {ret:>+7.2f}% {monthly:>+7.2f}% {nt:>7d} {wr:>5.1f}% {pf:>5.2f} {goal:>6}")

print()
