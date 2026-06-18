#!/usr/bin/env python3
"""TRXUSDT 4h + relaxed pullback strategies for more trades."""

import os, sys, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.002

# ====== DATA LOADING ======
print("=" * 100)
print("  TRXUSDT DATA PREPARATION")
print("=" * 100)

# Load hourly data and resample to 4h
hourly_path = "ml_training/data/crypto_hourly/trxusdt_1h.csv"
daily_path = "ml_training/data/crypto20/trxusdt_1d.csv"

df_h1 = pd.read_csv(hourly_path, parse_dates=["time"]).dropna(subset=["close"])
df_h1 = df_h1.sort_values("time").reset_index(drop=True)
print(f"Hourly data: {len(df_h1)} rows ({df_h1['time'].min()} to {df_h1['time'].max()})")

# Resample to 4h
df_h1 = df_h1.set_index("time")
resampled = df_h1.resample("4h").agg({
    "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
}).dropna().reset_index()
df_h4 = resampled.sort_values("time").reset_index(drop=True)
print(f"4h data (resampled): {len(df_h4)} rows ({df_h4['time'].min()} to {df_h4['time'].max()})")

df_daily = pd.read_csv(daily_path, parse_dates=["time"]).dropna(subset=["close"])
df_daily = df_daily.sort_values("time").reset_index(drop=True)
print(f"Daily data: {len(df_daily)} rows ({df_daily['time'].min()} to {df_daily['time'].max()})")


def compute_indicators(close, high=None, low=None):
    """Compute EMA(5,20), RSI(14), ATR(14)."""
    n = len(close)
    close = np.array(close)
    high = np.array(high) if high is not None else close
    low = np.array(low) if low is not None else close
    
    ema5 = pd.Series(close).ewm(span=5, adjust=False).mean().values
    ema20 = pd.Series(close).ewm(span=20, adjust=False).mean().values
    
    # RSI (pandas-based)
    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_g = gain.rolling(14).mean()
    avg_l = loss.rolling(14).mean()
    rs = avg_g / avg_l.replace(0, 1e-10)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.fillna(50.0).values
    
    # ATR
    tr = np.maximum(high[1:] - low[1:], np.maximum(abs(high[1:] - close[:-1]), abs(low[1:] - close[:-1])))
    atr = np.full(n, np.nan)
    atr_series = pd.Series(tr).ewm(span=14).mean().values
    atr[14:] = atr_series[13:]
    
    return ema5, ema20, rsi, atr


def backtest_crossover(df, start="2026-01-01", end="2026-06-17", leverage=1.0, label="Strategy"):
    """
    EMA(5,20) crossover — long only.
    Can work on any timeframe.
    """
    mask = (df["time"] >= "2023-01-01") & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    
    close = data["close"].values
    high = data["high"].values
    low = data["low"].values
    ema5, ema20, rsi, atr = compute_indicators(close, high, low)
    
    capital = INIT_CAP
    pos = 0; entry_c = capital; shares = 0; loan = 0; trail_stop = 0
    trades = []
    
    for i in range(20, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end):
            break
        if data["time"].iloc[i] < pd.Timestamp(start):
            continue
        
        price = close[i]
        cross_up = ema5[i] > ema20[i] and ema5[i-1] <= ema20[i-1]
        cross_down = ema5[i] < ema20[i] and ema5[i-1] >= ema20[i-1]
        in_trend = ema5[i] > ema20[i]
        
        if pos == 1:
            # Trailing stop
            atr_val = atr[i] if not np.isnan(atr[i]) else price * 0.02
            trail_stop = max(trail_stop, price - 2.5 * atr_val)
            
            if cross_down or price < trail_stop or (not in_trend and i > 20):
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                if capital < 0: capital = 0
                pnl = (capital / entry_c - 1) * 100
                reason = "cross_down" if cross_down else ("stop" if price < trail_stop else "trend_end")
                trades.append({"pnl": pnl, "date": data["time"].iloc[i], "reason": reason})
                pos = 0; shares = 0; loan = 0
        
        if pos == 0 and cross_up:
            pos = 1; entry_c = capital
            tb = capital * leverage; loan = tb - capital
            shares = (tb - tb * COM_RATE) / (price * (1 + SLIP_RATE))
            atr_val = atr[i] if not np.isnan(atr[i]) else price * 0.02
            trail_stop = price - 2.5 * atr_val
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        pnl = (capital / entry_c - 1) * 100
        trades.append({"pnl": pnl, "date": data["time"].iloc[-1], "reason": "final"})
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)
    
    closed = [t for t in trades if t["pnl"] != 0]
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]
    wr = len(wins) / len(closed) * 100 if closed else 0
    gp = sum(t["pnl"] for t in wins); gl = abs(sum(t["pnl"] for t in losses))
    pf = gp / gl if gl > 0 else 0
    
    return ret, monthly, len(closed), wr, pf, trades


def backtest_pullback_relaxed(df, start="2026-01-01", end="2026-06-17", leverage=1.0):
    """
    Relaxed pullback: Enter when price touches EMA(20) AND RSI < 40 in EMA5>EMA20 trend.
    No EMA50 filter (which was too restrictive).
    Exit: EMA(5) < EMA(20) or trailing stop.
    """
    mask = (df["time"] >= "2023-01-01") & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    
    close = data["close"].values
    high = data["high"].values
    low = data["low"].values
    ema5, ema20, rsi, atr = compute_indicators(close, high, low)
    
    capital = INIT_CAP
    pos = 0; entry_c = capital; shares = 0; loan = 0; trail_stop = 0
    trades = []
    
    for i in range(20, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end):
            break
        if data["time"].iloc[i] < pd.Timestamp(start):
            continue
        
        price = close[i]
        in_uptrend = ema5[i] > ema20[i]
        cross_up = ema5[i] > ema20[i] and ema5[i-1] <= ema20[i-1]
        cross_down = ema5[i] < ema20[i] and ema5[i-1] >= ema20[i-1]
        
        # Pullback to EMA(20): low touches EMA(20)
        pullback = low[i] <= ema20[i] and close[i] >= ema20[i] * 0.98
        rsi_ok = rsi[i] < 40 and (i < 1 or rsi[i] > rsi[i-1])
        
        if pos == 1:
            atr_val = atr[i] if not np.isnan(atr[i]) else price * 0.02
            trail_stop = max(trail_stop, price - 2.5 * atr_val)
            
            if cross_down or price < trail_stop:
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                pnl = (capital / entry_c - 1) * 100
                trades.append({"pnl": pnl, "date": data["time"].iloc[i], "reason": "exit"})
                pos = 0; shares = 0; loan = 0
        
        if pos == 0:
            # Entry on pullback (preferred) or crossover
            should_enter = False
            entry_type = ""
            if in_uptrend and pullback and rsi_ok:
                should_enter = True
                entry_type = "pullback"
            elif cross_up:
                should_enter = True
                entry_type = "crossover"
            
            if should_enter:
                pos = 1; entry_c = capital
                tb = capital * leverage; loan = tb - capital
                shares = (tb - tb * COM_RATE) / (price * (1 + SLIP_RATE))
                atr_val = atr[i] if not np.isnan(atr[i]) else price * 0.02
                trail_stop = price - 2.5 * atr_val
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        pnl = (capital / entry_c - 1) * 100
        trades.append({"pnl": pnl, "date": data["time"].iloc[-1], "reason": "final"})
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)
    
    closed = [t for t in trades if t["pnl"] != 0]
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]
    wr = len(wins) / len(closed) * 100 if closed else 0
    gp = sum(t["pnl"] for t in wins); gl = abs(sum(t["pnl"] for t in losses))
    pf = gp / gl if gl > 0 else 0
    
    return ret, monthly, len(closed), wr, pf, trades


# ====== MAIN COMPARISON ======
print("\n" + "=" * 100)
print("  STRATEGY COMPARISON — TRXUSDT (2026 test)")
print("=" * 100)

strategies = [
    ("Daily EMA(5,20) crossover", lambda l: backtest_crossover(df_daily, leverage=l)),
    ("4h EMA(5,20) crossover", lambda l: backtest_crossover(df_h4, leverage=l)),
    ("Daily pullback (relaxed)", lambda l: backtest_pullback_relaxed(df_daily, leverage=l)),
    ("4h pullback (relaxed)", lambda l: backtest_pullback_relaxed(df_h4, leverage=l)),
]

results_summary = []

for tf_name, strat_func in strategies:
    for lev in [1, 2, 3]:
        ret, monthly, ntrades, wr, pf, trades = strat_func(lev)
        results_summary.append((tf_name, lev, ret, monthly, ntrades, wr, pf))

# Show table
print(f"\n  {'Strategy':<35} {'Lev':>4} {'Ret%':>8} {'Mo%':>8} {'Trades':>7} {'WR%':>6} {'PF':>6}")
print(f"  {'-'*35} {'-'*4} {'-'*8} {'-'*8} {'-'*7} {'-'*6} {'-'*6}")
for name, lev, ret, monthly, nt, wr, pf in results_summary:
    flag = " ✅" if monthly >= 10 else ""
    print(f"  {name:<35} {lev:>4}x {ret:>+7.2f}% {monthly:>+7.2f}% {nt:>7d} {wr:>5.1f}% {pf:>5.2f}{flag}")

# Show best per category
print(f"\n{'='*100}")
print("  BEST STRATEGIES")
print(f"{'='*100}")

best_daily_1 = max([r for r in results_summary if "Daily EMA" in r[0]], key=lambda r: r[3])
best_4h_1 = max([r for r in results_summary if "4h EMA" in r[0]], key=lambda r: r[3])
best_daily_pb = max([r for r in results_summary if "Daily pullback" in r[0]], key=lambda r: r[3])
best_4h_pb = max([r for r in results_summary if "4h pullback" in r[0]], key=lambda r: r[3])

print(f"  Daily EMA(5,20) {best_daily_1[1]}x: {best_daily_1[2]:+.2f}% total, {best_daily_1[3]:+.2f}%/mo, {best_daily_1[4]} trades")
print(f"  4h EMA(5,20) {best_4h_1[1]}x: {best_4h_1[2]:+.2f}% total, {best_4h_1[3]:+.2f}%/mo, {best_4h_1[4]} trades")
print(f"  Daily pullback {best_daily_pb[1]}x: {best_daily_pb[2]:+.2f}% total, {best_daily_pb[3]:+.2f}%/mo, {best_daily_pb[4]} trades")
print(f"  4h pullback {best_4h_pb[1]}x: {best_4h_pb[2]:+.2f}% total, {best_4h_pb[3]:+.2f}%/mo, {best_4h_pb[4]} trades")

# Full history too
print(f"\n{'='*100}")
print("  FULL HISTORY (2023-2026) — 1x leverage")
print(f"{'='*100}")

for tf_name, strat_func in strategies:
    ret, monthly, ntrades, wr, pf, trades = strat_func(1)
    print(f"  {tf_name:<35} {ret:>+7.2f}% ({monthly:>+5.2f}%/mo) {ntrades:>4d} trades | WR: {wr:.1f}% PF: {pf:.2f}")

# Check: Daily 4x+ leverage for +10%/mo
print(f"\n{'='*100}")
print("  LEVERAGE SWEEP — Daily EMA(5,20)")
print(f"{'='*100}")

for lev in [1.0, 2.0, 3.0, 3.5, 4.0, 5.0]:
    ret, monthly, nt, wr, pf, trades = backtest_crossover(df_daily, leverage=lev)
    if monthly >= 10:
        print(f"  {lev:>4.1f}x -> {ret:+.2f}% total, {monthly:+.2f}%/mo ✅ >=10%/mo!")
    else:
        need = 10.0 / monthly if monthly > 0 else 99
        print(f"  {lev:>4.1f}x -> {ret:+.2f}% total, {monthly:+.2f}%/mo (need {need:.1f}x)")

print()
