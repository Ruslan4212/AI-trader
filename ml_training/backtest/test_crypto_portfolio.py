#!/usr/bin/env python3
"""Multi-pair daily EMA(5,20) portfolio. Equal weight per pair."""

import os, sys, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.002

# Find data
data_dirs = ["ml_training/data/crypto20", "ml_training/data/crypto", "ml_training/data/crypto_hourly"]
files = []
for d in data_dirs:
    if os.path.exists(d):
        files.extend(glob.glob(os.path.join(d, "*_1d.csv")))
        files.extend(glob.glob(os.path.join(d, "*_daily.csv")))
files = sorted(set(files))

print(f"Found {len(files)} daily data files")
for f in files[:5]:
    print(f"  {os.path.basename(f)}")
if len(files) > 5:
    print(f"  ... and {len(files)-5} more")

# Load all pairs
pairs = {}
for fpath in files:
    name = os.path.basename(fpath).replace("_1d.csv", "").replace("_daily.csv", "").upper()
    try:
        df = pd.read_csv(fpath, parse_dates=["time"]).dropna(subset=["close"])
        df = df.sort_values("time").reset_index(drop=True)
        if len(df) >= 100:
            pairs[name] = df
    except:
        pass

print(f"\nLoaded {len(pairs)} pairs")

def backtest_pair_ema(df, fast=5, slow=20, start="2026-01-01", end="2026-06-17", leverage=1.0):
    """EMA crossover backtest for a single pair. Returns final capital + trades list."""
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < slow + 5:
        return INIT_CAP / len(pairs), []
    
    close = data["close"].values
    ema_f = pd.Series(close).ewm(span=fast, adjust=False).mean().values
    ema_s = pd.Series(close).ewm(span=slow, adjust=False).mean().values
    
    capital = INIT_CAP / len(pairs)
    pos = 0; entry_c = capital; entry_p = 0; shares = 0; loan = 0
    trades = []
    
    for i in range(slow + 1, len(data)):
        price = close[i]
        above = ema_f[i] > ema_s[i]
        was_above = ema_f[i-1] > ema_s[i-1]
        
        if pos == 1 and not above:
            ep = price * (1 - SLIP_RATE)
            capital = shares * ep * (1 - COM_RATE) - loan
            if capital < 0: capital = 0
            pnl = (capital / entry_c - 1) * 100
            trades.append({"pnl": pnl, "time": data["time"].iloc[i]})
            pos = 0; shares = 0; loan = 0
        
        if pos == 0 and above and not was_above:
            pos = 1; entry_c = capital
            total_bp = capital * leverage; loan = total_bp - capital
            entry_p = price * (1 + SLIP_RATE)
            shares = (total_bp - total_bp * COM_RATE) / entry_p
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        if capital < 0: capital = 0
        pnl = (capital / entry_c - 1) * 100
        trades.append({"pnl": pnl, "time": data["time"].iloc[-1]})
    
    return capital, trades

# ===== MAIN TEST =====
print("=" * 100)
print("  MULTI-PAIR DAILY EMA(5,20) PORTFOLIO")
print(f"  {len(pairs)} pairs × EMA(5,20) long-only, equal weight, 2026 test")
print("=" * 100)

for lev in [1, 2, 3]:
    total_capital = 0.0
    all_trades = []
    pair_results = []
    
    for name, df in pairs.items():
        capital, trades = backtest_pair_ema(df, 5, 20, leverage=lev)
        total_capital += capital
        all_trades.extend(trades)
        
        pair_ret = (capital / (INIT_CAP / len(pairs)) - 1) * 100
        pair_results.append((name, len(trades), pair_ret))
    
    ret = (total_capital / INIT_CAP - 1) * 100
    n_days = (pd.Timestamp("2026-06-17") - pd.Timestamp("2026-01-01")).days
    monthly = ret / max(n_days / 30.5, 1)
    tpd = len(all_trades) / n_days
    
    wins = [t for t in all_trades if t["pnl"] > 0]
    losses = [t for t in all_trades if t["pnl"] <= 0]
    wr = len(wins) / len(all_trades) * 100 if all_trades else 0
    
    caps = [INIT_CAP]
    for t in all_trades:
        caps.append(caps[-1] * (1 + t["pnl"]/100))
    eq_arr = np.array(caps)
    if len(eq_arr) > 1:
        peak = np.maximum.accumulate(eq_arr)
        dd = (eq_arr - peak) / peak
        maxdd = float(np.min(dd)) * 100
    else:
        maxdd = 0
    
    print(f"\n  LEVERAGE {lev}x:")
    print(f"  Return: {ret:+.2f}% | Monthly: {monthly:+.2f}%/mo | Trades: {len(all_trades)} ({tpd:.2f}/day)")
    print(f"  Win rate: {wr:.1f}% | Max DD: {maxdd:.1f}%")
    
    if monthly > 0:
        need = 10.0 / monthly
        print(f"  For +10%/mo: {need:.1f}x (current {lev}x, DD at target ~{maxdd*need:.0f}%)")
    
    pair_results.sort(key=lambda x: x[2], reverse=True)
    profitable = sum(1 for r in pair_results if r[2] > 0)
    print(f"  Profitable pairs: {profitable}/{len(pair_results)}")
    print(f"\n  Top pairs:")
    for name, nt, pr in pair_results[:5]:
        print(f"    {name:<10} {nt:>3d} trades, {pr:+.2f}%")

# Best config details
print("\n" + "=" * 100)
print("  BEST CONFIG DETAILS (3x leverage)")
print("=" * 100)

best_lev = 3
total_capital = 0.0
all_trades = []
pair_details = []

for name, df in pairs.items():
    capital, trades = backtest_pair_ema(df, 5, 20, leverage=best_lev)
    total_capital += capital
    all_trades.extend(trades)
    
    pair_ret = (capital / (INIT_CAP / len(pairs)) - 1) * 100
    wins = [t for t in trades if t["pnl"] > 0]
    wr_p = len(wins) / len(trades) * 100 if trades else 0
    gp = sum(t["pnl"] for t in wins)
    gl = abs(sum(t["pnl"] for t in trades if t["pnl"] <= 0))
    pf_p = gp / gl if gl > 0 else 0
    
    pair_details.append((name, len(trades), wr_p, pf_p, pair_ret))

pair_details.sort(key=lambda x: x[4], reverse=True)

print(f"\n  {'Pair':<10} {'Trades':>7} {'Win%':>7} {'PF':>7} {'Return':>10}")
print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*7} {'-'*10}")
for name, nt, wr_p, pf_p, pr in pair_details:
    print(f"  {name:<10} {nt:>7d} {wr_p:>6.1f}% {pf_p:>6.2f} {pr:>+9.2f}%")

ret = (total_capital / INIT_CAP - 1) * 100
monthly = ret / max((pd.Timestamp("2026-06-17") - pd.Timestamp("2026-01-01")).days / 30.5, 1)
profitable = sum(1 for r in pair_details if r[4] > 0)

print(f"\n  {'='*50}")
print(f"  PORTFOLIO TOTAL ({best_lev}x):")
print(f"    Return: {ret:+.2f}%")
print(f"    Monthly: {monthly:+.2f}%/mo")
print(f"    Trades: {len(all_trades)}")
print(f"    Profitable pairs: {profitable}/{len(pair_details)}")
if monthly >= 10:
    print(f"    \u2705 10%/mo ACHIEVED!")
else:
    print(f"    For +10%/mo: need {10.0/monthly:.1f}x")
print()
