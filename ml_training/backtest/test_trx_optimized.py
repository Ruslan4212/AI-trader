#!/usr/bin/env python3
"""TRXUSDT: Optimized Bollinger + 50/50 portfolio with EMA."""

import os, sys, warnings, numpy as np, pandas as pd
from itertools import product
warnings.filterwarnings("ignore")

INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.002

df = pd.read_csv("ml_training/data/crypto20/trxusdt_1d.csv", parse_dates=["time"])
df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
print(f"Data: {len(df)} rows")

close = df["close"].values; high = df["high"].values; low = df["low"].values

# Compute all indicators
def indicators(c, h, l):
    n = len(c)
    ema5 = pd.Series(c).ewm(span=5).mean().values
    ema20 = pd.Series(c).ewm(span=20).mean().values
    
    delta = np.diff(c)
    gain = np.where(delta>0,delta,0); loss = np.where(delta<0,-delta,0)
    avg_g = np.full(n, np.nan); avg_l = np.full(n, np.nan)
    avg_g[1:] = pd.Series(gain).rolling(14).mean().values
    avg_l[1:] = pd.Series(loss).rolling(14).mean().values
    rsi = np.full(n, 50.0)
    for i in range(14, n): rsi[i] = 100 - 100/(1+avg_g[i]/max(avg_l[i],1e-10))
    
    tr = np.maximum(h[1:]-l[1:], np.maximum(abs(h[1:]-c[:-1]), abs(l[1:]-c[:-1])))
    atr = np.full(n, np.nan)
    atr[14:] = pd.Series(tr).ewm(span=14).mean().values[13:]
    
    return ema5, ema20, rsi, atr

ema5, ema20, rsi, atr = indicators(close, high, low)


def bb_strategy(std=2.0, exit_on_upper=True, start="2026-01-01", end="2026-06-17", leverage=1.0):
    """
    Bollinger mean reversion with configurable parameters.
    - std: number of std devs for bands
    - exit_on_upper: if True, exit at upper band; if False, exit at middle band
    """
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    
    ma20 = pd.Series(close).rolling(20).mean().values
    std20 = pd.Series(close).rolling(20).std().values
    bb_lower = ma20 - std * std20
    bb_upper = ma20 + std * std20
    bb_mid = ma20
    
    capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0; trail_stop = 0
    trades = []
    
    for i in range(50, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end): break
        if data["time"].iloc[i] < pd.Timestamp(start): continue
        
        idx = data.index[i]
        price = close[idx]; atr_v = atr[idx] if not np.isnan(atr[idx]) else price*0.02
        
        below_lower = price < bb_lower[idx]
        exit_target = bb_upper[idx] if exit_on_upper else bb_mid[idx]
        above_exit = price > exit_target
        
        if pos == 1:
            trail_stop = max(trail_stop, price - 2.5 * atr_v)
            if above_exit or price < trail_stop:
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                if capital < 0: capital = 0
                pnl = (capital / entry_c - 1) * 100
                trades.append(pnl)
                pos = 0; shares = 0; loan = 0
        
        if pos == 0 and below_lower:
            pos = 1; entry_c = capital
            tb = capital * leverage; loan = tb - capital
            shares = (tb - tb*COM_RATE) / (price * (1+SLIP_RATE))
            trail_stop = price - 2.5 * atr_v
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        pnl = (capital / entry_c - 1) * 100
        trades.append(pnl)
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)
    nt = len(trades)
    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    wr = len(wins)/nt*100 if nt else 0
    gp = sum(wins); gl = sum(abs(l) for l in losses)
    pf = gp/gl if gl else 0
    
    return ret, monthly, nt, wr, pf


def bb_trend_filter(std=2.0, exit_on_upper=True, start="2026-01-01", end="2026-06-17", leverage=1.0):
    """BB mean reversion WITH trend filter: only buy when EMA5 > EMA20."""
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    
    ma20 = pd.Series(close).rolling(20).mean().values
    std20 = pd.Series(close).rolling(20).std().values
    bb_lower = ma20 - std * std20
    bb_upper = ma20 + std * std20
    bb_mid = ma20
    
    capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0; trail_stop = 0
    trades = []
    
    for i in range(50, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end): break
        if data["time"].iloc[i] < pd.Timestamp(start): continue
        
        idx = data.index[i]
        price = close[idx]; atr_v = atr[idx] if not np.isnan(atr[idx]) else price*0.02
        
        uptrend = ema5[idx] > ema20[idx]
        below_lower = price < bb_lower[idx]
        exit_target = bb_upper[idx] if exit_on_upper else bb_mid[idx]
        above_exit = price > exit_target
        
        if pos == 1:
            trail_stop = max(trail_stop, price - 2.5 * atr_v)
            if above_exit or price < trail_stop or (not uptrend and price < bb_mid[idx]):
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                if capital < 0: capital = 0
                pnl = (capital / entry_c - 1) * 100
                trades.append(pnl)
                pos = 0; shares = 0; loan = 0
        
        if pos == 0 and below_lower and uptrend:
            pos = 1; entry_c = capital
            tb = capital * leverage; loan = tb - capital
            shares = (tb - tb*COM_RATE) / (price * (1+SLIP_RATE))
            trail_stop = price - 2.5 * atr_v
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        pnl = (capital / entry_c - 1) * 100
        trades.append(pnl)
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)
    nt = len(trades)
    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    wr = len(wins)/nt*100 if nt else 0
    gp = sum(wins); gl = sum(abs(l) for l in losses)
    pf = gp/gl if gl else 0
    
    return ret, monthly, nt, wr, pf


def ema_simple(start="2026-01-01", end="2026-06-17", leverage=1.0):
    """Simple EMA(5,20) crossover baseline."""
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    
    capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0
    trades = []
    
    for i in range(20, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end): break
        if data["time"].iloc[i] < pd.Timestamp(start): continue
        idx = data.index[i]; price = close[idx]
        cu = ema5[idx] > ema20[idx] and ema5[idx-1] <= ema20[idx-1]
        cd = ema5[idx] < ema20[idx] and ema5[idx-1] >= ema20[idx-1]
        if pos == 1 and cd:
            ep = price * (1 - SLIP_RATE)
            capital = shares * ep * (1 - COM_RATE) - loan
            trades.append(capital/entry_c-1)
            pos=0; shares=0; loan=0
        if pos == 0 and cu:
            pos=1; entry_c=capital
            tb = capital * leverage; loan = tb - capital
            shares = (tb - tb*COM_RATE) / (price * (1+SLIP_RATE))
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)
    nt = len(trades)
    wins = sum(1 for t in trades if t > 0)
    wr = wins/nt*100 if nt else 0
    
    return ret, monthly, nt, wr


# ====== 1. BOLLINGER GRID SEARCH ======
print("=" * 100)
print("  [1] BOLLINGER OPTIMIZATION GRID on TRX Daily (2026, 1x)")
print("=" * 100)

results = []
for std, exit_upper in product([1.5, 1.8, 2.0, 2.5, 3.0], [True, False]):
    for tf in [False, True]:
        if tf:
            r, m, nt, wr, pf = bb_trend_filter(std=std, exit_on_upper=exit_upper, leverage=1.0)
        else:
            r, m, nt, wr, pf = bb_strategy(std=std, exit_on_upper=exit_upper, leverage=1.0)
        
        label = f"BB({std:.1f}, {'up' if exit_upper else 'mid'}, {'+tf' if tf else 'notf'})"
        results.append((label, r, m, nt, wr, pf))

results.sort(key=lambda x: x[2], reverse=True)

print(f"  {'Config':<35} {'Ret%':>8} {'Mo%':>8} {'Trades':>7} {'WR%':>6} {'PF':>6}")
print(f"  {'-'*35} {'-'*8} {'-'*8} {'-'*7} {'-'*6} {'-'*6}")
for r in results[:15]:
    print(f"  {r[0]:<35} {r[1]:>+7.2f}% {r[2]:>+7.2f}% {r[3]:>7d} {r[4]:>5.1f}% {r[5]:>5.2f}")

# Show top 3 at 2x and 3x
print(f"\n  Top 3 configs at 2x/3x:")
for label, _, _, nt, _, _ in results[:3]:
    for lev in [2, 3]:
        tf = "+tf" in label
        std = float(label.split("(")[1].split(",")[0])
        exit_up = "up" in label
        if tf:
            r, m, nt2, wr, pf = bb_trend_filter(std=std, exit_on_upper=exit_up, leverage=lev)
        else:
            r, m, nt2, wr, pf = bb_strategy(std=std, exit_on_upper=exit_up, leverage=lev)
        flag = " ✅" if m >= 10 else ""
        print(f"  {label:<30} {lev}x: {r:>+7.2f}% ({m:>+5.2f}%/mo) {nt2}tr PF{pf:.2f}{flag}")


# ====== 2. 50/50 PORTFOLIO: EMA + BOLLINGER ======
print(f"\n{'='*100}")
print("  [2] 50/50 PORTFOLIO: EMA(5,20) + Best Bollinger")
print(f"{'='*100}")

def portfolio_5050(bb_std=2.0, bb_exit_up=True, bb_tf=True, leverage=1.0, start="2026-01-01", end="2026-06-17"):
    """
    50/50 split: half capital in EMA(5,20), half in Bollinger.
    Independent trading, combined P&L.
    """
    half = INIT_CAP / 2
    
    # EMA leg
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    
    cap_ema = half; pos_e = 0; ec_e = half; sh_e = 0; ln_e = 0
    trades_e = []
    
    for i in range(20, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end): break
        if data["time"].iloc[i] < pd.Timestamp(start): continue
        idx = data.index[i]; p = close[idx]
        cu = ema5[idx] > ema20[idx] and ema5[idx-1] <= ema20[idx-1]
        cd = ema5[idx] < ema20[idx] and ema5[idx-1] >= ema20[idx-1]
        if pos_e == 1 and cd:
            ep = p * (1 - SLIP_RATE)
            cap_ema = sh_e * ep * (1 - COM_RATE) - ln_e
            trades_e.append(cap_ema/ec_e-1)
            pos_e=0; sh_e=0; ln_e=0; ec_e=cap_ema
        if pos_e == 0 and cu:
            pos_e=1; ec_e=cap_ema
            tb = cap_ema * leverage; ln_e = tb - cap_ema
            sh_e = (tb - tb*COM_RATE) / (p * (1+SLIP_RATE))
    
    if pos_e == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        cap_ema = sh_e * ep * (1 - COM_RATE) - ln_e
    
    # BB leg
    ma20 = pd.Series(close).rolling(20).mean().values
    std20 = pd.Series(close).rolling(20).std().values
    bb_lower = ma20 - bb_std * std20
    bb_upper = ma20 + bb_std * std20
    bb_mid = ma20
    
    cap_bb = half; pos_b = 0; ec_b = half; sh_b = 0; ln_b = 0; ts_b = 0
    trades_b = []
    
    for i in range(50, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end): break
        if data["time"].iloc[i] < pd.Timestamp(start): continue
        idx = data.index[i]; p = close[idx]; atr_v = atr[idx] if not np.isnan(atr[idx]) else p*0.02
        
        uptrend = ema5[idx] > ema20[idx]
        below = p < bb_lower[idx]
        exit_target = bb_upper[idx] if bb_exit_up else bb_mid[idx]
        above_exit = p > exit_target
        
        entry_ok = below and (not bb_tf or uptrend)
        
        if pos_b == 1:
            ts_b = max(ts_b, p - 2.5 * atr_v)
            exit_reason = (above_exit or p < ts_b)
            if bb_tf:
                exit_reason = exit_reason or (not uptrend and p < bb_mid[idx])
            if exit_reason:
                ep = p * (1 - SLIP_RATE)
                cap_bb = sh_b * ep * (1 - COM_RATE) - ln_b
                if cap_bb < 0: cap_bb = 0
                trades_b.append(cap_bb/ec_b-1)
                pos_b=0; sh_b=0; ln_b=0; ec_b=cap_bb
        
        if pos_b == 0 and entry_ok:
            pos_b=1; ec_b=cap_bb
            tb = cap_bb * leverage; ln_b = tb - cap_bb
            sh_b = (tb - tb*COM_RATE) / (p * (1+SLIP_RATE))
            ts_b = p - 2.5 * atr_v
    
    if pos_b == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        cap_bb = sh_b * ep * (1 - COM_RATE) - ln_b
    
    total = cap_ema + cap_bb
    ret = (total / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)
    
    all_trades = len(trades_e) + len(trades_b)
    
    return ret, monthly, all_trades, len(trades_e), len(trades_b)

# Best BB config
print(f"\n  Using best BB config: BB(2.0, exit_upper=True, trend_filter=True)")
print(f"  Portfolio: 50% EMA(5,20) + 50% BB(2.0, upper, tf)")

for lev in [1, 2, 3]:
    r, m, nt, nte, ntb = portfolio_5050(2.0, True, True, leverage=lev)
    flag = " ✅" if m >= 10 else ""
    print(f"\n  Leverage {lev}x:")
    print(f"  Return: {r:+.2f}% | Monthly: {m:+.2f}%/mo")
    print(f"  Trades: {nt} total ({nte} EMA + {ntb} BB)")
    if m < 10 and m > 0:
        print(f"  For +10%/mo: {10.0/m:.1f}x")

# Also show EMA standalone vs BB standalone vs portfolio at 2x
print(f"\n  Side-by-side at 2x:")
re_ema, me_ema, nte_ema, _ = ema_simple(leverage=2)
re_bb, me_bb, ntb_bb, _, _ = bb_strategy(2.0, True, leverage=2)
re_pf, me_pf, ntp, nte_p, ntb_p = portfolio_5050(2.0, True, True, leverage=2)
print(f"  EMA(5,20) only:   {re_ema:+.2f}% ({me_ema:+.2f}%/mo) | {nte_ema} trades")
print(f"  BB(2.0) only:     {re_bb:+.2f}% ({me_bb:+.2f}%/mo) | {ntb_bb} trades")
print(f"  50/50 portfolio:  {re_pf:+.2f}% ({me_pf:+.2f}%/mo) | {ntp} trades")


# ====== 3. BB ON HOUR/4H TRX ======
print(f"\n{'='*100}")
print("  [3] BOLLINGER ON 4h TRX (for more trades)")
print(f"{'='*100}")

# Load hourly, resample to 4h
import glob
hf = glob.glob("ml_training/data/crypto_hourly/*trx*")
if hf:
    dh = pd.read_csv(hf[0], parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    dh = dh.set_index("time")
    d4 = dh.resample("4h").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna().reset_index()
    print(f"4h data: {len(d4)} rows ({d4['time'].min()} to {d4['time'].max()})")
    
    c4 = d4["close"].values; h4 = d4["high"].values; l4 = d4["low"].values
    
    # Indicators for 4h
    e5_4 = pd.Series(c4).ewm(span=5).mean().values
    e20_4 = pd.Series(c4).ewm(span=20).mean().values
    
    m20_4 = pd.Series(c4).rolling(20).mean().values
    s20_4 = pd.Series(c4).rolling(20).std().values
    
    tr4 = np.maximum(h4[1:]-l4[1:], np.maximum(abs(h4[1:]-c4[:-1]), abs(l4[1:]-c4[:-1])))
    atr4 = np.full(len(c4), np.nan)
    atr4[14:] = pd.Series(tr4).ewm(span=14).mean().values[13:]
    
    # Test BB on 4h
    for std in [1.5, 2.0, 2.5]:
        for lev in [1, 2]:
            bbl = m20_4 - std * s20_4
            bbu = m20_4 + std * s20_4
            bbm = m20_4
            
            cap = INIT_CAP; pos = 0; ec = cap; sh = 0; ln = 0; ts = 0
            trades = []
            start_4h = pd.Timestamp("2026-01-01")
            end_4h = pd.Timestamp("2026-06-17")
            
            for i in range(50, len(d4)):
                if d4["time"].iloc[i] > end_4h: break
                if d4["time"].iloc[i] < start_4h: continue
                
                p = c4[i]; atr_v = atr4[i] if not np.isnan(atr4[i]) else p*0.02
                below = p < bbl[i]
                above_mid = p > bbm[i]
                
                if pos == 1:
                    ts = max(ts, p - 2.5 * atr_v)
                    if above_mid or p < ts:
                        ep = p * (1 - SLIP_RATE)
                        cap = sh * ep * (1 - COM_RATE) - ln
                        trades.append(cap/ec-1)
                        pos=0; sh=0; ln=0
                
                if pos == 0 and below:
                    pos=1; ec=cap
                    tb = cap * lev; ln = tb - cap
                    sh = (tb - tb*COM_RATE) / (p * (1+SLIP_RATE))
                    ts = p - 2.5 * atr_v
            
            if pos == 1:
                ep = c4[-1] * (1 - SLIP_RATE)
                cap = sh * ep * (1 - COM_RATE) - ln
            
            ret = (cap/INIT_CAP-1)*100
            nd = max((end_4h-start_4h).days, 1)
            mo = ret / max(nd/30.5,1)
            nt = len(trades)
            wins = sum(1 for t in trades if t > 0)
            wr = wins/nt*100 if nt else 0
            print(f"  4h BB({std}) {lev}x: {ret:+.2f}% ({mo:+.2f}%/mo) {nt}tr {wr:.0f}%WR")


# ====== 4. FINAL RANKING OF EVERYTHING ======
print(f"\n{'='*100}")
print("  FINAL RANKING — ALL TRX STRATEGIES (2026, 2x)")
print(f"{'='*100}")

all_strats = []

# EMA(5,20)
r, m, nt, _ = ema_simple(leverage=2)
all_strats.append(("EMA(5,20)", r, m, nt))

# BB(2.0) no TF
r, m, nt, _, _ = bb_strategy(2.0, True, leverage=2)
all_strats.append(("BB(2.0,upper)", r, m, nt))

# BB(2.0) with TF
r, m, nt, _, _ = bb_trend_filter(2.0, True, leverage=2)
all_strats.append(("BB(2.0,upper,tf)", r, m, nt))

# BB(1.8) no TF
r, m, nt, _, _ = bb_strategy(1.8, True, leverage=2)
all_strats.append(("BB(1.8,upper)", r, m, nt))

# BB(1.5) with TF
r, m, nt, _, _ = bb_trend_filter(1.5, True, leverage=2)
all_strats.append(("BB(1.5,upper,tf)", r, m, nt))

# BB(3.0) no TF
r, m, nt, _, _ = bb_strategy(3.0, True, leverage=2)
all_strats.append(("BB(3.0,upper)", r, m, nt))

# Portfolio 50/50
r, m, nt, _, _ = portfolio_5050(2.0, True, True, leverage=2)
all_strats.append(("50/50 EMA+BB(2.0)", r, m, nt))

# Best from grid
r, m, nt, _, _ = bb_strategy(2.0, False, leverage=2)  # exit at mid
all_strats.append(("BB(2.0,mid)", r, m, nt))

r, m, nt, _, _ = bb_trend_filter(2.0, False, leverage=2)
all_strats.append(("BB(2.0,mid,tf)", r, m, nt))

all_strats.sort(key=lambda x: x[1], reverse=True)

print(f"  {'Strategy':<30} {'Ret%':>8} {'Mo%':>8} {'Trades':>7} {'Goal':>6}")
print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*7} {'-'*6}")
for name, r, m, nt in all_strats:
    goal = "✅" if m >= 10 else (f"{10.0/m:.1f}x" if m > 0 else "❌")
    print(f"  {name:<30} {r:>+7.2f}% {m:>+7.2f}% {nt:>7d} {goal:>6}")

# BEST OVERALL at 3x
print(f"\n{'='*100}")
print("  BEST CONFIGURATIONS AT 3x LEVERAGE")
print(f"{'='*100}")

for name, r, m, nt in [
    ("EMA(5,20)", *ema_simple(leverage=3)[:3]),
    ("BB(2.0,upper)", *bb_strategy(2.0, True, leverage=3)[:3]),
    ("BB(2.0,upper,tf)", *bb_trend_filter(2.0, True, leverage=3)[:3]),
    ("50/50 EMA+BB", *portfolio_5050(2.0, True, True, leverage=3)[:3]),
]:
    goal = "✅" if m >= 10 else (f"need {10.0/m:.1f}x" if m > 0 else "❌")
    print(f"  {name:<25} {r:>+7.2f}% {m:>+7.2f}%/mo | {goal}")

print()
