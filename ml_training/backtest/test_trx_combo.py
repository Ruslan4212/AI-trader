#!/usr/bin/env python3
"""TRX: Low std BB + combo entry strategies for more trades."""

import os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.002

df = pd.read_csv("ml_training/data/crypto20/trxusdt_1d.csv", parse_dates=["time"])
df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
print(f"Data: {len(df)} rows")

close = df["close"].values; high = df["high"].values; low = df["low"].values

# Indicators
def indicators(c, h, l):
    n = len(c)
    ema5 = pd.Series(c).ewm(span=5).mean().values
    ema20 = pd.Series(c).ewm(span=20).mean().values
    
    delta = np.diff(c)
    gain = np.where(delta>0,delta,0); loss = np.where(delta<0,-delta,0)
    avg_g = np.concatenate([[np.nan], pd.Series(gain).rolling(14).mean().values])
    avg_l = np.concatenate([[np.nan], pd.Series(loss).rolling(14).mean().values])
    rsi = np.full(n, 50.0)
    for i in range(14, n): rsi[i] = 100 - 100/(1+avg_g[i]/max(avg_l[i],1e-10))
    
    tr = np.maximum(h[1:]-l[1:], np.maximum(abs(h[1:]-c[:-1]), abs(l[1:]-c[:-1])))
    atr = np.full(n, np.nan)
    atr[14:] = pd.Series(tr).ewm(span=14).mean().values[13:]
    
    return ema5, ema20, rsi, atr

ema5, ema20, rsi, atr = indicators(close, high, low)

# BB arrays
ma20 = pd.Series(close).rolling(20).mean().values
std20 = pd.Series(close).rolling(20).std().values


def run_bb(std, exit_target="upper", start="2026-01-01", end="2026-06-17", leverage=1.0):
    """
    BB mean reversion.
    - Entry: close < lower BB
    - Exit: close > exit_target (upper, mid, or rsi65)
    - Trailing stop: 2.5x ATR
    """
    data = df[(df["time"] >= start) & (df["time"] <= end)].copy().reset_index(drop=True)
    
    bbl = ma20 - std * std20
    bbu = ma20 + std * std20
    bbm = ma20
    
    capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0; ts = 0
    trades = []
    
    for i in range(50, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end): break
        idx = data.index[i]
        p = close[idx]; atr_v = atr[idx] if not np.isnan(atr[idx]) else p*0.02
        
        below = p < bbl[idx]
        
        # Determine exit condition
        if exit_target == "upper":
            exit_hit = p > bbu[idx]
        elif exit_target == "mid":
            exit_hit = p > bbm[idx]
        elif exit_target == "rsi65":
            exit_hit = rsi[idx] > 65
        elif exit_target == "rsi70":
            exit_hit = rsi[idx] > 70
        else:
            exit_hit = p > bbm[idx]
        
        if pos == 1:
            ts = max(ts, p - 2.5 * atr_v)
            if exit_hit or p < ts:
                ep = p * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                if capital < 0: capital = 0
                pnl = (capital / entry_c - 1) * 100
                trades.append(pnl)
                pos = 0; shares = 0; loan = 0
        
        if pos == 0 and below:
            pos = 1; entry_c = capital
            tb = capital * leverage; loan = tb - capital
            shares = (tb - tb*COM_RATE) / (p * (1+SLIP_RATE))
            ts = p - 2.5 * atr_v
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)
    nt = len(trades)
    wins = sum(1 for t in trades if t > 0)
    wr = wins/nt*100 if nt else 0
    gp = sum(t for t in trades if t > 0)
    gl = sum(abs(t) for t in trades if t <= 0)
    pf = gp/gl if gl else 0
    
    return ret, monthly, nt, wr, pf, trades


def run_combo(std=2.0, exit_target="upper", start="2026-01-01", end="2026-06-17", leverage=1.0):
    """
    COMBO entry: enter on EITHER:
    - EMA(5,20) crossover
    - BB lower band touch
    
    Exit: EMA(5) < EMA(20) crossover OR trailing stop
    This gives more trades than either alone.
    """
    data = df[(df["time"] >= start) & (df["time"] <= end)].copy().reset_index(drop=True)
    
    bbl = ma20 - std * std20
    bbu = ma20 + std * std20
    bbm = ma20
    
    capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0; ts = 0
    trades = []
    entry_log = []
    
    for i in range(50, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end): break
        if data["time"].iloc[i] < pd.Timestamp(start): continue
        idx = data.index[i]
        p = close[idx]; atr_v = atr[idx] if not np.isnan(atr[idx]) else p*0.02
        
        ema_cross_up = ema5[idx] > ema20[idx] and ema5[idx-1] <= ema20[idx-1]
        ema_cross_down = ema5[idx] < ema20[idx] and ema5[idx-1] >= ema20[idx-1]
        below_bb = p < bbl[idx]
        
        # Exit at upper BB or RSI or trailing stop
        if exit_target == "upper":
            exit_hit = p > bbu[idx]
        elif exit_target == "rsi70":
            exit_hit = rsi[idx] > 70
        else:
            exit_hit = p > bbm[idx]
        
        if pos == 1:
            ts = max(ts, p - 2.5 * atr_v)
            if ema_cross_down or exit_hit or p < ts:
                ep = p * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                if capital < 0: capital = 0
                pnl = (capital / entry_c - 1) * 100
                trades.append(pnl)
                pos = 0; shares = 0; loan = 0
        
        if pos == 0 and (ema_cross_up or below_bb):
            entry_type = "ema" if ema_cross_up else "bb"
            pos = 1; entry_c = capital
            tb = capital * leverage; loan = tb - capital
            shares = (tb - tb*COM_RATE) / (p * (1+SLIP_RATE))
            ts = p - 2.5 * atr_v
            entry_log.append(entry_type)
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)
    nt = len(trades)
    wins = sum(1 for t in trades if t > 0)
    wr = wins/nt*100 if nt else 0
    gp = sum(t for t in trades if t > 0)
    gl = sum(abs(t) for t in trades if t <= 0)
    pf = gp/gl if gl else 0
    
    return ret, monthly, nt, wr, pf, trades, entry_log


# ====== 1. LOW STD BB GRID ======
print("=" * 100)
print("  [1] LOW STD BOLLINGER (more signals)")
print("=" * 100)

print(f"\n  {'Config':<30} {'1x Ret%':>8} {'1x Mo%':>8} {'Tr':>4} {'WR%':>5} {'PF':>6}  |  {'2x Ret%':>8} {'2x Mo%':>8} {'Tr':>4}")
print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*4} {'-'*5} {'-'*6}  |  {'-'*8} {'-'*8} {'-'*4}")

for std in [1.2, 1.3, 1.5, 1.8, 2.0, 2.5]:
    for exit_t in ["upper", "mid"]:
        r1, m1, nt1, wr1, pf1, _ = run_bb(std, exit_t, leverage=1.0)
        r2, m2, nt2, _, _, _ = run_bb(std, exit_t, leverage=2.0)
        
        flag = " ✅" if m2 >= 10 else (" ⚡" if nt2 >= 4 else "  ")
        print(f"  BB({std:.1f},{exit_t:<7}) {r1:>+7.2f}% {m1:>+7.2f}% {nt1:>4d} {wr1:>4.0f}% {pf1:>5.2f}  |  {r2:>+7.2f}% {m2:>+7.2f}% {nt2:>4d}{flag}")


# ====== 2. COMBO STRATEGY ======
print(f"\n{'='*100}")
print("  [2] COMBO: EMA crossover OR BB lower band")
print(f"{'='*100}")

print(f"\n  {'Config':<35} {'1x Ret%':>8} {'1x Mo%':>8} {'Tr':>4} {'WR%':>5} {'PF':>6}  |  {'2x Ret%':>8} {'2x Mo%':>8} {'Tr':>4}")
print(f"  {'-'*35} {'-'*8} {'-'*8} {'-'*4} {'-'*5} {'-'*6}  |  {'-'*8} {'-'*8} {'-'*4}")

for std in [1.2, 1.5, 2.0]:
    for exit_t in ["upper", "rsi70"]:
        r1, m1, nt1, wr1, pf1, tr1, el1 = run_combo(std, exit_t, leverage=1.0)
        r2, m2, nt2, _, _, _, _ = run_combo(std, exit_t, leverage=2.0)
        
        ema_ents = sum(1 for e in el1 if e == "ema")
        bb_ents = sum(1 for e in el1 if e == "bb")
        flag = " ✅" if m2 >= 10 else (" ⚡" if nt2 >= 5 else "  ")
        print(f"  Combo({std:.1f},{exit_t:<6}) {r1:>+7.2f}% {m1:>+7.2f}% {nt1:>4d} {wr1:>4.0f}% {pf1:>5.2f}  |  {r2:>+7.2f}% {m2:>+7.2f}% {nt2:>4d}{flag}")
        print(f"   Entries: {ema_ents} EMA + {bb_ents} BB")


# ====== 3. FULL TRADE LOG FOR BEST CONFIGS ======
print(f"\n{'='*100}")
print("  [3] TRADE LOGS FOR BEST CONFIGS (2x)")
print(f"{'='*100}")

# BB(1.5, upper) at 2x
print(f"\n  --- BB(1.5, upper) 2x ---")
r, m, nt, wr, pf, trades = run_bb(1.5, "upper", leverage=2.0)
print(f"  Total: {r:+.2f}% ({m:+.2f}%/mo), {nt} trades")
for i, t in enumerate(trades):
    print(f"  Trade {i+1}: PnL {t:+.2f}%")

# BB(1.3, mid) at 2x  
print(f"\n  --- BB(1.3, mid) 2x ---")
r, m, nt, wr, pf, trades = run_bb(1.3, "mid", leverage=2.0)
print(f"  Total: {r:+.2f}% ({m:+.2f}%/mo), {nt} trades")
for i, t in enumerate(trades):
    print(f"  Trade {i+1}: PnL {t:+.2f}%")

# Combo(2.0, upper) at 2x
print(f"\n  --- Combo(2.0, upper) 2x ---")
r, m, nt, wr, pf, trades, entry_log = run_combo(2.0, "upper", leverage=2.0)
print(f"  Total: {r:+.2f}% ({m:+.2f}%/mo), {nt} trades")
ema_c = sum(1 for e in entry_log if e == "ema")
bb_c = sum(1 for e in entry_log if e == "bb")
print(f"  Entries: {ema_c} EMA, {bb_c} BB")
for i, t in enumerate(trades):
    print(f"  Trade {i+1}: PnL {t:+.2f}%")

# Combo(1.5, upper) at 2x
print(f"\n  --- Combo(1.5, upper) 2x ---")
r, m, nt, wr, pf, trades, entry_log = run_combo(1.5, "upper", leverage=2.0)
print(f"  Total: {r:+.2f}% ({m:+.2f}%/mo), {nt} trades")
ema_c = sum(1 for e in entry_log if e == "ema")
bb_c = sum(1 for e in entry_log if e == "bb")
for i, t in enumerate(trades):
    print(f"  Trade {i+1}: PnL {t:+.2f}%")


# ====== 4. BEST OF EACH CATEGORY ======
print(f"\n{'='*100}")
print("  [4] BEST OF EACH CATEGORY (2x, 2026)")
print(f"{'='*100}")

results = []

# EMA
# Actually run proper EMA
data = df[(df["time"] >= "2026-01-01") & (df["time"] <= "2026-06-17")].copy().reset_index(drop=True)
cap = INIT_CAP; pos = 0; ec = cap; sh = 0; ln = 0; trs = []
for i in range(30, len(data)):
    if data["time"].iloc[i] > pd.Timestamp("2026-06-17"): break
    idx = data.index[i]; p = close[idx]
    cu = ema5[idx] > ema20[idx] and ema5[idx-1] <= ema20[idx-1]
    cd = ema5[idx] < ema20[idx] and ema5[idx-1] >= ema20[idx-1]
    if pos == 1 and cd:
        ep = p * (1 - SLIP_RATE)
        cap = sh * ep * (1 - COM_RATE) - ln
        trs.append(cap/ec-1)
        pos=0; sh=0; ln=0
    if pos == 0 and cu:
        pos=1; ec=cap
        tb = cap * 2; ln = tb - cap
        sh = (tb - tb*COM_RATE) / (p * (1+SLIP_RATE))
if pos == 1:
    ep = close[-1] * (1 - SLIP_RATE)
    cap = sh * ep * (1 - COM_RATE) - ln
r_ema = (cap/INIT_CAP-1)*100
m_ema = r_ema / max(167/30.5,1)
nt_ema = len(trs)
results.append(("EMA(5,20)", r_ema, m_ema, nt_ema))

# BB(1.2, upper)
r, m, nt, _, _, _ = run_bb(1.2, "upper", leverage=2.0)
results.append(("BB(1.2,upper)", r, m, nt))

# BB(1.5, upper)
r, m, nt, _, _, _ = run_bb(1.5, "upper", leverage=2.0)
results.append(("BB(1.5,upper)", r, m, nt))

# BB(2.0, upper)
r, m, nt, _, _, _ = run_bb(2.0, "upper", leverage=2.0)
results.append(("BB(2.0,upper)", r, m, nt))

# BB(1.3, mid)
r, m, nt, _, _, _ = run_bb(1.3, "mid", leverage=2.0)
results.append(("BB(1.3,mid)", r, m, nt))

# Combo(2.0, upper)
r, m, nt, _, _, _, _ = run_combo(2.0, "upper", leverage=2.0)
results.append(("Combo(2.0,up)", r, m, nt))

# Combo(1.5, upper)
r, m, nt, _, _, _, _ = run_combo(1.5, "upper", leverage=2.0)
results.append(("Combo(1.5,up)", r, m, nt))

results.sort(key=lambda x: x[1], reverse=True)

print(f"  {'Strategy':<20} {'Ret%':>8} {'Mo%':>8} {'Trades':>7} {'Goal':>6}")
print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*7} {'-'*6}")
for name, r, m, nt in results:
    goal = "✅" if m >= 10 else (f"{10.0/m:.1f}x" if m > 0 else "❌")
    print(f"  {name:<20} {r:>+7.2f}% {m:>+7.2f}% {nt:>7d} {goal:>6}")

# Full history test for best BB
print(f"\n{'='*100}")
print("  [5] FULL HISTORY (2023-2026) — Best BB configs")
print(f"{'='*100}")

for std in [1.3, 1.5, 2.0]:
    for exit_t in ["upper", "mid"]:
        r, m, nt, wr, pf, _ = run_bb(std, exit_t, start="2023-01-01", end="2026-06-17", leverage=2.0)
        print(f"  BB({std:.1f},{exit_t}) 2x: {r:+.2f}% ({m:+.2f}%/mo) | {nt}tr WR{wr:.0f}% PF{pf:.2f}")

print()
