#!/usr/bin/env python3
"""Cross-validate combo strategy on full history + other pairs."""

import os, sys, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.002

def compute(close, high, low):
    n = len(close)
    ema5 = pd.Series(close).ewm(span=5).mean().values
    ema20 = pd.Series(close).ewm(span=20).mean().values
    
    delta = np.diff(close)
    gain = np.where(delta>0,delta,0); loss = np.where(delta<0,-delta,0)
    avg_g = np.concatenate([[np.nan], pd.Series(gain).rolling(14).mean().values])
    avg_l = np.concatenate([[np.nan], pd.Series(loss).rolling(14).mean().values])
    rsi = np.full(n, 50.0)
    for i in range(14, n): rsi[i] = 100 - 100/(1+avg_g[i]/max(avg_l[i],1e-10))
    
    ma20 = pd.Series(close).rolling(20).mean().values
    std20 = pd.Series(close).rolling(20).std().values
    bb_upper = ma20 + 2 * std20
    bb_lower = ma20 - 2 * std20
    
    tr = np.maximum(high[1:]-low[1:], np.maximum(abs(high[1:]-close[:-1]), abs(low[1:]-close[:-1])))
    atr = np.full(n, np.nan)
    atr[14:] = pd.Series(tr).ewm(span=14).mean().values[13:]
    
    return ema5, ema20, rsi, bb_upper, bb_lower, atr


def backtest_combo(df, std=2.0, exit_mode="rsi70", start="2026-01-01", end="2026-06-17", leverage=1.0):
    """
    Combo entry: EMA(5,20) crossover OR BB(std) lower band
    Exit depends on exit_mode:
    - "rsi70": exit when RSI > 70
    - "upper": exit when price > upper BB
    - "cross": exit when EMA(5) < EMA(20) cross
    """
    close = df["close"].values; high = df["high"].values; low = df["low"].values
    ema5, ema20, rsi, bb_u, bb_l, atr = compute(close, high, low)
    
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    
    # Adjust BB for std parameter
    ma20 = pd.Series(close).rolling(20).mean().values
    std20 = pd.Series(close).rolling(20).std().values
    bbl = ma20 - std * std20
    bbu = ma20 + std * std20
    
    capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0; ts = 0
    trades = []; entry_log = []
    
    for i in range(50, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end): break
        if data["time"].iloc[i] < pd.Timestamp(start): continue
        idx = data.index[i]
        p = close[idx]; atr_v = atr[idx] if not np.isnan(atr[idx]) else p*0.02
        
        ema_cu = ema5[idx] > ema20[idx] and ema5[idx-1] <= ema20[idx-1]
        ema_cd = ema5[idx] < ema20[idx] and ema5[idx-1] >= ema20[idx-1]
        below_bb = p < bbl[idx]
        
        # Determine exit
        if exit_mode == "rsi70":
            exit_hit = rsi[idx] > 70
        elif exit_mode == "rsi65":
            exit_hit = rsi[idx] > 65
        elif exit_mode == "upper":
            exit_hit = p > bbu[idx]
        elif exit_mode == "cross":
            exit_hit = ema_cd
        else:
            exit_hit = p > bbl[idx] + 2 * atr_v
        
        if pos == 1:
            ts = max(ts, p - 2.5 * atr_v)
            if exit_hit or p < ts:
                ep = p * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                if capital < 0: capital = 0
                pnl = (capital / entry_c - 1) * 100
                trades.append(pnl)
                pos = 0; shares = 0; loan = 0
        
        if pos == 0 and (ema_cu or below_bb):
            entry_type = "ema" if ema_cu else "bb"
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
    ema_c = sum(1 for e in entry_log if e == "ema")
    bb_c = sum(1 for e in entry_log if e == "bb")
    
    return ret, monthly, nt, wr, pf, ema_c, bb_c, trades


# Load TRX
print("=" * 100)
print("  TRXUSDT: COMBO CROSS-VALIDATION")
print("=" * 100)

fpath = "ml_training/data/crypto20/trxusdt_1d.csv"
if not os.path.exists(fpath):
    fpath = "ml_training/data/crypto/trxusdt_1d.csv"
df_trx = pd.read_csv(fpath, parse_dates=["time"]).dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
print(f"TRX: {len(df_trx)} rows")

# 1. Compare all exit modes on 2026 at 1x
print(f"\n===== EXIT MODE COMPARISON (2026, 1x) =====")
print(f"  {'Exit Mode':<12} {'Ret%':>8} {'Mo%':>8} {'Trades':>7} {'WR%':>6} {'PF':>6} {'EMA':>4} {'BB':>4}")
print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*7} {'-'*6} {'-'*6} {'-'*4} {'-'*4}")

for em in ["rsi70", "rsi65", "upper", "cross"]:
    r, m, nt, wr, pf, ec, bc, trades = backtest_combo(df_trx, 2.0, em, leverage=1.0)
    print(f"  {em:<12} {r:>+7.2f}% {m:>+7.2f}% {nt:>7d} {wr:>5.1f}% {pf:>5.2f} {ec:>4d} {bc:>4d}")

# 2. Full history (2023-2026) at 1x and 2x
print(f"\n===== FULL HISTORY (2023-2026) =====")
print(f"  {'Exit Mode':<12} {'Lev':>4} {'Ret%':>10} {'Mo%':>8} {'Trades':>7} {'WR%':>6} {'PF':>6}")
print(f"  {'-'*12} {'-'*4} {'-'*10} {'-'*8} {'-'*7} {'-'*6} {'-'*6}")

for em in ["rsi70", "rsi65", "upper", "cross"]:
    for lev in [1, 2]:
        r, m, nt, wr, pf, ec, bc, trades = backtest_combo(df_trx, 2.0, em, start="2023-01-01", leverage=lev)
        flag = " ✅" if m >= 10 else ""
        print(f"  {em:<12} {lev:>4}x {r:>+9.2f}% {m:>+7.2f}% {nt:>7d} {wr:>5.1f}% {pf:>5.2f}{flag}")

# 3. Best config: full trade log
print(f"\n===== BEST: Combo(2.0, rsi70) at 2x — TRADE LOG =====")

r, m, nt, wr, pf, ec, bc, trades = backtest_combo(df_trx, 2.0, "rsi70", leverage=2.0)
print(f"  2026 Total: {r:+.2f}% ({m:+.2f}%/mo) | {nt} trades | WR {wr:.0f}% | PF {pf:.2f}")
print(f"  Entries: {ec} EMA + {bc} BB")
for i, t in enumerate(trades):
    print(f"  Trade {i+1}: {t:+.2f}%")

# 4. Other pairs test
print(f"\n" + "=" * 100)
print("  OTHER CRYPTO PAIRS: Combo(2.0, rsi70) at 2x")
print("=" * 100)

# Load all pairs
files = []
for d in ["ml_training/data/crypto20", "ml_training/data/crypto"]:
    if os.path.exists(d):
        files.extend(glob.glob(os.path.join(d, "*_1d.csv")) or glob.glob(os.path.join(d, "*_daily.csv")))
files = sorted(set(files))

print(f"\n  {'Pair':<12} {'2026 1x%':>9} {'2026 2x%':>9} {'Trades':>7} {'WR%':>5} {'FullHist%':>10} {'FullMo%':>8}")
print(f"  {'-'*12} {'-'*9} {'-'*9} {'-'*7} {'-'*5} {'-'*10} {'-'*8}")

for fpath in files:
    name = os.path.basename(fpath).replace("_1d.csv", "").replace("_daily.csv", "").upper()
    try:
        pdf = pd.read_csv(fpath, parse_dates=["time"]).dropna(subset=["close"])
        pdf = pdf.sort_values("time").reset_index(drop=True)
        if len(pdf) < 100: continue
    except: continue
    
    # 2026 test
    r26, m26, nt, wr, pf, _, _, _ = backtest_combo(pdf, 2.0, "rsi70", leverage=1.0)
    r26_2, _, _, _, _, _, _, _ = backtest_combo(pdf, 2.0, "rsi70", leverage=2.0)
    
    # Full history
    rfull, mfull, _, _, _, _, _, _ = backtest_combo(pdf, 2.0, "rsi70", start="2023-01-01", leverage=1.0)
    
    flag = " ✅" if r26 > 0 else ""
    print(f"  {name:<12} {r26:>+8.2f}% {r26_2:>+8.2f}% {nt:>7d} {wr:>4.0f}% {rfull:>+9.2f}% {mfull:>+7.2f}%{flag}")

# 5. Portfolio of all profitable pairs
print(f"\n" + "=" * 100)
print("  PORTFOLIO: All pairs with positive 2026 return")
print("=" * 100)

# Filter TRX specifically
print(f"\n  BEST SINGLE-ASSET STRATEGY: TRXUSDT Combo(2.0, rsi70)")
for lev in [1.0, 1.5, 2.0, 2.5]:
    r, m, nt, wr, pf, _, _, _ = backtest_combo(df_trx, 2.0, "rsi70", leverage=lev)
    print(f"  {lev:>4.1f}x → {r:+.2f}% total, {m:+.2f}%/mo, {nt} trades | WR {wr:.0f}% PF {pf:.2f}")

print(f"\n  MINIMUM LEVERAGE FOR +10%/mo:")
for lev in np.arange(0.5, 3.5, 0.25):
    r, m, nt, wr, pf, _, _, _ = backtest_combo(df_trx, 2.0, "rsi70", leverage=lev)
    if m >= 10:
        print(f"  ✅ {lev:.2f}x gives {m:.2f}%/mo")
        break
else:
    print(f"  Not achievable even at 3x")

print()
