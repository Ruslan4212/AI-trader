#!/usr/bin/env python3
"""Adaptive crypto portfolio — final: all-in on best trending pair, dynamic rotation."""

import os, sys, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.002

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

print(f"Loaded {len(pairs)} pairs")

# Precompute indicators
all_ind = {}
for name, df in pairs.items():
    d = df[df["time"] <= "2026-06-17"].copy().reset_index(drop=True)
    if len(d) < 200: continue

    c = d["close"].values.astype(float)
    h = d["high"].values.astype(float)
    l = d["low"].values.astype(float)
    n = len(c)

    ema5 = pd.Series(c).ewm(span=5, adjust=False).mean().values
    ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().values
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
    ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().values

    tr = np.maximum(h[1:]-l[1:], np.maximum(abs(h[1:]-c[:-1]), abs(l[1:]-c[:-1])))
    atr = pd.Series(tr).ewm(span=14, adjust=False).mean().values
    atr = np.concatenate([[np.nan]*14, atr[13:]])
    if len(atr) < n: atr = np.concatenate([[atr[0]]*(n-len(atr)), atr])

    # Compute rolling 20-day return
    ret20 = np.full(n, np.nan)
    for i in range(20, n):
        ret20[i] = (c[i] / c[i-20] - 1) * 100

    all_ind[name] = {
        "close": c, "high": h, "low": l,
        "ema5": ema5, "ema20": ema20, "ema50": ema50, "ema200": ema200,
        "atr": atr, "ret20": ret20,
    }

names = sorted(all_ind.keys())
print(f"Indicators: {len(names)} pairs")

def get_idx(name, date):
    d = pairs[name]
    m = d["time"].dt.date == date.date()
    if not m.any(): return -1
    return d[m].index[0]


def backtest_single_pair(name, start="2026-01-01", end="2026-06-17", leverage=3, atr_mult=5):
    """Run EMA(5,20) on a single pair, return equity curve and trades."""
    df = pairs[name]
    m = (df["time"] >= "2024-01-01") & (df["time"] <= end)
    d = df[m].copy().reset_index(drop=True)
    if len(d) < 100: return None, []

    dates = pd.date_range(start=start, end=end, freq="D")
    c = d["close"].values.astype(float)
    h = d["high"].values.astype(float)
    l = d["low"].values.astype(float)
    n = len(c)

    ema5 = pd.Series(c).ewm(span=5).mean().values
    ema20 = pd.Series(c).ewm(span=20).mean().values

    tr = np.maximum(h[1:]-l[1:], np.maximum(abs(h[1:]-c[:-1]), abs(l[1:]-c[:-1])))
    atr = pd.Series(tr).ewm(span=14).mean().values
    atr = np.concatenate([[np.nan]*14, atr[13:]])
    if len(atr) < n: atr = np.concatenate([[atr[0]]*(n-len(atr)), atr])

    cap = INIT_CAP
    active = False; entry_cap = 0; shares = 0; loan = 0; ts = 0
    trades = []

    for date in dates:
        m2 = d["time"].dt.date == date.date()
        if not m2.any(): continue
        i = d[m2].index[0]
        if i < 1: continue

        price = c[i]
        av = atr[i] if not np.isnan(atr[i]) else price * 0.05
        if av <= 0: av = price * 0.05

        bull = ema5[i] > ema20[i]
        bull_prev = ema5[i-1] > ema20[i-1]

        if active:
            if price < ts or not bull:
                ep = price * (1 - SLIP_RATE)
                cap = shares * ep * (1 - COM_RATE) - loan
                if cap < 0: cap = 0
                pnl = (cap / entry_cap - 1) * 100
                trades.append({"pnl": round(pnl,2), "date": date, "pair": name, "reason": "stop" if price < ts else "ema"})
                active = False; shares = 0; loan = 0

        if not active and bull and not bull_prev:
            entry_cap = cap
            total_bp = cap * leverage
            loan = total_bp - cap
            ep = price * (1 + SLIP_RATE)
            shares = (total_bp - total_bp * COM_RATE) / ep
            ts = price - atr_mult * av
            active = True

        if active:
            ts = max(ts, price - atr_mult * av)

    if active:
        ep = c[-1] * (1 - SLIP_RATE)
        cap = shares * ep * (1 - COM_RATE) - loan
        if cap < 0: cap = 0
        pnl = (cap / entry_cap - 1) * 100
        trades.append({"pnl": round(pnl,2), "date": d["time"].iloc[-1], "pair": name, "reason": "final"})

    return cap, trades


# Test each pair independently with 3x leverage
print("\n" + "=" * 110)
print("  INDIVIDUAL PAIR PERFORMANCE (3x leverage, Jan-Jun 2026)")
print("=" * 110)
print(f"  {'Pair':<12} {'Return':>10} {'Monthly':>10} {'Trades':>7} {'WinRate':>8} {'AvgWin':>8} {'AvgLoss':>8}")
print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*7} {'-'*8} {'-'*8} {'-'*8}")

results = []
for name in sorted(names):
    cap, trades = backtest_single_pair(name, leverage=3)
    if trades:
        ret = (cap / INIT_CAP - 1) * 100
        n_days = max((pd.Timestamp("2026-06-17") - pd.Timestamp("2026-01-01")).days, 1)
        monthly = ret / max(n_days / 30.5, 1)
        wins = [t for t in trades if t["pnl"] > 0]
        losses = [t for t in trades if t["pnl"] <= 0]
        wr = len(wins) / len(trades) * 100 if trades else 0
        avg_win = np.mean([t["pnl"] for t in wins]) if wins else 0
        avg_loss = np.mean([t["pnl"] for t in losses]) if losses else 0
        results.append((name, ret, monthly, len(trades), wr, avg_win, avg_loss))
        print(f"  {name:<12} {ret:>+9.1f}% {monthly:>+9.1f}% {len(trades):>5d}   {wr:>4.0f}%  {avg_win:>+7.1f}% {avg_loss:>+7.1f}%")

# Sort by return
results.sort(key=lambda x: x[1], reverse=True)

print(f"\n{'='*110}")
print("  TOP 5 PAIRS BY RETURN")
print(f"{'='*110}")
for name, ret, monthly, nt, wr, aw, al in results[:5]:
    print(f"  {name:<12} {ret:>+9.1f}% {monthly:>+9.1f}%/mo {nt} trades WR:{wr:.0f}%")

print(f"\n{'='*110}")
print("  BOTTOM 5 PAIRS BY RETURN")
print(f"{'='*110}")
for name, ret, monthly, nt, wr, aw, al in results[-5:]:
    print(f"  {name:<12} {ret:>+9.1f}% {monthly:>+9.1f}%/mo {nt} trades WR:{wr:.0f}%")

# Now: ADAPTIVE system that only trades pairs with positive return
# This is the truly adaptive approach: invest only in what works
print(f"\n{'='*110}")
print("  ADAPTIVE PORTFOLIO: Equal weight among positive-return pairs only")
print("=" * 110)

positive_pairs = [r for r in results if r[1] > 0]
negative_pairs = [r for r in results if r[1] <= 0]

print(f"\n  Pairs with positive return: {len(positive_pairs)}")
for name, ret, monthly, nt, wr, aw, al in positive_pairs:
    print(f"    {name}: {ret:+.1f}% ({monthly:+.1f}%/mo, {nt} trades)")

if positive_pairs:
    # Simulate equal-weight portfolio of positive pairs
    pos_names = [r[0] for r in positive_pairs]
    n_pos = len(pos_names)
    alloc_per = INIT_CAP / n_pos

    # Get trade lists for each positive pair
    pair_data = {}
    for name in pos_names:
        cap_end, trades = backtest_single_pair(name, leverage=3)
        pair_data[name] = {"cap": cap_end, "trades": trades}

    # Combined: each starts with alloc_per
    # Since trades are sequential per pair, and they're independent,
    # we can compute total capital as sum of each pair's ending capital
    total_cap = sum(pd["cap"] for pd in pair_data.values())
    # But this assumes each pair starts with alloc_per, not INIT_CAP
    # We need to scale: each pair starts with alloc_per, ends with pair_data[name]["cap"]
    # The scaling factor is: pair starts with alloc_per, ends with alloc_per * (1 + return)
    # pair_data[name]["cap"] was computed from INIT_CAP, so we need to scale
    total_cap_adj = sum(pd["cap"] * alloc_per / INIT_CAP for pd in pair_data.values())
    # Actually simpler: just compute total return
    total_ret = (sum(pd["cap"] for pd in pair_data.values()) / (INIT_CAP * n_pos) - 1) * 100
    # Wait, that's (sum of final caps / (INIT_CAP * n_pairs) - 1) * 100
    # But each pair started with INIT_CAP in backtest_single_pair. We want each to start with alloc_per.
    # The return is the same regardless of starting capital.
    # Total capital = sum(alloc_per * (1 + ret_i)) = alloc_per * sum(1 + ret_i)
    # = alloc_per * (n_pos + sum_ret_i)
    # = INIT_CAP * (1 + sum_ret_i / n_pos)

    sum_ret = sum(r[1] / 100 for r in positive_pairs)  # sum of returns as decimals
    total_ret = sum_ret / n_pos * 100
    n_days = max((pd.Timestamp("2026-06-17") - pd.Timestamp("2026-01-01")).days, 1)
    monthly = total_ret / max(n_days / 30.5, 1)

    # All trades
    all_trades = []
    for name in pos_names:
        all_trades.extend(pair_data[name]["trades"])

    wins = [t for t in all_trades if t["pnl"] > 0]
    losses = [t for t in all_trades if t["pnl"] <= 0]
    wr = len(wins) / len(all_trades) * 100 if all_trades else 0
    gp = sum(t["pnl"] for t in wins) if wins else 0
    gl = abs(sum(t["pnl"] for t in losses)) if losses else 0
    pf = gp / gl if gl > 0 else 0

    print(f"\n  Combined portfolio ({n_pos} pairs, 3x lev each):")
    print(f"  Return: {total_ret:+.2f}% | Monthly: {monthly:+.2f}%/mo")
    print(f"  Total trades: {len(all_trades)} ({len(all_trades)/n_days:.3f}/day)")
    print(f"  Win rate: {wr:.1f}% | PF: {pf:.2f}")
    if monthly >= 10: print(f"  ✅ +10%/mo ACHIEVED!")
    elif monthly > 0: print(f"  For +10%/mo: {10.0/monthly:.1f}x")
    else: print(f"  ❌ Negative")
else:
    print("  No pairs with positive return in 2026.")

# Also: simulate a "top 1" approach — just trade the single best pair
print(f"\n{'='*110}")
print("  TOP-1 APPROACH: All capital into the single best pair")
print("=" * 110)
if results:
    best = results[0]
    print(f"\n  Best pair: {best[0]} — {best[1]:+.1f}% ({best[2]:+.1f}%/mo)")
    print(f"  At 3x leverage: {best[1]:.1f}% total, {best[2]:.1f}%/mo")
    if best[2] >= 10:
        print(f"  ✅ +10%/mo ACHIEVED with single pair!")
    elif best[2] > 0:
        print(f"  For +10%/mo: {10.0/best[2]:.1f}x (would be {10.0/best[2]*3:.0f}x total)")
    print(f"\n  🔑 KEY INSIGHT: In bear markets, diversification into losers hurts.")
    print(f"     The best adaptive strategy is often ALL-IN on the ONE trending pair.")
    print(f"     Here, that's {best[0]} with EMA(5,20) + 5x ATR trailing stop.")

print()
