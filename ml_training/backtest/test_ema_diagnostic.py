#!/usr/bin/env python3
"""Diagnostic: simple EMA(5,20) crossover on each pair individually."""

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
        if len(df) >= 200:
            pairs[name] = df
    except: pass

def backtest_single(name, df, start="2025-06-01", end="2026-06-17", leverage=1.0):
    mask = (df["time"] >= "2024-01-01") & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < 100: return None

    all_dates = pd.date_range(start=start, end=end, freq="D")
    close = data["close"].values.astype(float)
    high = data["high"].values.astype(float)
    low = data["low"].values.astype(float)

    ema5 = pd.Series(close).ewm(span=5, adjust=False).mean().values
    ema20 = pd.Series(close).ewm(span=20, adjust=False).mean().values

    tr = np.maximum(high[1:] - low[1:],
                    np.maximum(abs(high[1:] - close[:-1]), abs(low[1:] - close[:-1])))
    atr = pd.Series(tr).ewm(span=14, adjust=False).mean().values
    atr = np.concatenate([[np.nan]*14, atr[13:]])
    if len(atr) < len(close):
        atr = np.concatenate([[atr[0]]*(len(close)-len(atr)), atr])
    else:
        atr = atr[:len(close)]

    capital = INIT_CAP
    active = False
    entry_price = 0.0
    entry_cap = 0.0
    shares = 0.0
    loan = 0.0
    trailing_stop = 0.0
    trades = []

    for date in all_dates:
        mask = data["time"].dt.date == date.date()
        if not mask.any(): continue
        i = data[mask].index[0]
        if i >= len(close) or i < 1: continue

        price = close[i]
        atr_val = atr[i] if not np.isnan(atr[i]) else price * 0.05
        if atr_val <= 0: atr_val = price * 0.05

        ema_bull = ema5[i] > ema20[i]
        ema_bull_prev = ema5[i-1] > ema20[i-1]

        if active:
            if price < trailing_stop or not ema_bull:
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                if capital < 0: capital = 0
                pnl = (capital / entry_cap - 1) * 100
                reason = "stop" if price < trailing_stop else "ema_cross"
                trades.append({"pnl": round(pnl, 2), "date": date, "pair": name, "reason": reason})
                active = False; shares = 0.0; loan = 0.0

        if not active and ema_bull and not ema_bull_prev:
            entry_cap = capital
            total_bp = capital * leverage
            loan = total_bp - capital
            entry_price = price * (1 + SLIP_RATE)
            shares = (total_bp - total_bp * COM_RATE) / entry_price
            trailing_stop = price - 5 * atr_val
            active = True

        if active:
            new_stop = price - 5 * atr_val
            trailing_stop = max(trailing_stop, new_stop)

    if active:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        if capital < 0: capital = 0
        pnl = (capital / entry_cap - 1) * 100
        trades.append({"pnl": round(pnl, 2), "date": data["time"].iloc[-1], "pair": name, "reason": "final"})
        active = False

    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)

    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    wr = len(wins) / len(trades) * 100 if trades else 0
    gp = sum(t["pnl"] for t in wins)
    gl = abs(sum(t["pnl"] for t in losses))
    pf = gp / gl if gl > 0 else 0

    return {"ret": round(ret, 2), "monthly": round(monthly, 2), "trades": len(trades),
            "wr": round(wr, 1), "pf": round(pf, 2)}

print(f"{'Pair':<12} {'Return':>10} {'Monthly':>10} {'Trades':>7} {'WinRate':>8} {'PF':>6}")
print(f"{'-'*12} {'-'*10} {'-'*10} {'-'*7} {'-'*8} {'-'*6}")

results = []
for name, df in sorted(pairs.items()):
    r = backtest_single(name, df)
    if r:
        results.append((name, r))
        print(f"  {name:<12} {r['ret']:>+8.2f}% {r['monthly']:>+8.2f}% {r['trades']:>5d}   {r['wr']:>5.1f}%  {r['pf']:>5.2f}")

print(f"\n{'='*70}")
print("  Different periods for TRXUSDT")
print(f"{'='*70}")
for period_label, (s, e) in [("2024 H2", ("2024-07-01", "2024-12-31")),
                               ("2025 H1", ("2025-01-01", "2025-06-30")),
                               ("2025 H2", ("2025-07-01", "2025-12-31")),
                               ("2026 YTD", ("2026-01-01", "2026-06-17")),
                               ("2025 Full", ("2025-01-01", "2025-12-31"))]:
    if "TRXUSDT" in pairs:
        r = backtest_single("TRXUSDT", pairs["TRXUSDT"], start=s, end=e)
        if r:
            print(f"  {period_label:<12} Return: {r['ret']:>+8.2f}%  Monthly: {r['monthly']:>+8.2f}%  Trades: {r['trades']}  WR: {r['wr']}%")

print(f"\n{'='*70}")
print("  Different periods for BTCUSDT")
print(f"{'='*70}")
for period_label, (s, e) in [("2024 H2", ("2024-07-01", "2024-12-31")),
                               ("2025 H1", ("2025-01-01", "2025-06-30")),
                               ("2025 H2", ("2025-07-01", "2025-12-31")),
                               ("2026 YTD", ("2026-01-01", "2026-06-17")),
                               ("2025 Full", ("2025-01-01", "2025-12-31"))]:
    if "BTCUSDT" in pairs:
        r = backtest_single("BTCUSDT", pairs["BTCUSDT"], start=s, end=e)
        if r:
            print(f"  {period_label:<12} Return: {r['ret']:>+8.2f}%  Monthly: {r['monthly']:>+8.2f}%  Trades: {r['trades']}  WR: {r['wr']}%")
