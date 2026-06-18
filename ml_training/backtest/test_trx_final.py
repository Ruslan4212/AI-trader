#!/usr/bin/env python3
"""TRXUSDT final: Combined EMA + pullback add-ons + Bollinger reversion."""

import os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.002

df = pd.read_csv("ml_training/data/crypto20/trxusdt_1d.csv", parse_dates=["time"])
df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
print(f"Data: {len(df)} rows ({df['time'].min().date()} to {df['time'].max().date()})")

close = df["close"].values
high = df["high"].values
low = df["low"].values

def compute_all(close, high, low):
    s = pd.Series(close)
    ema5 = s.ewm(span=5, adjust=False).mean().values
    ema20 = s.ewm(span=20, adjust=False).mean().values
    ema50 = s.ewm(span=50, adjust=False).mean().values

    delta = s.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_g = gain.rolling(14).mean().values
    avg_l = loss.rolling(14).mean().values
    rsi = np.full(len(close), 50.0)
    for i in range(14, len(close)):
        rsi[i] = 100 - 100 / (1 + avg_g[i] / max(avg_l[i], 1e-10))

    tr = np.maximum(high[1:] - low[1:], np.maximum(abs(high[1:] - close[:-1]), abs(low[1:] - close[:-1])))
    atr = np.full(len(close), np.nan)
    atr[14:] = pd.Series(tr).ewm(span=14, adjust=False).mean().values[13:]

    ma20 = s.rolling(20).mean().values
    std20 = s.rolling(20).std().values
    bb_upper = ma20 + 2 * std20
    bb_lower = ma20 - 2 * std20
    bb_mid = ma20

    return ema5, ema20, ema50, rsi, atr, bb_upper, bb_lower, bb_mid

ema5, ema20, ema50, rsi, atr, bb_u, bb_l, bb_m = compute_all(close, high, low)

# ============ STRATEGY 1: COMBINED EMA + PULLBACK ADD-ONS ============
print("=" * 100)
print("  [1] COMBINED: EMA(5,20) entry + pullback add-ons during trend")
print("=" * 100)

def backtest_combined(leverage=3.0, start="2026-01-01", end="2026-06-17"):
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    capital = INIT_CAP
    active_positions = []
    pos_stats = []
    entries_log = []
    in_trade = False

    for i in range(50, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end):
            break
        price = close[i]
        idx = data.index[i]

        cross_up = ema5[idx] > ema20[idx] and ema5[idx-1] <= ema20[idx-1]
        cross_down = ema5[idx] < ema20[idx] and ema5[idx-1] >= ema20[idx-1]
        in_uptrend = ema5[idx] > ema20[idx]

        pullback = low[idx] <= ema20[idx] and close[idx] >= ema20[idx] * 0.97
        rsi_cap = rsi[idx] < 35 and rsi[idx] > rsi[idx-1]

        if in_trade and cross_down:
            for pos in active_positions:
                ep = price * (1 - SLIP_RATE)
                ret_val = pos["shares"] * ep * (1 - COM_RATE) - pos["loan"]
                pnl = (ret_val / pos["entry_capital"] - 1) * 100
                pos_stats.append({"pnl": pnl, "date": data["time"].iloc[i], "type": pos["type"]})
            total_capital = 0
            for pos in active_positions:
                ep = price * (1 - SLIP_RATE)
                total_capital += pos["shares"] * ep * (1 - COM_RATE) - pos["loan"]
            capital = max(total_capital, 0)
            active_positions = []
            in_trade = False

        if not in_trade and cross_up:
            in_trade = True
            entry_cap = capital * 0.5
            tb = entry_cap * leverage
            ln = tb - entry_cap
            sh = (tb - tb * COM_RATE) / (price * (1 + SLIP_RATE))
            active_positions.append({
                "entry_capital": entry_cap, "shares": sh, "loan": ln,
                "type": "base", "entry_date": data["time"].iloc[i]
            })
            entries_log.append({"date": data["time"].iloc[i], "type": "base", "price": price})

        if in_trade and in_uptrend and pullback and rsi_cap and len(active_positions) < 4:
            last_add_date = active_positions[-1]["entry_date"] if active_positions else pd.Timestamp.min
            days_since = (data["time"].iloc[i] - last_add_date).days
            if days_since >= 3:
                entry_cap = capital * 0.3
                tb = entry_cap * leverage
                ln = tb - entry_cap
                sh = (tb - tb * COM_RATE) / (price * (1 + SLIP_RATE))
                active_positions.append({
                    "entry_capital": entry_cap, "shares": sh, "loan": ln,
                    "type": "add", "entry_date": data["time"].iloc[i]
                })
                entries_log.append({"date": data["time"].iloc[i], "type": "add", "price": price})

    for pos in active_positions:
        ep = close[-1] * (1 - SLIP_RATE)
        ret_val = pos["shares"] * ep * (1 - COM_RATE) - pos["loan"]
        pnl = (ret_val / pos["entry_capital"] - 1) * 100
        pos_stats.append({"pnl": pnl, "date": data["time"].iloc[-1], "type": "final"})

    total_final = 0
    for pos in active_positions:
        ep = close[-1] * (1 - SLIP_RATE)
        total_final += pos["shares"] * ep * (1 - COM_RATE) - pos["loan"]
    final_capital = max(total_final, 0)

    ret = (final_capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)

    closed = pos_stats
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]
    wr = len(wins) / len(closed) * 100 if closed else 0
    gp = sum(t["pnl"] for t in wins); gl = abs(sum(t["pnl"] for t in losses))
    pf = gp / gl if gl > 0 else 0

    return ret, monthly, closed, entries_log, wr, pf

for lev in [1, 2, 3]:
    ret, monthly, trades, entries, wr, pf = backtest_combined(lev)
    base_trades = len([e for e in entries if e["type"] == "base"])
    add_trades = len([e for e in entries if e["type"] == "add"])
    print(f"\n  Leverage {lev}x:")
    print(f"  Return: {ret:+.2f}% | Monthly: {monthly:+.2f}%/mo")
    print(f"  Entries: {len(entries)} total ({base_trades} base + {add_trades} adds) | Exits: {len(trades)}")
    print(f"  Win rate: {wr:.1f}% | Profit factor: {pf:.2f}")
    if monthly >= 10:
        print(f"  ✅ +10%/mo ACHIEVED!")
    else:
        need = 10.0 / monthly if monthly > 0 else 99
        print(f"  For +10%/mo: {need:.1f}x leverage")

print(f"\n  Detailed trade log (2x):")
ret, monthly, trades, entries, wr, pf = backtest_combined(2)
print(f"  Entries:")
for e in entries:
    print(f"    {e['date'].date()} | {e['type']:>5} | Price: {e['price']:.4f}")
print(f"  Exits:")
for t in trades:
    print(f"    {t['date'].date()} | {t['type']} | PnL: {t['pnl']:+.2f}%")

# ============ STRATEGY 2: BOLLINGER MEAN REVERSION ============
print(f"\n{'='*100}")
print("  [2] BOLLINGER BANDS MEAN REVERSION on Daily TRX")
print(f"{'='*100}")

def backtest_bollinger(leverage=1.0, start="2026-01-01", end="2026-06-17"):
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0; trail_stop = 0
    trades = []

    for i in range(50, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end):
            break
        idx = data.index[i]
        price = close[idx]
        atr_val = atr[idx] if not np.isnan(atr[idx]) else price * 0.02
        bb_low = bb_l[idx]; bb_mid = bb_m[idx]
        below_lower = price < bb_low
        above_mid = price > bb_mid

        if pos == 1:
            trail_stop = max(trail_stop, price - 2.5 * atr_val)
            if above_mid or price < trail_stop:
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                if capital < 0: capital = 0
                pnl = (capital / entry_c - 1) * 100
                reason = "mid" if above_mid else "stop"
                trades.append({"pnl": pnl, "date": data["time"].iloc[i], "reason": reason})
                pos = 0; shares = 0; loan = 0

        if pos == 0 and below_lower:
            pos = 1; entry_c = capital
            tb = capital * leverage; loan = tb - capital
            shares = (tb - tb * COM_RATE) / (price * (1 + SLIP_RATE))
            trail_stop = price - 2.5 * atr_val

    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        pnl = (capital / entry_c - 1) * 100
        trades.append({"pnl": pnl, "date": data["time"].iloc[-1], "reason": "final"})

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
    ret, monthly, nt, wr, pf, trades = backtest_bollinger(lev)
    print(f"\n  Leverage {lev}x:")
    print(f"  Return: {ret:+.2f}% | Monthly: {monthly:+.2f}%/mo | Trades: {nt}")
    print(f"  Win rate: {wr:.1f}% | Profit factor: {pf:.2f}")
    if monthly >= 10:
        print(f"  ✅ +10%/mo ACHIEVED!")
    elif monthly > 0:
        need = 10.0 / monthly if monthly > 0 else 99
        print(f"  For +10%/mo: {need:.1f}x leverage")

print(f"\n  Trade log (1x):")
ret, monthly, nt, wr, pf, trades = backtest_bollinger(1)
for t in trades:
    print(f"    {t['date'].date()} | {t['reason']:>6} | PnL: {t['pnl']:+.2f}%")

# ============ STRATEGY 3: PURE PULLBACK ============
print(f"\n{'='*100}")
print("  [3] PURE PULLBACK (no daily trend filter) — touch EMA20 + RSI < 35")
print(f"{'='*100}")

def backtest_pure_pullback(leverage=1.0, start="2026-01-01", end="2026-06-17"):
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0; trail_stop = 0
    trades = []

    for i in range(50, len(data)):
        if data["time"].iloc[i] > pd.Timestamp(end):
            break
        idx = data.index[i]
        price = close[idx]
        atr_val = atr[idx] if not np.isnan(atr[idx]) else price * 0.02
        touch_ema20 = low[idx] <= ema20[idx] and close[idx] >= ema20[idx] * 0.97
        rsi_low = rsi[idx] < 35
        cross_down = ema5[idx] < ema20[idx] and ema5[idx-1] >= ema20[idx-1]
        rsi_high = rsi[idx] > 65

        if pos == 1:
            trail_stop = max(trail_stop, price - 2.5 * atr_val)
            exit_signal = cross_down or rsi_high or price < trail_stop
            if exit_signal:
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                pnl = (capital / entry_c - 1) * 100
                reason = "cross" if cross_down else ("rsi_over" if rsi_high else "stop")
                trades.append({"pnl": pnl, "date": data["time"].iloc[i], "reason": reason})
                pos = 0; shares = 0; loan = 0

        if pos == 0 and touch_ema20 and rsi_low:
            pos = 1; entry_c = capital
            tb = capital * leverage; loan = tb - capital
            shares = (tb - tb * COM_RATE) / (price * (1 + SLIP_RATE))
            trail_stop = price - 2.5 * atr_val

    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        pnl = (capital / entry_c - 1) * 100
        trades.append({"pnl": pnl, "date": data["time"].iloc[-1], "reason": "final"})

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
    ret, monthly, nt, wr, pf, trades = backtest_pure_pullback(lev)
    print(f"\n  Leverage {lev}x:")
    print(f"  Return: {ret:+.2f}% | Monthly: {monthly:+.2f}%/mo | Trades: {nt}")
    print(f"  Win rate: {wr:.1f}% | Profit factor: {pf:.2f}")
    if monthly >= 10:
        print(f"  ✅ +10%/mo ACHIEVED!")

# ============ STRATEGY 4: FULL HISTORY TEST ============
print(f"\n{'='*100}")
print("  [4] BEST STRATEGY — Full history (2023-2026)")
print(f"{'='*100}")

for lev in [1, 2]:
    ret, monthly, trades, entries, wr, pf = backtest_combined(leverage=lev, start="2023-01-01", end="2026-06-17")
    print(f"\n  Combined {lev}x (2023-2026):")
    print(f"  Return: {ret:+.2f}% | Monthly: {monthly:+.2f}%/mo")
    print(f"  Entries: {len(entries)} | Trades: {len(trades)} | WR: {wr:.1f}%")

for lev in [1, 2]:
    mask = (df["time"] >= "2023-01-01") & (df["time"] <= "2026-06-17")
    data = df[mask].copy().reset_index(drop=True)
    capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0; tlist = []
    for i in range(20, len(data)):
        idx = data.index[i]
        price = close[idx]
        cross_up = ema5[idx] > ema20[idx] and ema5[idx-1] <= ema20[idx-1]
        cross_down = ema5[idx] < ema20[idx] and ema5[idx-1] >= ema20[idx-1]
        if pos == 1 and cross_down:
            ep = price * (1 - SLIP_RATE)
            capital = shares * ep * (1 - COM_RATE) - loan
            tlist.append(capital / entry_c - 1)
            pos = 0; shares = 0; loan = 0
        if pos == 0 and cross_up:
            pos = 1; entry_c = capital
            tb = capital * lev; loan = tb - capital
            shares = (tb - tb * COM_RATE) / (price * (1 + SLIP_RATE))
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
    ret = (capital / INIT_CAP - 1) * 100
    monthly = ret / (1270 / 30.5)
    nt = len(tlist)
    wr = sum(1 for t in tlist if t > 0) / max(nt, 1) * 100
    print(f"  EMA(5,20) simple {lev}x: {ret:+.2f}% ({monthly:+.2f}%/mo) | {nt} trades")

# ============ FINAL SUMMARY ============
print(f"\n{'='*100}")
print("  FINAL SUMMARY — TRXUSDT (2026 YTD, 2x leverage)")
print(f"{'='*100}")

# Redo EMA simple 2026 for summary
mask = (df["time"] >= "2026-01-01") & (df["time"] <= "2026-06-17")
data = df[mask].copy().reset_index(drop=True)
capital = INIT_CAP; pos = 0; entry_c = capital; shares = 0; loan = 0; tlist = []
for i in range(20, len(data)):
    idx = data.index[i]
    price = close[idx]
    cu = ema5[idx] > ema20[idx] and ema5[idx-1] <= ema20[idx-1]
    cd = ema5[idx] < ema20[idx] and ema5[idx-1] >= ema20[idx-1]
    if pos == 1 and cd:
        ep = price * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        tlist.append(capital / entry_c - 1)
        pos = 0; shares = 0; loan = 0
    if pos == 0 and cu:
        pos = 1; entry_c = capital
        tb = capital * 2; loan = tb - capital
        shares = (tb - tb * COM_RATE) / (price * (1 + SLIP_RATE))
if pos == 1:
    ep = close[-1] * (1 - SLIP_RATE)
    capital = shares * ep * (1 - COM_RATE) - loan
ret1 = (capital / INIT_CAP - 1) * 100
nd = 167
m1 = ret1 / (nd / 30.5)
wr1 = sum(1 for t in tlist if t > 0) / max(len(tlist), 1) * 100

r2, m2, trades2, entries2, wr2, pf2 = backtest_combined(2)
r3, m3, nt3, wr3, pf3, _ = backtest_bollinger(2)
r4, m4, nt4, wr4, pf4, _ = backtest_pure_pullback(2)

print(f"\n  {'Strategy':<28} {'Ret%':>8} {'Mo%':>8} {'Trades':>6} {'WR%':>5}")
print(f"  {'-'*28} {'-'*8} {'-'*8} {'-'*6} {'-'*5}")
print(f"  {'1) EMA(5,20) simple':<28} {ret1:>+8.2f}% {m1:>+8.2f}%/mo {len(tlist):>5}tr {wr1:>4.0f}%")
print(f"  {'2) Combined + adds':<28} {r2:>+8.2f}% {m2:>+8.2f}%/mo {len(trades2):>5}tr {wr2:>4.0f}%")
print(f"  {'3) Bollinger reversion':<28} {r3:>+8.2f}% {m3:>+8.2f}%/mo {nt3:>5}tr {wr3:>4.0f}%")
print(f"  {'4) Pure pullback':<28} {r4:>+8.2f}% {m4:>+8.2f}%/mo {nt4:>5}tr {wr4:>4.0f}%")
print()
