#!/usr/bin/env python3
"""Simple, clean crypto backtest - no complex features, just pure EMA."""
import os, glob, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

DATA_DIR = "ml_training/data/crypto20"
INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.002

def test_ema_simple(df, fast, slow, start="2026-01-01", end="2026-06-17"):
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < slow + 5:
        return None

    close = data["close"].values
    ema_f = pd.Series(close).ewm(span=fast, adjust=False).mean().values
    ema_s = pd.Series(close).ewm(span=slow, adjust=False).mean().values

    capital = INIT_CAP
    in_position = False
    entry_price = 0
    entry_capital = INIT_CAP

    for i in range(slow, len(data)):
        price = close[i]
        above = ema_f[i] > ema_s[i]
        was_above = ema_f[i-1] > ema_s[i-1]

        if not in_position and above and not was_above:
            entry_price = price * (1 + SLIP_RATE)
            entry_capital = capital
            in_position = True

        elif in_position and not above and was_above:
            exit_price = price * (1 - SLIP_RATE)
            capital = entry_capital * (exit_price / entry_price) * (1 - COM_RATE) * (1 - COM_RATE)
            in_position = False

    if in_position:
        exit_price = close[-1] * (1 - SLIP_RATE)
        capital = entry_capital * (exit_price / entry_price) * (1 - COM_RATE) * (1 - COM_RATE)

    total_return = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = total_return / max(n_days / 30.5, 1)

    # Re-run to count trades
    inp = False; buys = 0; sells = 0; wins = 0; losses = 0
    eq = [INIT_CAP]; entry_p = 0; entry_c = 0
    for i in range(slow, len(data)):
        price = close[i]
        above = ema_f[i] > ema_s[i]
        was_above = ema_f[i-1] > ema_s[i-1]
        if not inp and above and not was_above:
            entry_p = price * (1 + SLIP_RATE)
            entry_c = eq[-1]
            inp = True; buys += 1
        elif inp and not above and was_above:
            exit_p = price * (1 - SLIP_RATE)
            new_cap = entry_c * (exit_p / entry_p) * (1 - COM_RATE) * (1 - COM_RATE)
            pnl = (new_cap / entry_c - 1) * 100
            eq.append(new_cap)
            if pnl > 0: wins += 1
            else: losses += 1
            sells += 1
            inp = False
    if inp:
        exit_p = close[-1] * (1 - SLIP_RATE)
        new_cap = entry_c * (exit_p / entry_p) * (1 - COM_RATE) * (1 - COM_RATE)
        pnl = (new_cap / entry_c - 1) * 100
        eq.append(new_cap)
        sells += 1
        if pnl > 0: wins += 1
        else: losses += 1

    wr = wins / sells * 100 if sells > 0 else 0

    eq_arr = np.array(eq)
    peak = np.maximum.accumulate(eq_arr)
    dd = (eq_arr - peak) / peak
    maxdd = float(np.min(dd)) * 100

    daily_ret = pd.Series(close[slow:]).pct_change().dropna()
    sharpe = float(np.mean(daily_ret) / np.std(daily_ret) * np.sqrt(365)) if np.std(daily_ret) > 1e-10 else 0

    return {
        "return_pct": round(total_return, 2),
        "monthly_pct": round(monthly, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(maxdd, 2),
        "trades": sells,
        "win_rate_pct": round(wr, 1),
    }


def main():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*_1d.csv")))
    print(f"Found {len(files)} data files in {DATA_DIR}")
    for f in files:
        sz = os.path.getsize(f)
        print(f"  {os.path.basename(f):20s} ({sz:>7,} bytes)")
    print()

    configs = [
        (12, 20, "EMA(12,20)"),
        (12, 26, "EMA(12,26)"),
        (10, 30, "EMA(10,30)"),
        (8, 20,  "EMA(8,20)"),
        (15, 30, "EMA(15,30)"),
        (5, 20,  "EMA(5,20)"),
        (20, 50, "EMA(20,50)"),
        (30, 100,"EMA(30,100)"),
    ]

    all_rows = []

    for fpath in files:
        name = os.path.basename(fpath).replace("_1d.csv", "").upper()

        try:
            df = pd.read_csv(fpath, parse_dates=["time"])
            df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
        except Exception as e:
            print(f"  Error loading {name}: {e}")
            continue

        if len(df) < 150:
            print(f"  {name}: only {len(df)} rows, skip")
            continue

        for fast, slow, label in configs:
            res = test_ema_simple(df, fast, slow, "2026-01-01", "2026-06-17")
            if res is None:
                continue
            all_rows.append((name, fast, slow, label, res))

    print(f"  Total results: {len(all_rows)} (pair x config)")
    print(f"\n{'='*110}")
    print(f"  ALL RESULTS — 2026 TEST (1x leverage, Jan 1 - Jun 17)")
    print(f"{'='*110}")
    print(f"  {'Pair':<10} {'Config':<14} {'Return':>8} {'Monthly':>8} {'Sharpe':>7} {'DD':>7} {'Trades':>5} {'Win%':>5}  {'Note'}")
    print(f"  {'-'*10} {'-'*14} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*5} {'-'*5}  {'-'*20}")

    for name, fast, slow, label, res in sorted(all_rows, key=lambda x: x[4]["monthly_pct"], reverse=True):
        note = ""
        if res["monthly_pct"] > 3:
            note = f"✅ {10.0/res['monthly_pct']:.1f}x->10%/mo"
        elif res["monthly_pct"] > 0:
            note = "💰 profitable"
        elif res["monthly_pct"] == 0:
            note = "⚪ no trades"
        print(f"  {name:<10} {label:<14} {res['return_pct']:>+7.2f}% {res['monthly_pct']:>+7.2f}% "
              f"{res['sharpe']:>7.3f} {res['max_dd_pct']:>6.2f}% {res['trades']:>4d} {res['win_rate_pct']:>4.1f}%  {note}")

    profitable = [r for _, _, _, _, r in all_rows if r["monthly_pct"] > 0]
    very_good = [r for _, _, _, _, r in all_rows if r["monthly_pct"] > 3]

    print(f"\n{'='*110}")
    print(f"  SUMMARY")
    print(f"{'='*110}")
    print(f"  Total (pair x config): {len(all_rows)}")
    print(f"  Profitable (>0%/mo): {len(profitable)}")
    print(f"  Good (>3%/mo): {len(very_good)}")

    if profitable:
        avg_mo = np.mean([r["monthly_pct"] for r in profitable])
        print(f"  Avg monthly (profitable): {avg_mo:+.2f}%/mo")

    # Per-pair best (to see how many pairs work with SOME config)
    by_pair = {}
    for name, fast, slow, label, res in all_rows:
        if name not in by_pair or res["monthly_pct"] > by_pair[name][4]["monthly_pct"]:
            by_pair[name] = (name, fast, slow, label, res)

    profitable_pairs = sum(1 for v in by_pair.values() if v[4]["monthly_pct"] > 0)
    print(f"\n  Pairs with at least 1 profitable config: {profitable_pairs}/{len(by_pair)}")

    print(f"\n  TOP 5:")
    for idx, (name, fast, slow, label, res) in enumerate(
        sorted(by_pair.values(), key=lambda x: x[4]["monthly_pct"], reverse=True)[:5], 1):
        print(f"    {idx}. {name} {label}: {res['monthly_pct']:+.2f}%/mo, DD: {res['max_dd_pct']:.1f}%")

    print(f"\n  BOTTOM 5:")
    for idx, (name, fast, slow, label, res) in enumerate(
        sorted(by_pair.values(), key=lambda x: x[4]["monthly_pct"])[:5], 1):
        print(f"    {idx}. {name} {label}: {res['monthly_pct']:+.2f}%/mo, DD: {res['max_dd_pct']:.1f}%")

    print()

if __name__ == "__main__":
    main()
