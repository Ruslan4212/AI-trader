#!/usr/bin/env python3
"""Compare Multi-TF 1h+4h EMA(12,120) on SBER stocks vs USDRUB forex.
SBER hourly aggregated from 10-min MOEX data. USDRUB native hourly.
"""

import os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

COM_RATE = 0.0005
SLIP_RATE = 0.001
INIT_CAP = 20000.0


def aggregate_sber_hourly():
    """Create hourly SBER from 10-min MOEX parquet data (2023–2026)."""
    out_path = "/tmp/SBER_hourly_2026.csv"
    dfs = []
    for f in ["ml_training/data/raw/moex_10min_2023_2025.parquet",
              "ml_training/data/raw/moex_10min_2026.parquet"]:
        if os.path.exists(f):
            df = pd.read_parquet(f)
            s = df[df["symbol"] == "SBER"].copy()
            if len(s):
                dfs.append(s)
                print(f"  Loaded {len(s)} SBER rows from {f}")
    if not dfs:
        print("  ERROR: No SBER 10-min data found!")
        return None
    sber = pd.concat(dfs, ignore_index=True).sort_values("time").reset_index(drop=True)
    sber_h = sber.resample("1h", on="time").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    sber_h = sber_h.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    sber_h.to_csv(out_path, index=False)
    print(f"  Aggregated to {len(sber_h)} hourly rows -> {out_path}")
    print(f"  Range: {sber_h['time'].min()} → {sber_h['time'].max()}")
    return sber_h


def run_bt(df, start, end, lev=1.0, label=""):
    """Multi-TF 1h+4h EMA(12,120) — correct leverage accounting."""
    mask = (df["time"] >= start) & (df["time"] <= end)
    d = df[mask].copy().reset_index(drop=True)
    if len(d) < 200:
        return None, f"<200 rows ({len(d)})"

    close = d["close"].values

    # 1h EMAs
    e12_1 = pd.Series(close).ewm(span=12, adjust=False).mean().values
    e120_1 = pd.Series(close).ewm(span=120, adjust=False).mean().values

    # 4h EMAs
    d4 = d.resample("4h", on="time").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna().reset_index()
    c4 = d4["close"].values
    e12_4 = pd.Series(c4).ewm(span=12, adjust=False).mean().values
    e120_4 = pd.Series(c4).ewm(span=120, adjust=False).mean().values

    # Map 4h -> 1h
    d["e12_4"] = np.nan
    d["e120_4"] = np.nan
    for i, row in d4.iterrows():
        if i >= 120:
            d.loc[d["time"] == row["time"], "e12_4"] = e12_4[i]
            d.loc[d["time"] == row["time"], "e120_4"] = e120_4[i]
    d["e12_4"] = d["e12_4"].ffill()
    d["e120_4"] = d["e120_4"].ffill()

    # Verify signals exist
    valid4 = d["e12_4"].notna() & d["e120_4"].notna()
    sig_1h = (e12_1 > e120_1).astype(int) * 2 - 1  # 1 or -1
    sig_4h = ((d["e12_4"] > d["e120_4"]).astype(int) * 2 - 1).where(valid4).values

    cap = float(INIT_CAP)
    pos = 0
    entry_p = 0.0
    entry_c = 0.0
    shares = 0.0
    loan = 0.0
    trades = []
    eq = [INIT_CAP]

    first_i = 130  # warmup

    for i in range(first_i, len(d)):
        p = close[i]
        s1 = sig_1h[i]
        s4 = sig_4h[i] if i < len(sig_4h) else 0
        if np.isnan(s4):
            continue

        if pos == 0:
            if s1 == 1 and s4 == 1:  # long
                total = cap * lev
                loan = total - cap
                entry_p = p * (1 + SLIP_RATE)
                entry_c = cap
                comm = total * COM_RATE
                shares = (total - comm) / entry_p
                pos = 1
                trades.append({"i": i, "t": "LONG", "p": entry_p, "eq_before": cap})
            elif s1 == -1 and s4 == -1:  # short
                total = cap * lev
                loan = total - cap
                entry_p = p * (1 - SLIP_RATE)
                entry_c = cap
                comm = total * COM_RATE
                shares = (total - comm) / entry_p  # notional shares for short
                pos = -1
                trades.append({"i": i, "t": "SHORT", "p": entry_p, "eq_before": cap})
        elif pos == 1 and (s1 == -1 or s4 == -1):
            ep = p * (1 - SLIP_RATE)
            gross = shares * ep * (1 - COM_RATE)
            cap = gross - loan
            if cap < 0: cap = 0
            pnl = (cap / entry_c - 1) * 100
            trades.append({"i": i, "t": "LONG_CLOSE", "p": ep, "eq_after": cap, "pnl%": round(pnl, 2)})
            eq.append(cap)
            pos = 0; shares = 0; loan = 0
        elif pos == -1 and (s1 == 1 or s4 == 1):
            ep = p * (1 + SLIP_RATE)
            # Short: profit = entry_p - ep, adjusted for notional
            gross = entry_c + (entry_c / entry_p) * (entry_p - ep) - abs(entry_c * COM_RATE)
            cap = gross - loan * 0  # loan already handled? Actually short side repays loan too
            # Better: total = entry_c + lev * entry_c, loan = lev*entry_c - entry_c
            # For short, we sell at entry_p, need to cover at ep
            # Notional = shares * entry_p, proceeds = shares * entry_p - comm
            # We need to buy back shares at ep: cost = shares * ep + comm
            # Profit = proceeds - cost
            gross = shares * entry_p * (1 - COM_RATE) - shares * ep * (1 + COM_RATE)
            cap = entry_c + gross - loan
            if cap < 0: cap = 0
            pnl = (cap / entry_c - 1) * 100
            trades.append({"i": i, "t": "SHORT_CLOSE", "p": ep, "eq_after": cap, "pnl%": round(pnl, 2)})
            eq.append(cap)
            pos = 0; shares = 0; loan = 0

    # Close final
    if pos != 0:
        p = close[-1]
        if pos == 1:
            ep = p * (1 - SLIP_RATE)
            gross = shares * ep * (1 - COM_RATE)
            cap = gross - loan
        else:
            ep = p * (1 + SLIP_RATE)
            gross = shares * entry_p * (1 - COM_RATE) - shares * ep * (1 + COM_RATE)
            cap = entry_c + gross - loan
        if cap < 0: cap = 0
        pnl = (cap / entry_c - 1) * 100
        trades.append({"t": "FINAL_CLOSE", "p": ep, "eq_after": cap, "pnl%": round(pnl, 2)})
        eq.append(cap)

    ret = (cap / INIT_CAP - 1) * 100
    nd = (pd.Timestamp(end) - pd.Timestamp(start)).days
    nm = max(nd / 30.5, 1)
    monthly = ret / nm

    # Sharpe
    dr = pd.Series(close[first_i:]).pct_change().dropna()
    sharpe = float(np.mean(dr) / np.std(dr) * np.sqrt(252)) if np.std(dr) > 1e-10 else 0

    # Max DD
    a = np.array(eq + [cap])
    peak = np.maximum.accumulate(a)
    dd = (a - peak) / peak
    mdd = float(np.min(dd)) * 100

    closed = [t for t in trades if "pnl%" in t and t.get("pnl%") is not None]
    wins = [t for t in closed if t["pnl%"] > 0]
    loss = [t for t in closed if t["pnl%"] <= 0]
    wr = len(wins) / len(closed) * 100 if closed else 0
    gp = sum(t["pnl%"] for t in wins)
    gl = abs(sum(t["pnl%"] for t in loss))
    pf = gp / gl if gl > 0 else (gp if gp > 0 else 0)

    return {
        "label": label, "lev": lev, "ret%": round(ret, 2), "mo%": round(monthly, 2),
        "sharpe": round(sharpe, 3), "mdd%": round(mdd, 2), "trades": len(closed),
        "wr%": round(wr, 1), "pf": round(pf, 2), "cap": round(cap, 2), "mo": round(nm, 1),
    }, trades


def main():
    print("=" * 90)
    print("  Multi-TF 1h+4h EMA(12,120) — SBER vs USDRUB on 2026 data")
    print("=" * 90)

    print("\n─── Data Loading ───")

    sber = aggregate_sber_hourly()
    usdrub = None
    fp = "ml_training/data/fx/USDRUB_hourly.csv"
    if os.path.exists(fp):
        usdrub = pd.read_csv(fp, parse_dates=["time"]).dropna(subset=["close"])
        usdrub = usdrub.sort_values("time").reset_index(drop=True)
        print(f"  USDRUB: {len(usdrub)} rows, {usdrub['time'].min()} → {usdrub['time'].max()}")

    ts = "2026-01-01"
    te = "2026-06-17"

    print(f"\n─── Backtest Period: {ts} → {te} ───")

    all_res = []
    for name, df, levs in [("SBER", sber, [1, 2]),
                             ("USDRUB", usdrub, [1, 2])]:
        if df is None:
            continue
        for lev in levs:
            label = f"{name} ({lev}x)"
            res, trades = run_bt(df, ts, te, lev, label)
            if res is None:
                print(f"\n  {label}: SKIP — {trades}")
                continue
            all_res.append(res)
            print(f"\n  {label}")
            print(f"    Return: {res['ret%']:+.2f}%  ({res['mo%']:+.2f}%/mo)")
            print(f"    Sharpe: {res['sharpe']}  MDD: {res['mdd%']:.2f}%")
            print(f"    Trades: {res['trades']}  Win: {res['wr%']}%  PF: {res['pf']}")
            closed = [t for t in trades if "pnl%" in t and t.get("pnl%") is not None]
            if closed:
                print(f"    Last {min(3,len(closed))} trades:")
                for t in closed[-3:]:
                    print(f"      {t['t']:<15} PnL={t['pnl%']:+.2f}%  Eq={t.get('eq_after',0):.0f}")

    print(f"\n{'='*90}")
    print("  COMPARISON TABLE")
    print(f"{'='*90}")
    print(f"  {'Strategy':<25} {'Return':>10} {'Monthly':>9} {'Sharpe':>8} {'MDD':>8} {'Trades':>7} {'Win%':>6} {'PF':>6}")
    print(f"  {'-'*25} {'-'*10} {'-'*9} {'-'*8} {'-'*8} {'-'*7} {'-'*6} {'-'*6}")
    for r in all_res:
        print(f"  {r['label']:<25} {r['ret%']:>+9.2f}% {r['mo%']:>+8.2f}% {r['sharpe']:>8.3f} {r['mdd%']:>7.2f}% {r['trades']:>7d} {r['wr%']:>5.1f}% {r['pf']:>6.2f}")

    print(f"\n{'='*90}")
    print("  COMBINED PORTFOLIO (50/50 allocation)")
    print(f"{'='*90}")

    def find(label):
        return next((r for r in all_res if r["label"] == label), None)

    s1, s2 = find("SBER (1x)"), find("SBER (2x)")
    f1, f2 = find("USDRUB (1x)"), find("USDRUB (2x)")

    for sname, sr, f in [("1x+1x", s1, f1),
                          ("SBER2x+FX1x", s2, f1),
                          ("SBER1x+FX2x", s1, f2),
                          ("2x+2x", s2, f2)]:
        if sr and f:
            cr = sr["ret%"] * 0.5 + f["ret%"] * 0.5
            cm = sr["mo%"] * 0.5 + f["mo%"] * 0.5
            print(f"  {sname:<25} {cr:>+9.2f}% total  {cm:>+8.2f}%/mo")
        else:
            print(f"  {sname:<25} insufficient data")

    print(f"\n{'='*90}")
    print(f"  SUMMARY")
    print(f"{'='*90}")
    if all_res:
        best = max(all_res, key=lambda r: r["mo%"])
        print(f"  Best single: {best['label']} @ {best['mo%']:+.2f}%/mo")
        if best["mo%"] > 0:
            print(f"  To reach +10%/mo: need {10.0/best['mo%']:.1f}x this strategy")


if __name__ == "__main__":
    main()
