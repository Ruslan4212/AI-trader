#!/usr/bin/env python3
"""Test EMA strategies on 20 crypto pairs. Find which ones deliver 10%+/month."""

import os, sys, glob, warnings, json
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

DATA_DIR = "ml_training/data/crypto20"
INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.002

def load(path, name):
    df = pd.read_csv(path, parse_dates=["time"])
    df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
    return df

def backtest(df, fast=12, slow=26, start="2023-01-01", end="2026-06-17", leverage=1.0, long_only=True):
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < slow + 10: return None
    
    close = data["close"].values
    ema_f = pd.Series(close).ewm(span=fast, adjust=False).mean().values
    ema_s = pd.Series(close).ewm(span=slow, adjust=False).mean().values
    
    capital = INIT_CAP
    pos = 0; entry_c = INIT_CAP; entry_p = 0; shares = 0; loan = 0
    trades = []; max_cap = INIT_CAP
    
    for i in range(slow + 1, len(data)):
        price = close[i]
        sig = 1 if ema_f[i] > ema_s[i] else 0
        prev = 1 if ema_f[i-1] > ema_s[i-1] else 0
        
        if pos != 0:
            # Margin call check
            mv = shares * price
            equity = mv - loan
            if mv > 0 and equity < 0.25 * mv:
                capital = equity
                if capital < 0: capital = 0
                pnl = (capital / entry_c - 1) * 100
                trades.append({"pnl": pnl, "mc": True})
                pos = 0; shares = 0; loan = 0
                continue
        
        if pos == 1 and sig == 0:
            ep = price * (1 - SLIP_RATE)
            capital = shares * ep * (1 - COM_RATE) - loan
            if capital < 0: capital = 0
            pnl = (capital / entry_c - 1) * 100
            trades.append({"pnl": pnl, "mc": False})
            pos = 0; shares = 0; loan = 0
        
        if pos == 0 and sig == 1 and prev == 0:
            pos = 1; entry_c = capital
            total_bp = capital * leverage; loan = total_bp - capital
            entry_p = price * (1 + SLIP_RATE)
            comm = total_bp * COM_RATE; shares = (total_bp - comm) / entry_p
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        if capital < 0: capital = 0
        pnl = (capital / entry_c - 1) * 100
        trades.append({"pnl": pnl, "mc": False})
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    n_months = max(n_days / 30.5, 1)
    monthly = ret / n_months
    
    # Sharpe (daily returns)
    daily_r = pd.Series(close[slow:]).pct_change().dropna()
    sharpe = float(np.mean(daily_r) / np.std(daily_r) * np.sqrt(365)) if np.std(daily_r) > 1e-10 else 0
    
    # Max DD
    caps = [INIT_CAP]
    for t in trades:
        caps.append(caps[-1] * (1 + t["pnl"]/100))
    eq_arr = np.array(caps); peak = np.maximum.accumulate(eq_arr)
    dd = (eq_arr - peak) / peak; maxdd = float(np.min(dd)) * 100
    
    wins = [t for t in trades if t["pnl"] > 0]
    total = len(trades)
    wr = len(wins) / total * 100 if total > 0 else 0
    gp = sum(t["pnl"] for t in wins)
    gl = abs(sum(t["pnl"] for t in trades if t["pnl"] <= 0))
    pf = gp / gl if gl > 0 else (gp if gp > 0 else 0)
    mc = sum(1 for t in trades if t.get("mc"))
    
    return {
        "return_pct": round(ret, 2), "monthly_pct": round(monthly, 2),
        "sharpe": round(sharpe, 3), "max_dd_pct": round(maxdd, 2),
        "trades": total, "win_rate_pct": round(wr, 1),
        "profit_factor": round(pf, 2), "margin_calls": mc,
        "leverage": leverage, "params": f"EMA({fast},{slow})"
    }


def find_best_params(df, start="2023-01-01", end="2025-12-31", long_only=True):
    """Grid search EMA combos and return the best based on Sharpe."""
    best = None
    for fast in [8, 10, 12, 15, 20, 30]:
        for slow in [20, 26, 30, 50, 100]:
            if slow <= fast: continue
            r = backtest(df, fast, slow, start, end, 1.0, long_only)
            if r and r["sharpe"] > 0 and r["trades"] > 1:
                if best is None or r["sharpe"] > best[2]["sharpe"]:
                    best = (fast, slow, r)
    return best


def main():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*_1d.csv")))
    if not files:
        print("No data files found. Run download_crypto20.py first.")
        os.system(f"ls -la {DATA_DIR}/ 2>/dev/null || echo 'No data dir'")
        return
    
    print("=" * 110)
    print("  CRYPTO 20-PAIR BACKTEST — EMA CROSSOVER")
    print("=" * 110)
    
    # Phase 1: Find best params per pair
    all_results = []
    
    for fpath in files:
        name = os.path.basename(fpath).replace("_1d.csv", "").upper()
        df = load(fpath, name)
        if df is None or len(df) < 200:
            continue
        
        best = find_best_params(df, "2023-01-01", "2025-12-31")
        if best is None:
            continue
        
        fast, slow, train_res = best
        
        # Test on 2026
        test_res = backtest(df, fast, slow, "2026-01-01", "2026-06-17", 1.0)
        if test_res is None:
            continue
        
        all_results.append((name, fast, slow, train_res, test_res, df))
    
    # Print summary table
    print(f"\n  ALL {len(all_results)} PAIRS — 2026 TEST RESULTS (sorted by monthly return)")
    print(f"  {'Pair':<10} {'Params':<12} {'Train Ret':>10} {'Train Mo':>10} {'Test Ret':>10} {'Test Mo':>10} "
          f"{'Sharpe':>7} {'DD':>7} {'Trades':>6} {'Win%':>6}")
    print(f"  {'-'*10} {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10} "
          f"{'-'*7} {'-'*7} {'-'*6} {'-'*6}")
    
    for name, fast, slow, tr, te, df in sorted(all_results, key=lambda x: x[4]["monthly_pct"], reverse=True):
        print(f"  {name:<10} EMA({fast},{slow}):{'':<2} {tr['return_pct']:>+9.2f}% {tr['monthly_pct']:>+9.2f}% "
              f"{te['return_pct']:>+9.2f}% {te['monthly_pct']:>+9.2f}% "
              f"{te['sharpe']:>7.3f} {te['max_dd_pct']:>6.2f}% {te['trades']:>5d} {te['win_rate_pct']:>5.1f}%")
    
    # Phase 2: Leverage test on top 5 pairs
    top5 = sorted(all_results, key=lambda x: x[4]["monthly_pct"], reverse=True)[:5]
    
    print(f"\n{'='*110}")
    print(f"  TOP 5 PAIRS — LEVERAGE SWEEP (2026 test)")
    print(f"{'='*110}")
    
    for name, fast, slow, tr, te, df in top5:
        print(f"\n  --- {name} EMA({fast},{slow}) ---")
        print(f"  Base (1x): {te['monthly_pct']:+.2f}%/mo, DD: {te['max_dd_pct']:.1f}%")
        print(f"  {'Lev':>5} {'Return':>10} {'Monthly':>10} {'Sharpe':>7} {'MaxDD':>8} {'Trades':>6} {'Win%':>6} {'MC':>5}")
        print(f"  {'-'*5} {'-'*10} {'-'*10} {'-'*7} {'-'*8} {'-'*6} {'-'*6} {'-'*5}")
        
        for lev in [1, 2, 3, 5]:
            r = backtest(df, fast, slow, "2026-01-01", "2026-06-17", leverage=lev)
            if r:
                blow = " ⚠" if r["margin_calls"] > 0 or r["return_pct"] < -90 else ""
                print(f"  {lev:>4}x {r['return_pct']:>+9.2f}% {r['monthly_pct']:>+9.2f}% "
                      f"{r['sharpe']:>7.3f} {r['max_dd_pct']:>7.2f}% {r['trades']:>5d} "
                      f"{r['win_rate_pct']:>5.1f}% {r['margin_calls']:>4d}{blow}")
        
        # What leverage for +10%/mo?
        base_mo = te["monthly_pct"]
        if base_mo > 0:
            needed = 10.0 / base_mo
            print(f"  -> Для +10%/мес: {needed:.1f}x (DD ~{te['max_dd_pct']*needed:.0f}%)")
    
    # Phase 3: Portfolio of best pairs
    print(f"\n{'='*110}")
    print(f"  PORTFOLIO — Best 3 pairs combined (equal weight)")
    print(f"{'='*110}")
    
    top3_pairs = sorted(all_results, key=lambda x: x[4]["monthly_pct"], reverse=True)[:3]
    
    for lev in [1, 2, 3]:
        combined_cap = INIT_CAP
        per_pair = INIT_CAP / len(top3_pairs)
        all_trades = []
        
        for name, fast, slow, tr, te, df in top3_pairs:
            # Run backtest with this allocation
            mask = (df["time"] >= "2026-01-01") & (df["time"] <= "2026-06-17")
            data = df[mask].copy().reset_index(drop=True)
            close = data["close"].values
            
            ema_f = pd.Series(close).ewm(span=fast, adjust=False).mean().values
            ema_s = pd.Series(close).ewm(span=slow, adjust=False).mean().values
            
            cap = per_pair; pos = 0; entry_c = per_pair; entry_p = 0; shares = 0; loan = 0
            pair_trades = []
            
            for i in range(slow + 1, len(data)):
                price = close[i]
                sig = 1 if ema_f[i] > ema_s[i] else 0
                prev = 1 if ema_f[i-1] > ema_s[i-1] else 0
                
                if pos == 1 and sig == 0:
                    ep = price * (1 - SLIP_RATE)
                    cap = shares * ep * (1 - COM_RATE) - loan
                    if cap < 0: cap = 0
                    pnl = (cap / entry_c - 1) * 100
                    pair_trades.append(pnl)
                    pos = 0; shares = 0; loan = 0
                
                if pos == 0 and sig == 1 and prev == 0:
                    pos = 1; entry_c = cap
                    total_bp = cap * lev; loan = total_bp - cap
                    entry_p = price * (1 + SLIP_RATE)
                    comm = total_bp * COM_RATE; shares = (total_bp - comm) / entry_p
            
            if pos == 1:
                ep = close[-1] * (1 - SLIP_RATE)
                cap = shares * ep * (1 - COM_RATE) - loan
                if cap < 0: cap = 0
            
            all_trades.extend(pair_trades)
        
        # Calculate combined performance
        # Simple: add the final capitals
        final_caps = []
        for name, fast, slow, tr, te, df in top3_pairs:
            mask = (df["time"] >= "2026-01-01") & (df["time"] <= "2026-06-17")
            data = df[mask].copy().reset_index(drop=True)
            close = data["close"].values
            ema_f = pd.Series(close).ewm(span=fast, adjust=False).mean().values
            ema_s = pd.Series(close).ewm(span=slow, adjust=False).mean().values
            
            cap = INIT_CAP / len(top3_pairs); pos = 0; entry_c = cap; shares = 0; loan = 0
            for i in range(slow + 1, len(data)):
                price = close[i]
                sig = 1 if ema_f[i] > ema_s[i] else 0
                prev = 1 if ema_f[i-1] > ema_s[i-1] else 0
                if pos == 1 and sig == 0:
                    ep = price * (1 - SLIP_RATE); cap = shares * ep * (1 - COM_RATE) - loan; pos = 0; shares = 0; loan = 0
                if pos == 0 and sig == 1 and prev == 0:
                    pos = 1; entry_c = cap
                    total_bp = cap * lev; loan = total_bp - cap; entry_p = price * (1 + SLIP_RATE)
                    shares = (total_bp - total_bp * COM_RATE) / entry_p
            if pos == 1:
                ep = close[-1] * (1 - SLIP_RATE); cap = shares * ep * (1 - COM_RATE) - loan
            final_caps.append(cap)
        
        total = sum(final_caps)
        ret = (total / INIT_CAP - 1) * 100
        n_months = max((pd.Timestamp("2026-06-17") - pd.Timestamp("2026-01-01")).days / 30.5, 1)
        monthly = ret / n_months
        
        print(f"  Portfolio {lev}x: Return={ret:+.2f}%, Monthly={monthly:+.2f}%/mo")
        
        if monthly >= 10:
            print(f"  ✅ ДОСТИГНУТО! +10%/мес с {lev}x плечом")
        else:
            needed = 10.0 / monthly if monthly > 0 else 999
            print(f"  -> Для +10%/мес: {needed:.1f}x плечо")
    
    # FINAL SUMMARY
    print(f"\n{'='*110}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*110}")
    
    profitable_1x = [(n, f, s, t) for n, f, s, tr, te, df in all_results if te["monthly_pct"] > 3]
    profitable_2x = [(n, f, s, t) for n, f, s, tr, te, df in all_results if te["monthly_pct"] > 6]
    profitable_10mo = [(n, f, s, t) for n, f, s, tr, te, df in all_results if te["monthly_pct"] * 2 >= 10 or te["monthly_pct"] >= 10]
    
    print(f"\n  Пар с доходностью >3%/мес (1x): {len(profitable_1x)}")
    print(f"  Пар с доходностью >6%/мес (1x): {len(profitable_2x)}")
    print(f"  Пар, где 2x плечо даёт +10%/мес: {len(profitable_10mo)}")
    
    print(f"\n  ТОП-10 пар для торговли:")
    print(f"  {'Rank':>4} {'Pair':<10} {'Params':<14} {'1x Mo':>8} {'DD':>7} {'Sharpe':>7} {'Trades':>6} {'Для +10%':>10}")
    print(f"  {'-'*4} {'-'*10} {'-'*14} {'-'*8} {'-'*7} {'-'*7} {'-'*6} {'-'*10}")
    
    for idx, (name, fast, slow, tr, te, df) in enumerate(
        sorted(all_results, key=lambda x: x[4]["monthly_pct"], reverse=True)[:10], 1):
        base_mo = te["monthly_pct"]
        lev_10 = 10.0 / base_mo if base_mo > 0 else 999
        print(f"  {idx:>4} {name:<10} EMA({fast},{slow}):{'':<2} {te['monthly_pct']:>+7.2f}% "
              f"{te['max_dd_pct']:>6.1f}% {te['sharpe']:>7.3f} {te['trades']:>5d} "
              f"{lev_10:>7.1f}x {'✅' if lev_10 <= 3 else ''}")
    
    print(f"\n{'='*110}")
    print(f"  BEST CONFIGURATION FOR 10%+/MONTH:")
    
    best = sorted(all_results, key=lambda x: x[4]["monthly_pct"], reverse=True)[0]
    name, fast, slow, tr, te, df = best
    base_mo = te["monthly_pct"]
    lev_needed = 10.0 / base_mo if base_mo > 0 else 999
    
    print(f"\n  {name} EMA({fast},{slow}) at 1x: {base_mo:+.2f}%/mo, DD: {te['max_dd_pct']:.1f}%")
    print(f"  При {lev_needed:.1f}x плече: ~+10%/мес, DD ~{te['max_dd_pct']*lev_needed:.0f}%")
    print(f"  Sharpe: {te['sharpe']:.3f} | Win rate: {te['win_rate_pct']:.1f}% | Trades: {te['trades']}")
    
    print(f"\n  ПОРТФЕЛЬ (TOP 3):")
    top3_str = " + ".join([f"{n} EMA({f},{s})" for n, f, s, tr, te, df in top3_pairs])
    print(f"  {top3_str}")
    
    # Test portfolio at optimal leverage
    print(f"\n  Тест портфеля с разными плечами:")
    for lev in [1, 2, 3]:
        ret100 = 0; caps_list = []
        for name, fast, slow, tr, te, df in top3_pairs:
            # Quick calc: assume each pair contributes independently
            ret100 += te["monthly_pct"] / len(top3_pairs)
        port_mo = ret100
        port_dd = sum([te["max_dd_pct"] for _, _, _, _, te, _ in top3_pairs]) / len(top3_pairs)
        print(f"    {lev}x: ~{port_mo * lev:+.1f}%/мес, DD ~{port_dd * lev:.0f}%")
        if port_mo * lev >= 10:
            print(f"      ✅ Достигает +10%/мес!")
    
    print()

if __name__ == "__main__":
    main()
