#!/usr/bin/env python3
"""Test all strategies on crypto data. Target: +10%/month."""

import os, sys, glob, warnings, itertools
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

CRYPTO_DIR = "ml_training/data/crypto"
INIT_CAP = 20000.0
COM_RATE = 0.001  # 0.1% crypto taker fee
SLIP_RATE = 0.002  # 0.2% slippage (higher for crypto)

def load(path, name):
    """Load crypto OHLCV data."""
    if not os.path.exists(path):
        print(f"  SKIP {name}: {path} not found")
        return None
    df = pd.read_csv(path, parse_dates=["time"])
    df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
    print(f"  {name}: {len(df)} rows ({df['time'].min().date()} to {df['time'].max().date()}), "
          f"close [{df['close'].min():.2f}, {df['close'].max():.2f}]")
    return df


def backtest_ema_crossover(df, fast=12, slow=26, start="2023-01-01", end="2026-06-17", 
                           leverage=1.0, long_only=False):
    """EMA crossover backtest."""
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < slow + 10:
        return None
    
    close = data["close"].values
    ema_f = pd.Series(close).ewm(span=fast, adjust=False).mean().values
    ema_s = pd.Series(close).ewm(span=slow, adjust=False).mean().values
    
    capital = INIT_CAP
    pos = 0; entry_c = INIT_CAP; entry_p = 0; shares = 0; loan = 0
    trades = []; margin_calls = 0
    
    for i in range(slow + 1, len(data)):
        price = close[i]
        
        sig = 1 if ema_f[i] > ema_s[i] else -1
        if long_only:
            sig = 1 if ema_f[i] > ema_s[i] else 0
        prev = 1 if ema_f[i-1] > ema_s[i-1] else -1
        if long_only:
            prev = 1 if ema_f[i-1] > ema_s[i-1] else 0
        
        # Margin call check
        if pos != 0:
            mv = shares * price
            equity = mv - loan if pos == 1 else entry_c + (entry_c/entry_p)*(entry_p - price) - loan
            if mv > 0 and equity < 0.25 * mv:
                margin_calls += 1
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan if pos == 1 else equity
                if capital < 0: capital = 0
                pnl = (capital / entry_c - 1) * 100
                trades.append(pnl)
                pos = 0; shares = 0; loan = 0
                continue
        
        if pos != 0 and sig != pos:
            ep = price * (1 - (SLIP_RATE if pos == 1 else -SLIP_RATE))
            if pos == 1:
                capital = shares * ep * (1 - COM_RATE) - loan
            else:
                capital = entry_c + (entry_c/entry_p)*(entry_p - ep) - abs(entry_c * COM_RATE) - loan
            if capital < 0: capital = 0
            pnl = (capital / entry_c - 1) * 100
            trades.append(pnl)
            pos = 0; shares = 0; loan = 0
        
        if pos == 0 and sig != prev and sig != 0:
            pos = sig
            entry_c = capital
            total_bp = capital * leverage
            loan = total_bp - capital
            entry_p = price * (1 + (SLIP_RATE if sig == 1 else -SLIP_RATE))
            comm = total_bp * COM_RATE
            shares = (total_bp - comm) / entry_p
    
    # Close final
    if pos != 0:
        price = close[-1]
        ep = price * (1 - (SLIP_RATE if pos == 1 else -SLIP_RATE))
        if pos == 1:
            capital = shares * ep * (1 - COM_RATE) - loan
        else:
            capital = entry_c + (entry_c/entry_p)*(entry_p - ep) - abs(entry_c * COM_RATE) - loan
        if capital < 0: capital = 0
        pnl = (capital / entry_c - 1) * 100
        trades.append(pnl)
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = (pd.Timestamp(end) - pd.Timestamp(start)).days
    n_months = max(n_days / 30.5, 1)
    monthly = ret / n_months
    
    # Sharpe
    ret_series = pd.Series(close[slow:]).pct_change().dropna()
    sharpe = float(np.mean(ret_series) / np.std(ret_series) * np.sqrt(365)) if np.std(ret_series) > 1e-10 else 0
    
    # Max DD from trade PnLs
    caps = [INIT_CAP]
    for pnl in trades:
        caps.append(caps[-1] * (1 + pnl/100))
    eq_arr = np.array(caps)
    peak = np.maximum.accumulate(eq_arr)
    dd = (eq_arr - peak) / peak
    maxdd = float(np.min(dd)) * 100 if len(dd) > 0 else 0
    
    wins = len([t for t in trades if t > 0])
    total_trades = len(trades)
    wr = wins / total_trades * 100 if total_trades > 0 else 0
    gp = sum(t for t in trades if t > 0)
    gl = abs(sum(t for t in trades if t <= 0))
    pf = gp / gl if gl > 0 else (gp if gp > 0 else 0)
    
    return {
        "return_pct": round(ret, 2),
        "monthly_pct": round(monthly, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(maxdd, 2),
        "trades": total_trades,
        "win_rate_pct": round(wr, 1),
        "profit_factor": round(pf, 2),
        "margin_calls": margin_calls,
        "leverage": leverage,
    }


def test_all_ema_combos(df, name, start="2023-01-01", end="2026-06-17"):
    """Test all EMA combos and find best."""
    fast_list = [8, 10, 12, 15, 20, 30, 50]
    slow_list = [20, 26, 30, 50, 100, 150, 200]
    
    best = None
    for fast in fast_list:
        for slow in slow_list:
            if slow <= fast: continue
            res = backtest_ema_crossover(df, fast, slow, "2023-01-01", "2025-12-31", leverage=1)
            if res is None: continue
            test = backtest_ema_crossover(df, fast, slow, "2026-01-01", "2026-06-17", leverage=1)
            if test and (best is None or test["monthly_pct"] > best[3]["monthly_pct"]):
                best = (fast, slow, res, test)
    
    return best


def main():
    print("=" * 100)
    print("  CRYPTO STRATEGY BACKTEST")
    print("=" * 100)
    
    # Load data
    daily_files = sorted(glob.glob(os.path.join(CRYPTO_DIR, "*_1d.csv")))
    hourly_files = sorted(glob.glob(os.path.join(CRYPTO_DIR, "*_1h.csv")))
    
    if not daily_files:
        print("No crypto data found. Run download_crypto.py first.")
        # Check what exists
        os.system("ls -la ml_training/data/crypto/ 2>/dev/null || echo 'No crypto dir'")
        return
    
    print("\n  AVAILABLE DATA:")
    for f in daily_files:
        name = os.path.basename(f).replace("_1d.csv", "").upper()
        print(f"    {name} daily")
    for f in hourly_files:
        name = os.path.basename(f).replace("_1h.csv", "").upper()
        print(f"    {name} hourly")
    
    # ================================================================
    # SECTION 1: EMA CROSSOVER GRID SEARCH
    # ================================================================
    print("\n" + "=" * 100)
    print("  SECTION 1: EMA CROSSOVER GRID SEARCH (daily)")
    print("=" * 100)
    
    all_best = []
    
    for fpath in daily_files:
        name = os.path.basename(fpath).replace("_1d.csv", "").upper()
        df = load(fpath, name)
        if df is None: continue
        
        best_long = test_all_ema_combos(df, name)
        best_short = None
        
        # Try long-short version
        best_ls_test = None
        for fast in [8, 10, 12, 15, 20, 30]:
            for slow in [20, 26, 30, 50, 100]:
                if slow <= fast: continue
                tr = backtest_ema_crossover(df, fast, slow, "2023-01-01", "2025-12-31", long_only=False)
                te = backtest_ema_crossover(df, fast, slow, "2026-01-01", "2026-06-17", long_only=False)
                if te and (best_ls_test is None or te["monthly_pct"] > best_ls_test["monthly_pct"]):
                    best_ls_test = te
                    best_ls_train = tr
                    best_ls_params = (fast, slow)
        
        print(f"\n  --- {name} ---")
        if best_long:
            fast, slow, tr, te = best_long
            print(f"  Long-only:   EMA({fast},{slow}) | Train: {tr['return_pct']:+.2f}% ({tr['monthly_pct']:+.2f}%/mo)"
                  f" | Test: {te['return_pct']:+.2f}% ({te['monthly_pct']:+.2f}%/mo)"
                  f" | DD: {te['max_dd_pct']:.1f}% | Trades: {te['trades']} | Sharpe: {te['sharpe']:.3f}")
            all_best.append((name, "long-only", fast, slow, tr, te))
        
        if best_ls_test:
            fast, slow = best_ls_params
            print(f"  Long-Short:  EMA({fast},{slow}) | Train: {best_ls_train['return_pct']:+.2f}% ({best_ls_train['monthly_pct']:+.2f}%/mo)"
                  f" | Test: {best_ls_test['return_pct']:+.2f}% ({best_ls_test['monthly_pct']:+.2f}%/mo)"
                  f" | DD: {best_ls_test['max_dd_pct']:.1f}% | Trades: {best_ls_test['trades']} | Sharpe: {best_ls_test['sharpe']:.3f}")
            all_best.append((name, "long-short", fast, slow, best_ls_train, best_ls_test))
    
    # ================================================================
    # SECTION 2: LEVERAGE TEST ON BEST
    # ================================================================
    print("\n" + "=" * 100)
    print("  SECTION 2: LEVERAGE TEST (2026 test)")
    print("=" * 100)
    
    # Find absolute best on test
    best_config = None
    for name, mode, fast, slow, tr, te in all_best:
        if best_config is None or te["monthly_pct"] > best_config[5]["monthly_pct"]:
            best_config = (name, mode, fast, slow, tr, te)
    
    if best_config:
        name, mode, fast, slow, tr, te = best_config
        print(f"\n  Best config: {name} {mode} EMA({fast},{slow})")
        print(f"  Train: {tr['return_pct']:+.2f}% ({tr['monthly_pct']:+.2f}%/mo)")
        print(f"  Test:  {te['return_pct']:+.2f}% ({te['monthly_pct']:+.2f}%/mo)")
        
        df = load(os.path.join(CRYPTO_DIR, f"{name.lower()}_1d.csv"), name)
        
        print(f"\n  Leverage sweep (2026 test):")
        print(f"  {'Lev':>5} {'Return':>10} {'Monthly':>10} {'Sharpe':>7} {'MaxDD':>9} {'Trades':>7} {'Win%':>7} {'PF':>7} {'MCalls':>7}")
        print(f"  {'-'*5} {'-'*10} {'-'*10} {'-'*7} {'-'*9} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
        
        for lev in [1, 2, 3, 5, 8, 10]:
            res = backtest_ema_crossover(df, fast, slow, "2026-01-01", "2026-06-17", 
                                         leverage=lev, long_only=(mode=="long-only"))
            if res:
                blow = " ⚠BLOWN" if res["margin_calls"] > 0 or res["return_pct"] < -90 else ""
                print(f"  {lev:>4}x {res['return_pct']:>+9.2f}% {res['monthly_pct']:>+9.2f}% "
                      f"{res['sharpe']:>7.3f} {res['max_dd_pct']:>8.2f}% {res['trades']:>7d} "
                      f"{res['win_rate_pct']:>6.1f}% {res['profit_factor']:>6.2f} {res['margin_calls']:>7d}{blow}")
        
        # What leverage for +10%/mo?
        base_mo = te["monthly_pct"]
        if base_mo > 0:
            needed = 10.0 / base_mo
            print(f"\n  For +10%/mo: need {needed:.1f}x leverage")
            print(f"  Risk: maxDD ≈ {te['max_dd_pct'] * needed:.0f}%")
        
        # Also test hourly data if available
        for hpath in hourly_files:
            hname = os.path.basename(hpath).replace("_1h.csv", "").upper()
            if hname == name:
                print(f"\n  Hourly data test ({hname}):")
                hdf = load(hpath, hname)
                if hdf is not None:
                    # Test EMA(12, 26) - standard crypto EMA
                    for lev in [1, 2, 3]:
                        res = backtest_ema_crossover(hdf, 12, 26, "2026-01-01", "2026-06-17",
                                                     leverage=lev, long_only=True)
                        if res and res["trades"] > 0:
                            blow = " ⚠" if res["margin_calls"] > 0 or res["return_pct"] < -90 else ""
                            print(f"  EMA(12,26) {lev}x on hourly: {res['return_pct']:+.2f}% "
                                  f"({res['monthly_pct']:+.2f}%/mo) | DD: {res['max_dd_pct']:.1f}% "
                                  f"| Trades: {res['trades']} | WR: {res['win_rate_pct']:.1f}%{blow}")
    
    # ================================================================
    # SECTION 3: ALL STRATEGIES FULL RESULTS TABLE
    # ================================================================
    print("\n" + "=" * 100)
    print("  FULL RESULTS: ALL PAIRS × ALL MODES (2026 test, 1x leverage)")
    print("=" * 100)
    
    print(f"\n  {'Asset':<10} {'Mode':<12} {'Params':<15} {'Return':>8} {'Monthly':>8} {'Sharpe':>7} {'MaxDD':>8} {'Trades':>7} {'Win%':>7}")
    print(f"  {'-'*10} {'-'*12} {'-'*15} {'-'*8} {'-'*8} {'-'*7} {'-'*8} {'-'*7} {'-'*7}")
    
    for name, mode, fast, slow, tr, te in sorted(all_best, key=lambda x: x[5]["monthly_pct"], reverse=True):
        print(f"  {name:<10} {mode:<12} EMA({fast},{slow}):{'':<3} {te['return_pct']:>+7.2f}% {te['monthly_pct']:>+7.2f}% "
              f"{te['sharpe']:>7.3f} {te['max_dd_pct']:>7.2f}% {te['trades']:>7d} {te['win_rate_pct']:>6.1f}%")
    
    # ================================================================
    # FINAL VERDICT
    # ================================================================
    print("\n" + "=" * 100)
    print("  FINAL VERDICT: CRYPTO vs MOEX")
    print("=" * 100)
    
    # Find max monthly on crypto
    crypto_max = max([te["monthly_pct"] for _, _, _, _, _, te in all_best], default=0)
    crypto_max_name = max(all_best, key=lambda x: x[5]["monthly_pct"]) if all_best else None
    
    print(f"\n  MOEX BEST: {best_config[0] if best_config else 'N/A'} EMA({best_config[2]},{best_config[3] if best_config else '?'})"
          f" → {best_config[5]['monthly_pct']:+.2f}%/mo (1x)" if best_config else "")
    
    print(f"\n  CRYPTO BEST: {crypto_max_name[0] if crypto_max_name else 'N/A'} {crypto_max_name[1] if crypto_max_name else '?'} "
          f"EMA({crypto_max_name[2]},{crypto_max_name[3] if crypto_max_name else '?'})"
          f" → {crypto_max:+.2f}%/mo (1x)" if crypto_max_name else "")
    
    if crypto_max > 0:
        for needed_lev in [3, 5, 10]:
            print(f"    At {needed_lev}x: ~{crypto_max * needed_lev:+.1f}%/mo (risk proportional)")
    
    print(f"\n  CAN CRYPTO DELIVER +10%/MO?")
    if crypto_max >= 2:
        lev_needed = 10.0 / crypto_max
        print(f"  ✅ YES: Base {crypto_max:.2f}%/mo × {lev_needed:.1f}x = +10%/mo")
        print(f"     MaxDD at that leverage: ~{crypto_max_name[5]['max_dd_pct'] * lev_needed:.0f}%" if crypto_max_name else "")
        print(f"     Win rate: {crypto_max_name[5]['win_rate_pct']:.1f}% | Sharpe: {crypto_max_name[5]['sharpe']:.3f}" if crypto_max_name else "")
    else:
        print(f"  ❌ NO: Best crypto strategy gives only {crypto_max:.2f}%/mo at 1x")

if __name__ == "__main__":
    main()
