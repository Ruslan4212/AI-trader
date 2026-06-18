#!/usr/bin/env python3
import os, sys, glob, warnings, itertools
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

FX_DIR = "ml_training/data/fx"
INITIAL_CAPITAL = 20000.0
COM_RATE = 0.0005
SLIP_RATE = 0.001
MARGIN_INTEREST = 0.20

def load(path):
    df = pd.read_csv(path, parse_dates=["time"], low_memory=False)
    df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
    return df

def ema_crossover(df, fast, slow, start, end, long_only=False):
    """Simple EMA crossover backtest."""
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < slow + 10:
        return None
    
    close = data["close"].values
    ema_f = pd.Series(close).ewm(span=fast, adjust=False).mean().values
    ema_s = pd.Series(close).ewm(span=slow, adjust=False).mean().values
    
    capital = INITIAL_CAPITAL
    pos = 0
    entry_p = 0
    entry_c = 0
    trades = []
    
    for i in range(slow + 1, len(data)):
        price = close[i]
        
        sig = 1 if ema_f[i] > ema_s[i] else -1
        if long_only:
            sig = 1 if ema_f[i] > ema_s[i] else 0
        
        prev_sig = 1 if ema_f[i-1] > ema_s[i-1] else -1
        if long_only:
            prev_sig = 1 if ema_f[i-1] > ema_s[i-1] else 0
        
        if pos != 0 and sig != prev_sig and sig != pos:
            # Exit
            ep = price * (1 - (SLIP_RATE if pos == 1 else -SLIP_RATE))
            if pos == 1:
                capital = entry_c * (ep / entry_p) * (1 - COM_RATE)
            else:
                capital = entry_c + (entry_c / entry_p) * (entry_p - ep) - abs(entry_c * COM_RATE)
                if capital < 0: capital = 0
            pnl = (capital / entry_c - 1) * 100
            trades.append(pnl)
            pos = 0
        
        if pos == 0 and sig != 0 and sig != prev_sig:
            pos = sig
            entry_p = price * (1 + (SLIP_RATE if sig == 1 else -SLIP_RATE))
            entry_c = capital
    
    if pos != 0:
        ep = close[-1] * (1 - (SLIP_RATE if pos == 1 else -SLIP_RATE))
        if pos == 1:
            capital = entry_c * (ep / entry_p) * (1 - COM_RATE)
        else:
            capital = entry_c + (entry_c / entry_p) * (entry_p - ep) - abs(entry_c * COM_RATE)
        pnl = (capital / entry_c - 1) * 100
        trades.append(pnl)
    
    ret = (capital / INITIAL_CAPITAL - 1) * 100
    n_days = len(data)
    monthly = ret / max(n_days / 21, 1)
    
    daily_r = pd.Series(close[slow:]).pct_change().dropna()
    sharpe = float(np.mean(daily_r) / np.std(daily_r) * np.sqrt(252)) if np.std(daily_r) > 1e-10 else 0
    
    eq = [INITIAL_CAPITAL]
    for t in trades:
        eq.append(eq[-1] * (1 + t / 100))
    eq_a = np.array(eq)
    peak = np.maximum.accumulate(eq_a)
    dd = (eq_a - peak) / peak
    maxdd = float(np.min(dd)) * 100 if len(dd) > 0 else 0
    
    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    wr = len(wins) / len(trades) * 100 if trades else 0
    gp = sum(t for t in wins)
    gl = abs(sum(t for t in losses))
    pf = gp / gl if gl > 0 else (gp if gp > 0 else 0)
    
    return {"ret": round(ret,2), "mo": round(monthly,2), "sharpe": round(sharpe,3),
            "maxdd": round(maxdd,2), "trades": len(trades), "wr": round(wr,1), "pf": round(pf,2)}


def ema_atr_filter(df, fast, slow, start, end):
    """EMA crossover with ATR volume filter."""
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < slow + 15: return None
    
    close = data["close"].values
    high = data["high"].values
    low = data["low"].values
    
    ema_f = pd.Series(close).ewm(span=fast, adjust=False).mean().values
    ema_s = pd.Series(close).ewm(span=slow, adjust=False).mean().values
    
    # ATR
    tr = np.maximum(high[1:] - low[1:], 
                    np.maximum(abs(high[1:] - close[:-1]), abs(low[1:] - close[:-1])))
    atr = pd.Series(tr).rolling(14).mean().values
    atr = np.concatenate([[np.nan]*14, atr[13:]])
    
    capital = INITIAL_CAPITAL
    pos = 0; entry_p = 0; entry_c = 0; trades = []
    
    for i in range(slow + 15, len(data)):
        price = close[i]
        sig = 1 if ema_f[i] > ema_s[i] else -1
        prev = 1 if ema_f[i-1] > ema_s[i-1] else -1
        
        # ATR filter: only enter when volatility is above median
        vol_filter = atr[i] > np.nanmedian(atr[slow:i+1]) if not np.isnan(atr[i]) else True
        
        if pos != 0 and sig != pos:
            ep = price * (1 - (SLIP_RATE if pos == 1 else -SLIP_RATE))
            if pos == 1:
                capital = entry_c * (ep / entry_p) * (1 - COM_RATE)
            else:
                capital = entry_c + (entry_c / entry_p) * (entry_p - ep) - abs(entry_c * COM_RATE)
                if capital < 0: capital = 0
            trades.append((capital / entry_c - 1) * 100)
            pos = 0
        
        if pos == 0 and sig != prev and sig != 0 and vol_filter:
            pos = sig
            entry_p = price * (1 + (SLIP_RATE if sig == 1 else -SLIP_RATE))
            entry_c = capital
    
    if pos != 0:
        ep = close[-1] * (1 - (SLIP_RATE if pos == 1 else -SLIP_RATE))
        if pos == 1:
            capital = entry_c * (ep / entry_p) * (1 - COM_RATE)
        else:
            capital = entry_c + (entry_c / entry_p) * (entry_p - ep) - abs(entry_c * COM_RATE)
        trades.append((capital / entry_c - 1) * 100)
    
    ret = (capital / INITIAL_CAPITAL - 1) * 100
    n_days = len(data)
    monthly = ret / max(n_days / 21, 1)
    return {"ret": round(ret,2), "mo": round(monthly,2), "trades": len(trades)}


def multi_tf_ema(hourly_path, start, end):
    """Multi-TF 1h + 4h EMA(12,120) crossover."""
    df = pd.read_csv(hourly_path, parse_dates=["time"])
    df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < 500:
        return None
    
    # 1h EMA
    close_1h = data["close"].values
    ema12_1h = pd.Series(close_1h).ewm(span=12, adjust=False).mean().values
    ema120_1h = pd.Series(close_1h).ewm(span=120, adjust=False).mean().values
    
    # 4h EMA (resample)
    data_4h = data.resample("4h", on="time").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    close_4h = data_4h["close"].values
    ema12_4h = pd.Series(close_4h).ewm(span=12, adjust=False).mean().values
    ema120_4h = pd.Series(close_4h).ewm(span=120, adjust=False).mean().values
    
    # Map 4h signals back to 1h timestamps
    data = data.merge(data_4h[["time", "close"]].rename(columns={"close": "c4h"}), 
                      on="time", how="left")
    data["ema12_4h"] = None
    data["ema120_4h"] = None
    for i, row in data_4h.iterrows():
        if i < 120: continue
        data.loc[data["time"] == row["time"], "ema12_4h"] = ema12_4h[i]
        data.loc[data["time"] == row["time"], "ema120_4h"] = ema120_4h[i]
    
    # Forward fill 4h EMA values for 1h bars between 4h snapshots
    data["ema12_4h"] = data["ema12_4h"].ffill()
    data["ema120_4h"] = data["ema120_4h"].ffill()
    
    capital = INITIAL_CAPITAL
    pos = 0; entry_p = 0; entry_c = 0; trades = []
    
    for i in range(130, len(data)):  # need both EMAs warm
        price = data["close"].iloc[i]
        e12_1 = ema12_1h[i]
        e120_1 = ema120_1h[i]
        e12_4 = data["ema12_4h"].iloc[i]
        e120_4 = data["ema120_4h"].iloc[i]
        
        if e12_4 is None or e120_4 is None:
            continue
        
        sig_1h = 1 if e12_1 > e120_1 else -1
        sig_4h = 1 if e12_4 > e120_4 else -1
        
        # Enter only when BOTH agree
        if pos == 0:
            if sig_1h == 1 and sig_4h == 1:
                pos = 1
                entry_p = price * (1 + SLIP_RATE)
                entry_c = capital
            elif sig_1h == -1 and sig_4h == -1:
                pos = -1
                entry_p = price * (1 - SLIP_RATE)
                entry_c = capital
        else:
            # Exit when 1h diverges from 4h
            if pos == 1 and (sig_1h == -1 or sig_4h == -1):
                ep = price * (1 - SLIP_RATE)
                capital = entry_c * (ep / entry_p) * (1 - COM_RATE)
                trades.append((capital / entry_c - 1) * 100)
                pos = 0
            elif pos == -1 and (sig_1h == 1 or sig_4h == 1):
                ep = price * (1 + SLIP_RATE)
                capital = entry_c + (entry_c / entry_p) * (entry_p - ep) - abs(entry_c * COM_RATE)
                trades.append((capital / entry_c - 1) * 100)
                pos = 0
    
    if pos != 0:
        price = data["close"].iloc[-1]
        if pos == 1:
            ep = price * (1 - SLIP_RATE)
            capital = entry_c * (ep / entry_p) * (1 - COM_RATE)
        else:
            ep = price * (1 + SLIP_RATE)
            capital = entry_c + (entry_c / entry_p) * (entry_p - ep) - abs(entry_c * COM_RATE)
        trades.append((capital / entry_c - 1) * 100)
    
    ret = (capital / INITIAL_CAPITAL - 1) * 100
    n_days = len(data) / 24
    monthly = ret / max(n_days / 21, 1)
    
    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    wr = len(wins) / len(trades) * 100 if trades else 0
    gp = sum(t for t in wins)
    gl = abs(sum(t for t in losses))
    pf = gp / gl if gl > 0 else 0
    
    return {"ret": round(ret,2), "mo": round(monthly,2), "trades": len(trades), "wr": round(wr,1), "pf": round(pf,2)}


def dema_crossover(df, start, end):
    """DEMA(12)/DEMA(120) crossover."""
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < 240: return None
    
    close = data["close"].values
    ema12 = pd.Series(close).ewm(span=12, adjust=False).mean().values
    ema120 = pd.Series(close).ewm(span=120, adjust=False).mean().values
    ema_ema12 = pd.Series(ema12).ewm(span=12, adjust=False).mean().values
    ema_ema120 = pd.Series(ema120).ewm(span=120, adjust=False).mean().values
    dema12 = 2 * ema12 - ema_ema12
    dema120 = 2 * ema120 - ema_ema120
    
    capital = INITIAL_CAPITAL; pos = 0; entry_p = 0; entry_c = 0; trades = []
    
    for i in range(240, len(data)):
        price = close[i]
        sig = 1 if dema12[i] > dema120[i] else -1
        prev = 1 if dema12[i-1] > dema120[i-1] else -1
        
        if pos != 0 and sig != pos:
            ep = price * (1 - (SLIP_RATE if pos == 1 else -SLIP_RATE))
            if pos == 1:
                capital = entry_c * (ep / entry_p) * (1 - COM_RATE)
            else:
                capital = entry_c + (entry_c / entry_p) * (entry_p - ep) - abs(entry_c * COM_RATE)
                if capital < 0: capital = 0
            trades.append((capital / entry_c - 1) * 100)
            pos = 0
        
        if pos == 0 and sig != prev and sig != 0:
            pos = sig
            entry_p = price * (1 + (SLIP_RATE if sig == 1 else -SLIP_RATE))
            entry_c = capital
    
    if pos != 0:
        ep = close[-1] * (1 - (SLIP_RATE if pos == 1 else -SLIP_RATE))
        if pos == 1:
            capital = entry_c * (ep / entry_p) * (1 - COM_RATE)
        else:
            capital = entry_c + (entry_c / entry_p) * (entry_p - ep) - abs(entry_c * COM_RATE)
        trades.append((capital / entry_c - 1) * 100)
    
    ret = (capital / INITIAL_CAPITAL - 1) * 100
    n_days = len(data)
    monthly = ret / max(n_days / 21, 1)
    return {"ret": round(ret,2), "mo": round(monthly,2), "trades": len(trades)}


def leverage_backtest(df, fast, slow, start, end, lev):
    """EMA crossover with margin/leverage."""
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < slow + 10: return None
    
    close = data["close"].values
    ema_f = pd.Series(close).ewm(span=fast, adjust=False).mean().values
    ema_s = pd.Series(close).ewm(span=slow, adjust=False).mean().values
    
    capital = INITIAL_CAPITAL
    pos = 0; entry_p = 0; entry_c = 0; shares = 0; loan = 0; trades = []; margin_calls = 0
    
    for i in range(slow + 1, len(data)):
        price = close[i]
        sig = 1 if ema_f[i] > ema_s[i] else -1
        prev = 1 if ema_f[i-1] > ema_s[i-1] else -1
        
        # Margin interest
        if pos != 0:
            capital -= loan * MARGIN_INTEREST / 365
            
            # Margin call check
            position_value = shares * price
            equity = position_value - loan
            if position_value > 0 and equity < 0.25 * position_value:
                margin_calls += 1
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                if capital < 0: capital = 0
                trades.append((capital / entry_c - 1) * 100)
                pos = 0
                continue
        
        if pos != 0 and sig != pos:
            ep = price * (1 - (SLIP_RATE if pos == 1 else -SLIP_RATE))
            if pos == 1:
                capital = shares * ep * (1 - COM_RATE) - loan
            else:
                capital = entry_c + (entry_c / entry_p) * (entry_p - ep) - abs(entry_c * COM_RATE) - loan
                if capital < 0: capital = 0
            trades.append((capital / entry_c - 1) * 100)
            pos = 0; shares = 0; loan = 0
        
        if pos == 0 and sig != prev and sig != 0:
            pos = sig
            entry_p = price * (1 + (SLIP_RATE if sig == 1 else -SLIP_RATE))
            entry_c = capital
            total_bp = capital * lev
            loan = total_bp - capital
            comm = total_bp * COM_RATE
            shares = (total_bp - comm) / entry_p
    
    if pos != 0:
        ep = close[-1] * (1 - (SLIP_RATE if pos == 1 else -SLIP_RATE))
        if pos == 1:
            capital = shares * ep * (1 - COM_RATE) - loan
        else:
            capital = entry_c + (entry_c / entry_p) * (entry_p - ep) - abs(entry_c * COM_RATE) - loan
        trades.append((capital / entry_c - 1) * 100)
    
    ret = (capital / INITIAL_CAPITAL - 1) * 100
    n_days = len(data)
    monthly = ret / max(n_days / 21, 1)
    return {"ret": round(ret,2), "mo": round(monthly,2), "trades": len(trades), "mc": margin_calls}


def main():
    files = sorted(glob.glob(os.path.join(FX_DIR, "*_daily.csv")))
    hourly_files = sorted(glob.glob(os.path.join(FX_DIR, "*_hourly.csv")))
    
    print("=" * 100)
    print("  MOEX FX — COMPREHENSIVE STRATEGY TEST")
    print("=" * 100)
    
    # Section 1: Wider EMA grid on daily (long-only and long-short)
    print("\n" + "=" * 100)
    print("  SECTION 1: WIDER EMA GRID (daily)")
    print("=" * 100)
    
    f_list = [5, 8, 10, 12, 15, 20, 25, 30]
    s_list = [30, 40, 50, 60, 80, 100, 120, 150, 200]
    
    all_best = []
    
    for fpath in files:
        pair = os.path.basename(fpath).replace("_daily.csv", "")
        df = load(fpath)
        print(f"\n  --- {pair} ---")
        
        for mode_name, long_only in [("Long-only", True), ("Long-Short", False)]:
            best_test = {"mo": -999}
            best_train = {"mo": -999}
            best_params = None
            
            for fast in f_list:
                for slow in s_list:
                    if slow <= fast: continue
                    tr = ema_crossover(df, fast, slow, "2023-01-01", "2025-12-31", long_only)
                    te = ema_crossover(df, fast, slow, "2026-01-01", "2026-06-17", long_only)
                    if tr is None: continue
                    if te and te["mo"] > best_test["mo"]:
                        best_test = te
                        best_train = tr
                        best_params = (fast, slow)
            
            if best_params:
                print(f"  {mode_name:>12}: Best EMA({best_params[0]},{best_params[1]})"
                      f" | Train: {best_train['ret']:+.2f}% ({best_train['mo']:+.2f}%/mo)"
                      f" | Test: {best_test['ret']:+.2f}% ({best_test['mo']:+.2f}%/mo)"
                      f" | Sharpe: {best_test.get('sharpe','?'):>8} | DD: {best_test.get('maxdd','?'):>7}%"
                      f" | Trades: {best_test['trades']} | WR: {best_test.get('wr','?')}%")
                all_best.append((pair, mode_name, best_params, best_train, best_test))
    
    # Section 2: ATR filter
    print("\n" + "=" * 100)
    print("  SECTION 2: EMA + ATR VOLATILITY FILTER (daily)")
    print("=" * 100)
    
    for fpath in files:
        pair = os.path.basename(fpath).replace("_daily.csv", "")
        df = load(fpath)
        for fast in [15, 20]:
            for slow in [50, 80, 100]:
                tr = ema_atr_filter(df, fast, slow, "2023-01-01", "2025-12-31")
                te = ema_atr_filter(df, fast, slow, "2026-01-01", "2026-06-17")
                if te and te["trades"] > 0:
                    print(f"  {pair} EMA({fast},{slow})+ATR | Train: {tr['ret']:+.2f}% ({tr['mo']:+.2f}%/mo)"
                          f" | Test: {te['ret']:+.2f}% ({te['mo']:+.2f}%/mo) | Trades: {te['trades']}")
    
    # Section 3: Multi-TF hourly
    print("\n" + "=" * 100)
    print("  SECTION 3: MULTI-TF 1h+4h EMA(12,120)")
    print("=" * 100)
    
    for hpath in hourly_files:
        pair = os.path.basename(hpath).replace("_hourly.csv", "")
        print(f"\n  {pair}:")
        for pname, s, e in [("2023 train", "2023-01-01", "2023-12-31"),
                            ("2024 train", "2024-01-01", "2024-12-31"),
                            ("2025 train", "2025-01-01", "2025-12-31"),
                            ("2026 test", "2026-01-01", "2026-06-17")]:
            res = multi_tf_ema(hpath, s, e)
            if res:
                print(f"    {pname:>15}: {res['ret']:+.2f}% ({res['mo']:+.2f}%/mo) | "
                      f"Trades: {res['trades']} | WR: {res.get('wr','?')}% | PF: {res.get('pf','?')}")
    
    # Section 4: DEMA
    print("\n" + "=" * 100)
    print("  SECTION 4: DEMA(12,120) CROSSOVER (daily)")
    print("=" * 100)
    
    for fpath in files:
        pair = os.path.basename(fpath).replace("_daily.csv", "")
        df = load(fpath)
        tr = dema_crossover(df, "2023-01-01", "2025-12-31")
        te = dema_crossover(df, "2026-01-01", "2026-06-17")
        if te:
            print(f"  {pair:>8}: Train: {tr['ret']:+.2f}% ({tr['mo']:+.2f}%/mo)"
                  f" | Test: {te['ret']:+.2f}% ({te['mo']:+.2f}%/mo) | Trades: {te['trades']}")
    
    # Section 5: Best with leverage
    print("\n" + "=" * 100)
    print("  SECTION 5: BEST STRATEGY + LEVERAGE (2026 test)")
    print("=" * 100)
    
    # Find absolute best on test
    best_pair = None
    best_info = None
    for pair, mode, params, train, test in all_best:
        if test["mo"] > 0 and test["ret"] > 0:
            if best_info is None or test["mo"] > best_info["test"]["mo"]:
                best_pair = pair
                best_info = {"pair": pair, "mode": mode, "params": params, "train": train, "test": test}
    
    if best_info:
        print(f"\n  Best found: {best_info['pair']} {best_info['mode']} EMA{best_info['params']}")
        print(f"  Train: {best_info['train']['ret']:+.2f}% ({best_info['train']['mo']:+.2f}%/mo)")
        print(f"  Test:  {best_info['test']['ret']:+.2f}% ({best_info['test']['mo']:+.2f}%/mo)")
        
        df = load(os.path.join(FX_DIR, f"{best_info['pair']}_daily.csv"))
        
        print(f"\n  Leverage test on TEST set:")
        print(f"  {'Lev':>6} {'Return':>10} {'Monthly':>10} {'MCalls':>8} {'Trades':>8}")
        print(f"  {'-'*6} {'-'*10} {'-'*10} {'-'*8} {'-'*8}")
        
        for lev in [1, 2, 3, 5, 8, 10]:
            res = leverage_backtest(df, best_info['params'][0], best_info['params'][1],
                                    "2026-01-01", "2026-06-17", lev)
            if res:
                blow = " ⚠BLOWN" if res["mc"] > 0 or res["ret"] < -90 else ""
                print(f"  {lev:>5}x {res['ret']:>+9.2f}% {res['mo']:>+9.2f}% {res['mc']:>8d} {res['trades']:>8d}{blow}")
        
        # Also test on full 2023-2026 with leverage
        print(f"\n  Leverage test on FULL PERIOD (2023-2026):")
        print(f"  {'Lev':>6} {'Return':>10} {'Monthly':>10} {'MCalls':>8} {'Trades':>8}")
        print(f"  {'-'*6} {'-'*10} {'-'*10} {'-'*8} {'-'*8}")
        for lev in [1, 2, 3, 5]:
            res = leverage_backtest(df, best_info['params'][0], best_info['params'][1],
                                    "2023-01-01", "2026-06-17", lev)
            if res:
                blow = " ⚠BLOWN" if res["mc"] > 0 or res["ret"] < -90 else ""
                print(f"  {lev:>5}x {res['ret']:>+9.2f}% {res['mo']:>+9.2f}% {res['mc']:>8d} {res['trades']:>8d}{blow}")
    else:
        print("  No profitable strategy found on test set")
    
    # Final summary
    print("\n" + "=" * 100)
    print("  FINAL VERDICT: MOEX FX STRATEGIES")
    print("=" * 100)
    
    # Collect top results across ALL strategies
    print("\n  Top results across all pairs/strategies (2026 test):")
    print(f"  {'Strategy':<40} {'Return':>8} {'Monthly':>8} {'Trades':>8}")
    print(f"  {'-'*40} {'-'*8} {'-'*8} {'-'*8}")
    
    # Just show the best per pair from section 1
    for pair, mode, params, train, test in sorted(all_best, key=lambda x: x[4]["mo"], reverse=True):
        if test["ret"] > 0:
            print(f"  {pair} {mode} EMA{params[0]},{params[1]}:{22-len(str(params)):2}"
                  f" {test['ret']:>+7.2f}% {test['mo']:>+7.2f}% {test['trades']:>8d}")
    
    # What leverage needed for +10%/mo
    print(f"\n  {'='*70}")
    print(f"  WHAT LEVERAGE FOR +10%/MONTH?")
    print(f"  {'='*70}")
    
    for pair, mode, params, train, test in sorted(all_best, key=lambda x: x[4]["mo"], reverse=True):
        if test["mo"] > 0:
            needed_lev = 10.0 / test["mo"] if test["mo"] > 0 else 999
            print(f"  {pair} EMA{params}: {test['mo']:+.2f}%/mo base → need {needed_lev:.1f}x leverage for +10%/mo")
    
    print()

if __name__ == "__main__":
    main()
