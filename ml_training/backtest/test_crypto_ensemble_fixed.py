#!/usr/bin/env python3
"""
CRYPTO HOURLY ENSEMBLE — FIXED CAPITAL ALLOCATION
5 strategies × 15 pairs, voting-based entries
"""

import os, sys, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

DATA_DIR = "ml_training/data/crypto_hourly"
INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.001

# ====== STRATEGY SIGNAL GENERATORS ======

def sig_ema(close, fast=5, slow=20):
    ema_f = pd.Series(close).ewm(span=fast, adjust=False).mean().values
    ema_s = pd.Series(close).ewm(span=slow, adjust=False).mean().values
    sig = np.zeros(len(close))
    for i in range(slow + 1, len(close)):
        above, was = ema_f[i] > ema_s[i], ema_f[i-1] > ema_s[i-1]
        if above and not was: sig[i] = 1
        elif not above and was: sig[i] = -1
    return sig

def sig_ema12_50(close):
    return sig_ema(close, 12, 50)

def sig_rsi(close, period=14, oversold=25, overbought=75):
    n = len(close)
    delta = np.diff(close); gain = np.where(delta > 0, delta, 0); loss = np.where(delta < 0, -delta, 0)
    avg_g = np.full(n, np.nan); avg_l = np.full(n, np.nan)
    gs = pd.Series(gain).rolling(period).mean().values
    ls = pd.Series(loss).rolling(period).mean().values
    avg_g[period:] = gs[period-1:]; avg_l[period:] = ls[period-1:]
    rsi = np.full(n, 50.0)
    for i in range(period, n):
        rsi[i] = 100 - 100 / (1 + avg_g[i] / max(avg_l[i], 1e-10))
    ema200 = pd.Series(close).ewm(span=200, adjust=False).mean().values
    sig = np.zeros(n)
    for i in range(period + 200, n):
        up = close[i] > ema200[i]
        if up and rsi[i] < oversold and rsi[i] > rsi[i-1]: sig[i] = 1
        elif not up and rsi[i] > overbought and rsi[i] < rsi[i-1]: sig[i] = -1
    return sig

def sig_bb(close, period=20, std=2.0):
    sma = pd.Series(close).rolling(period).mean().values
    s = pd.Series(close).rolling(period).std().values
    upper, lower = sma + std * s, sma - std * s
    sig = np.zeros(len(close))
    for i in range(period + 1, len(close)):
        if close[i] > upper[i] and close[i] > close[i-1]: sig[i] = 1
        elif close[i] < lower[i] and close[i] < close[i-1]: sig[i] = -1
    return sig

def sig_volume(close, volume, vol_period=20):
    vol_ma = pd.Series(volume).rolling(vol_period).mean().values
    ema50 = pd.Series(close).ewm(span=50, adjust=False).mean().values
    sig = np.zeros(len(close))
    for i in range(vol_period + 50, len(close)):
        if vol_ma[i] <= 0: continue
        surge = volume[i] > 1.5 * vol_ma[i]
        if close[i] > ema50[i] and close[i] > close[i-1] and surge: sig[i] = 1
        elif close[i] < ema50[i] and close[i] < close[i-1] and surge: sig[i] = -1
    return sig

def combine_signals(signal_list, min_agree=2):
    n = len(signal_list[0]); combined = np.zeros(n)
    for i in range(n):
        buy = sum(1 for s in signal_list if s[i] > 0)
        sell = sum(1 for s in signal_list if s[i] < 0)
        if buy >= min_agree: combined[i] = 1
        elif sell >= min_agree: combined[i] = -1
    return combined

def backtest_pair(data, signals, alloc, lev=1.0):
    close = data["close"].values; n = len(close)
    capital = alloc; pos = 0; entry_p = 0; entry_c = alloc; loan = 0; shares = 0
    trades = []
    
    for i in range(1, n):
        sig, price = signals[i], close[i]
        
        if pos != 0:
            mv = shares * price; equity = mv - loan
            if mv > 0 and equity < 0.25 * mv:
                capital = max(equity, 0); trades.append({"pnl": (capital/entry_c-1)*100, "mc": True})
                pos = 0; shares = 0; loan = 0; continue
        
        if pos == 1 and sig == -1:
            ep = price * (1 - SLIP_RATE)
            capital = max(shares * ep * (1 - COM_RATE) - loan, 0)
            trades.append({"pnl": (capital/entry_c-1)*100, "mc": False})
            pos = 0; shares = 0; loan = 0
        
        if pos == 0 and sig == 1:
            pos = 1; entry_c = capital
            total_bp = capital * lev; loan = total_bp - capital
            entry_p = price * (1 + SLIP_RATE)
            shares = (total_bp - total_bp * COM_RATE) / entry_p
    
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = max(shares * ep * (1 - COM_RATE) - loan, 0)
        trades.append({"pnl": (capital/entry_c-1)*100, "mc": False})
    
    return capital, trades


def main():
    print("=" * 100)
    print("  CRYPTO HOURLY ENSEMBLE — FIXED capital allocation")
    print("  5 strategies × 15 pairs | Equal weight per pair")
    print("=" * 100)
    
    # Load data
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*_1h.csv")))
    if not files:
        # Check alt locations
        for d in ["ml_training/data/crypto", "ml_training/data/crypto20"]:
            if os.path.exists(d):
                files.extend(glob.glob(os.path.join(d, "*_1h.csv")))
        files = sorted(set(files))
    
    if not files:
        print("No hourly data found!")
        return
    
    pairs_data = {}
    for fpath in files:
        name = os.path.basename(fpath).replace("_1h.csv", "").replace("_hourly.csv", "").upper()
        try:
            df = pd.read_csv(fpath, parse_dates=["time"]).dropna(subset=["close"])
            df = df.sort_values("time").reset_index(drop=True)
            if len(df) >= 500:
                pairs_data[name] = df
        except:
            pass
    
    print(f"\n  Loaded {len(pairs_data)} pairs")
    for name in list(pairs_data.keys())[:5]:
        print(f"    {name}: {len(pairs_data[name])} rows")
    if len(pairs_data) > 5:
        print(f"    ... and {len(pairs_data)-5} more")
    
    test_start, test_end = "2026-01-01", "2026-06-17"
    
    # Configs to test
    configs = [
        (2, 1, "2str_1x"), (3, 1, "3str_1x"), (4, 1, "4str_1x"),
        (2, 2, "2str_2x"), (3, 2, "3str_2x"), (2, 3, "2str_3x"), (3, 3, "3str_3x"),
    ]
    
    print(f"\n{'='*100}")
    print(f"  ALL CONFIGURATIONS — {test_start} to {test_end}")
    print(f"  CAPITAL PER PAIR = {INIT_CAP}/N where N = number of pairs")
    print(f"{'='*100}")
    print(f"\n  {'Config':<15} {'Return':>10} {'Monthly':>10} {'Trades':>7} {'T/day':>7} {'Win%':>7} {'PF':>7} {'For+10%':>10}")
    print(f"  {'-'*15} {'-'*10} {'-'*10} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*10}")
    
    best_config = None
    
    for min_agree, lev, label in configs:
        n_pairs = len(pairs_data)
        alloc_per_pair = INIT_CAP / n_pairs
        
        total_capital = 0.0
        all_trades = []
        
        for name, df in pairs_data.items():
            mask = (df["time"] >= test_start) & (df["time"] <= test_end)
            test_data = df[mask].copy().reset_index(drop=True)
            if len(test_data) < 100: continue
            
            close = test_data["close"].values
            vol = test_data["volume"].values
            
            # Generate signals
            s1 = sig_ema(close, 5, 20)
            s2 = sig_ema(close, 12, 50)
            s3 = sig_rsi(close)
            s4 = sig_bb(close)
            s5 = sig_volume(close, vol)
            
            combined = combine_signals([s1, s2, s3, s4, s5], min_agree)
            
            capital, trades = backtest_pair(test_data, combined, alloc_per_pair, lev)
            total_capital += capital
            all_trades.extend(trades)
        
        n_trades = len(all_trades)
        ret = (total_capital / INIT_CAP - 1) * 100
        n_days = max((pd.Timestamp(test_end) - pd.Timestamp(test_start)).days, 1)
        monthly = ret / max(n_days / 30.5, 1)
        tpd = n_trades / n_days
        
        wins = [t for t in all_trades if t["pnl"] > 0]
        losses = [t for t in all_trades if t["pnl"] <= 0]
        wr = len(wins) / n_trades * 100 if n_trades else 0
        gp = sum(t["pnl"] for t in wins)
        gl = abs(sum(t["pnl"] for t in losses))
        pf = gp / gl if gl > 0 else 0
        
        if monthly > 0:
            need = 10.0 / monthly
        else:
            need = 999
        
        flag = " ✅" if monthly >= 10 else ""
        print(f"  {label:<15} {ret:>+9.2f}% {monthly:>+9.2f}% {n_trades:>7d} {tpd:>6.2f} {wr:>6.1f}% {pf:>6.2f} {need:>7.1f}x{flag}")
        
        if best_config is None or monthly > best_config[2]:
            best_config = (label, ret, monthly, n_trades, tpd, wr, pf, min_agree, lev)
    
    if best_config:
        print(f"\n{'='*100}")
        print(f"  BEST CONFIG: {best_config[0]}")
        print(f"  Monthly: {best_config[2]:+.2f}%/mo | Trades/day: {best_config[4]:.2f}")
        print(f"  {best_config[1]:+.2f}% total | Win rate: {best_config[5]:.1f}%")
        
        label, ret, monthly, n_trades, tpd, wr, pf, min_agree, lev = best_config
        
        # Detailed per-pair breakdown for best config
        print(f"\n  PER-PAIR BREAKDOWN ({best_config[0]}):")
        print(f"  {'Pair':<10} {'Trades':>7} {'Win%':>7} {'PF':>7} {'Signal':>8} {'Ret':>10} {'Mo':>8}")
        print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*7} {'-'*8} {'-'*10} {'-'*8}")
        
        alloc_per_pair = INIT_CAP / len(pairs_data)
        pair_results = []
        
        for name, df in pairs_data.items():
            mask = (df["time"] >= test_start) & (df["time"] <= test_end)
            test_data = df[mask].copy().reset_index(drop=True)
            if len(test_data) < 100: continue
            
            close = test_data["close"].values; vol = test_data["volume"].values
            s1 = sig_ema(close, 5, 20); s2 = sig_ema(close, 12, 50)
            s3 = sig_rsi(close); s4 = sig_bb(close); s5 = sig_volume(close, vol)
            combined = combine_signals([s1, s2, s3, s4, s5], min_agree)
            
            capital, trades = backtest_pair(test_data, combined, alloc_per_pair, lev)
            pair_ret = (capital / alloc_per_pair - 1) * 100
            n_sigs = np.sum(combined != 0)
            
            wins = [t for t in trades if t["pnl"] > 0]
            losses = [t for t in trades if t["pnl"] <= 0]
            wr_p = len(wins) / len(trades) * 100 if trades else 0
            gp = sum(t["pnl"] for t in wins); gl = abs(sum(t["pnl"] for t in losses))
            pf_p = gp / gl if gl > 0 else 0
            
            mo_p = pair_ret / max(n_days / 30.5, 1)
            pair_results.append((name, len(trades), wr_p, pf_p, n_sigs, pair_ret, mo_p))
        
        # Sort by return
        pair_results.sort(key=lambda x: x[5], reverse=True)
        for r in pair_results:
            print(f"  {r[0]:<10} {r[1]:>7d} {r[2]:>6.1f}% {r[3]:>6.2f} {r[4]:>8d} {r[5]:>+9.2f}% {r[6]:>+7.2f}%")
        
        # Combined portfolio metrics
        profitable = sum(1 for r in pair_results if r[5] > 0)
        print(f"\n  Прибыльных пар: {profitable}/{len(pair_results)}")
        
        # What leverage for +10%/mo if not already achieved
        if monthly < 10 and monthly > 0:
            need = 10.0 / monthly
            print(f"\n  Для +10%/мес: нужно {need:.1f}x плечо (сейчас {lev}x)")
        elif monthly >= 10:
            print(f"\n  ✅ +10%/МЕС ДОСТИГНУТО при {lev}x плече!")
    
    print()

if __name__ == "__main__":
    main()
