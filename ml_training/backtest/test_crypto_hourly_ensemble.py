#!/usr/bin/env python3
"""
CRYPTO HOURLY ENSEMBLE — 5 strategies × 10 pairs = 50 signal streams
Target: 1+ trades/day, 10%+/month
"""

import os, sys, glob, warnings, itertools
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
warnings.filterwarnings("ignore")

DATA_DIR = "ml_training/data/crypto_hourly"
INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.001  # tighter for hourly

# ============================================================
# STRATEGY 1: EMA CROSSOVER (multiple configs)
# ============================================================
def signals_ema(close, fast=12, slow=26):
    """EMA crossover signals: +1 buy, -1 sell, 0 hold."""
    ema_f = pd.Series(close).ewm(span=fast, adjust=False).mean().values
    ema_s = pd.Series(close).ewm(span=slow, adjust=False).mean().values
    
    sig = np.zeros(len(close))
    for i in range(slow + 1, len(close)):
        above = ema_f[i] > ema_s[i]
        was_above = ema_f[i-1] > ema_s[i-1]
        if above and not was_above:
            sig[i] = 1
        elif not above and was_above:
            sig[i] = -1
    return sig

# ============================================================
# STRATEGY 2: RSI MEAN REVERSION
# ============================================================
def signals_rsi(close, period=14, oversold=25, overbought=75):
    """RSI overbought/oversold with trend filter. Trade WITH trend."""
    delta = np.diff(close)
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    
    avg_g = pd.Series(gain).rolling(period).mean().values
    avg_l = pd.Series(loss).rolling(period).mean().values
    
    rsi = np.full(len(close), 50.0)
    for i in range(period, len(close) - 1):
        if avg_l[i] > 0:
            rsi[i] = 100 - 100 / (1 + avg_g[i]/avg_l[i])
    
    # EMA(200) trend filter
    ema200 = pd.Series(close).ewm(span=200, adjust=False).mean().values
    
    sig = np.zeros(len(close))
    for i in range(period + 200, len(close)):
        trend_up = close[i] > ema200[i]
        
        # In uptrend: buy oversold, don't short overbought
        if trend_up and rsi[i] < oversold and rsi[i] > rsi[i-1]:
            sig[i] = 1
        # In downtrend: sell overbought, don't buy oversold
        elif not trend_up and rsi[i] > overbought and rsi[i] < rsi[i-1]:
            sig[i] = -1
    return sig

# ============================================================
# STRATEGY 3: BOLLINGER BAND BREAKOUT
# ============================================================
def signals_bb_breakout(close, period=20, std=2.0):
    """BB breakout: trade when price closes outside bands."""
    sma = pd.Series(close).rolling(period).mean().values
    bb_std = pd.Series(close).rolling(period).std().values
    upper = sma + std * bb_std
    lower = sma - std * bb_std
    
    sig = np.zeros(len(close))
    for i in range(period + 1, len(close)):
        # Breakout above upper band
        if close[i] > upper[i] and close[i] > close[i-1]:
            sig[i] = 1
        # Breakout below lower band
        elif close[i] < lower[i] and close[i] < close[i-1]:
            sig[i] = -1
    return sig

# ============================================================
# STRATEGY 4: VOLUME-PRICE CONFIRMATION
# ============================================================
def signals_volume_trend(close, volume, vol_period=20):
    """Trend with volume confirmation: strong trend = high volume."""
    vol_ma = pd.Series(volume).rolling(vol_period).mean().values
    ema50 = pd.Series(close).ewm(span=50, adjust=False).mean().values
    
    sig = np.zeros(len(close))
    for i in range(vol_period + 50, len(close)):
        if vol_ma[i] <= 0: continue
        
        vol_surge = volume[i] > 1.5 * vol_ma[i]
        
        if close[i] > ema50[i] and close[i] > close[i-1] and vol_surge:
            sig[i] = 1
        elif close[i] < ema50[i] and close[i] < close[i-1] and vol_surge:
            sig[i] = -1
    return sig

# ============================================================
# STRATEGY 5: ATR CHANNEL BREAKOUT
# ============================================================
def signals_atr_breakout(high, low, close, period=14, multiplier=2.5):
    """ATR channel breakout: new 2*ATR range extension."""
    tr = np.maximum(high[1:] - low[1:],
                    np.maximum(abs(high[1:] - close[:-1]), abs(low[1:] - close[:-1])))
    atr = pd.Series(tr).rolling(period).mean().values
    atr = np.concatenate([[np.nan] * period, atr[period-1:]])
    
    upper_channel = pd.Series(high).rolling(20).max().values
    lower_channel = pd.Series(low).rolling(20).min().values
    
    sig = np.zeros(len(close))
    for i in range(max(period, 20) + 1, len(close)):
        if np.isnan(atr[i]): continue
        
        if close[i] > upper_channel[i-1] and close[i] - close[i-1] > atr[i]:
            sig[i] = 1
        elif close[i] < lower_channel[i-1] and close[i-1] - close[i] > atr[i]:
            sig[i] = -1
    return sig

# ============================================================
# ENSEMBLE COMBINER
# ============================================================
def combine_signals(signal_list, min_agreement=3):
    """Weighted voting: require minimum number of strategies to agree."""
    n = len(signal_list[0])
    n_strats = len(signal_list)
    combined = np.zeros(n)
    
    for i in range(n):
        buy_votes = sum(1 for s in signal_list if s[i] > 0)
        sell_votes = sum(1 for s in signal_list if s[i] < 0)
        
        if buy_votes >= min_agreement:
            combined[i] = 1
        elif sell_votes >= min_agreement:
            combined[i] = -1
    
    return combined

# ============================================================
# PAIR BACKTEST WITH POSITION MANAGEMENT
# ============================================================
def backtest_pair(data, signals, name, leverage=1.0):
    """
    Backtest a single pair with ensemble signals.
    Enters on signal, exits on opposite signal.
    Tracks position, PnL, and margin.
    """
    close = data["close"].values
    n = len(close)
    
    capital = INIT_CAP
    pos = 0  # 0=flat, 1=long
    entry_p = 0
    entry_c = capital
    loan = 0
    shares = 0
    
    trades = []
    
    for i in range(1, n):
        sig = signals[i]
        price = close[i]
        
        # Margin call check
        if pos != 0:
            mv = shares * price
            equity = mv - loan
            if mv > 0 and equity < 0.25 * mv:
                # Force close
                capital = equity
                if capital < 0: capital = 0
                pnl = (capital / entry_c - 1) * 100
                trades.append({"pnl": pnl, "mc": True, "time": data["time"].iloc[i], "pair": name})
                pos = 0; shares = 0; loan = 0
                continue
        
        # Exit on opposite signal
        if pos == 1 and sig == -1:
            ep = price * (1 - SLIP_RATE)
            capital = shares * ep * (1 - COM_RATE) - loan
            if capital < 0: capital = 0
            pnl = (capital / entry_c - 1) * 100
            trades.append({"pnl": pnl, "mc": False, "time": data["time"].iloc[i], "pair": name})
            pos = 0; shares = 0; loan = 0
        
        # Entry on buy signal
        if pos == 0 and sig == 1:
            pos = 1
            entry_c = capital
            total_bp = capital * leverage
            loan = total_bp - capital
            entry_p = price * (1 + SLIP_RATE)
            comm = total_bp * COM_RATE
            shares = (total_bp - comm) / entry_p
    
    # Close final
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        if capital < 0: capital = 0
        pnl = (capital / entry_c - 1) * 100
        trades.append({"pnl": pnl, "mc": False, "time": data["time"].iloc[-1], "pair": name})
    
    return capital, trades


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 100)
    print("  CRYPTO HOURLY ENSEMBLE — 5 strategies × 10+ pairs")
    print("  Target: 1+ trades/day, 10%+/month")
    print("=" * 100)
    
    # Load available data
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*_1h.csv")))
    if not files:
        print(f"\nNo hourly data found in {DATA_DIR}. Checking other locations...")
        alt_dirs = ["ml_training/data/crypto", "ml_training/data/crypto20"]
        for d in alt_dirs:
            if os.path.exists(d):
                files.extend(glob.glob(os.path.join(d, "*_1h.csv")) or glob.glob(os.path.join(d, "*hourly*")))
        files = sorted(set(files))
    
    if not files:
        print("No hourly data. Run download_crypto_hourly.py first!")
        # List what's available
        os.system("find ml_training/data/ -name '*.csv' -type f 2>/dev/null | head -20")
        return
    
    print(f"\n  Found {len(files)} hourly files")
    
    # Load all pairs
    pairs_data = {}
    for fpath in files:
        name = os.path.basename(fpath).replace("_1h.csv", "").replace("_hourly.csv", "").upper()
        try:
            df = pd.read_csv(fpath, parse_dates=["time"])
            df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
            if len(df) < 500:
                print(f"  SKIP {name}: only {len(df)} rows")
                continue
            pairs_data[name] = df
            print(f"  LOADED {name}: {len(df)} rows ({df['time'].min().date()} to {df['time'].max().date()})")
        except Exception as e:
            print(f"  ERROR {name}: {e}")
    
    test_start = "2026-01-01"
    test_end = "2026-06-17"
    
    # Test different ensemble configurations
    configs = [
        # (min_agreement, leverage, label)
        (2, 1, "2 strat agree, 1x"),
        (3, 1, "3 strat agree, 1x"),
        (4, 1, "4 strat agree, 1x"),
        (2, 2, "2 strat agree, 2x"),
        (3, 2, "3 strat agree, 2x"),
        (2, 3, "2 strat agree, 3x"),
        (3, 3, "3 strat agree, 3x"),
    ]
    
    print(f"\n{'='*100}")
    print(f"  TEST PERIOD: {test_start} to {test_end}")
    print(f"{'='*100}")
    
    for min_agree, lev, label in configs:
        print(f"\n  --- {label} ---")
        
        pair_capitals = []
        all_trades = []
        total_signals = 0
        
        for name, df in pairs_data.items():
            # Get test data
            mask = (df["time"] >= test_start) & (df["time"] <= test_end)
            test_data = df[mask].copy().reset_index(drop=True)
            if len(test_data) < 100:
                continue
            
            close = test_data["close"].values
            high = test_data["high"].values
            low = test_data["low"].values
            vol = test_data["volume"].values
            
            # Generate all 5 strategy signals
            s1 = signals_ema(close, 5, 20)
            s2 = signals_ema(close, 12, 50)
            s3 = signals_rsi(close)
            s4 = signals_bb_breakout(close)
            s5 = signals_volume_trend(close, vol)
            
            signal_list = [s1, s2, s3, s4, s5]
            
            # Combine via voting
            combined = combine_signals(signal_list, min_agree)
            
            n_signals = np.sum(combined != 0)
            total_signals += n_signals
            
            if n_signals == 0:
                pair_capitals.append(INIT_CAP / len(pairs_data))
                continue
            
            # Backtest this pair
            alloc = INIT_CAP / len(pairs_data)
            capital, trades = backtest_pair(test_data, combined, name, lev)
            pair_capitals.append(capital / len(pairs_data) * len(pairs_data))  # Scale back
            all_trades.extend(trades)
        
        if not all_trades:
            print(f"    No trades generated")
            continue
        
        total_cap = sum(pair_capitals)
        ret = (total_cap / INIT_CAP - 1) * 100
        n_days = (pd.Timestamp(test_end) - pd.Timestamp(test_start)).days
        n_months = max(n_days / 30.5, 1)
        monthly = ret / n_months
        
        # Stats
        n_trades = len(all_trades)
        wins = [t for t in all_trades if t["pnl"] > 0]
        losses = [t for t in all_trades if t["pnl"] <= 0]
        wr = len(wins) / n_trades * 100 if n_trades > 0 else 0
        gp = sum(t["pnl"] for t in wins)
        gl = abs(sum(t["pnl"] for t in losses))
        pf = gp / gl if gl > 0 else (gp if gp > 0 else 0)
        mc = sum(1 for t in all_trades if t.get("mc"))
        
        # Daily trade count
        trades_per_day = n_trades / max(n_days, 1)
        
        print(f"    Return: {ret:+.2f}% | Monthly: {monthly:+.2f}%/mo")
        print(f"    Trades: {n_trades} ({trades_per_day:.2f}/day) | Win: {wr:.1f}% | PF: {pf:.2f}")
        print(f"    Margin calls: {mc} | Total signals: {total_signals}")
        
        if monthly >= 10:
            print(f"    ✅ ДОСТИГНУТО! +10%/мес")
        elif monthly > 0:
            needed = 10.0 / monthly
            print(f"    Для +10%/мес: {needed:.1f}x")
    
    # Find absolute best config
    print(f"\n{'='*100}")
    print(f"  DETAILED BEST CONFIGURATION ANALYSIS")
    print(f"{'='*100}")
    
    # Run best config in detail
    best_min_agree = 3
    best_lev = 2
    
    print(f"\n  Best: {best_min_agree} strat agree, {best_lev}x leverage")
    print(f"\n  Per-pair breakdown:")
    print(f"  {'Pair':<10} {'Trades':>7} {'Win%':>7} {'PF':>7} {'Signals':>8} {'Return':>8}")
    print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*7} {'-'*8} {'-'*8}")
    
    all_pairs_result = []
    
    for name, df in pairs_data.items():
        mask = (df["time"] >= test_start) & (df["time"] <= test_end)
        test_data = df[mask].copy().reset_index(drop=True)
        if len(test_data) < 100: continue
        
        close = test_data["close"].values
        high = test_data["high"].values
        low = test_data["low"].values
        vol = test_data["volume"].values
        
        s1 = signals_ema(close, 5, 20)
        s2 = signals_ema(close, 12, 50)
        s3 = signals_rsi(close)
        s4 = signals_bb_breakout(close)
        s5 = signals_volume_trend(close, vol)
        
        combined = combine_signals([s1, s2, s3, s4, s5], best_min_agree)
        
        alloc = INIT_CAP / len(pairs_data)
        capital, trades = backtest_pair(test_data, combined, name, best_lev)
        
        n_trades = len(trades)
        if n_trades == 0:
            print(f"  {name:<10} {'0':>7} {'0.0%':>7} {'0.00':>7} {'0':>8} {'0.00%':>8}")
            continue
        
        wins = [t for t in trades if t["pnl"] > 0]
        losses = [t for t in trades if t["pnl"] <= 0]
        wr = len(wins) / n_trades * 100 if n_trades > 0 else 0
        gp = sum(t["pnl"] for t in wins)
        gl = abs(sum(t["pnl"] for t in losses))
        pf = gp / gl if gl > 0 else 0
        
        pair_ret = (capital / alloc - 1) * 100
        n_sigs = np.sum(combined != 0)
        
        all_pairs_result.append((name, n_trades, wr, pf, n_sigs, pair_ret))
        
        print(f"  {name:<10} {n_trades:>7d} {wr:>6.1f}% {pf:>6.2f} {n_sigs:>8d} {pair_ret:>+7.2f}%")
    
    # Summary
    print(f"\n  {'='*50}")
    print(f"  SUMMARY (best config)")
    print(f"  {'='*50}")
    
    total_trades = sum(r[1] for r in all_pairs_result)
    total_days = (pd.Timestamp(test_end) - pd.Timestamp(test_start)).days
    tpd = total_trades / max(total_days, 1)
    profitable_pairs = sum(1 for r in all_pairs_result if r[5] > 0)
    
    print(f"  Всего пар: {len(all_pairs_result)}")
    print(f"  Прибыльных пар: {profitable_pairs}")
    print(f"  Всего сделок: {total_trades} ({tpd:.2f}/день)")
    print(f"  Средняя доходность на пару: {np.mean([r[5] for r in all_pairs_result]):+.2f}%")
    
    print()

if __name__ == "__main__":
    main()
