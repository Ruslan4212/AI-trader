#!/usr/bin/env python3
import os, sys, glob, json, warnings, itertools
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

FX_DIR = "ml_training/data/fx"
INITIAL_CAPITAL = 20000.0
COM_RATE = 0.0005
SLIP_RATE = 0.001

def load_data(path):
    df = pd.read_csv(path, parse_dates=["time"], low_memory=False)
    df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
    return df

def ema_crossover_backtest(df, fast, slow, start, end, leverage=1):
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < slow:
        return None
    
    close = data["close"].values
    ema_fast = pd.Series(close).ewm(span=fast, adjust=False).mean().values
    ema_slow = pd.Series(close).ewm(span=slow, adjust=False).mean().values
    
    capital = INITIAL_CAPITAL
    position = 0  # 0=none, 1=long, -1=short
    entry_price = 0
    entry_cap = 0
    shares = 0.0
    trades = []
    
    for i in range(slow, len(data)):
        price = close[i]
        dt = data["time"].iloc[i]
        
        sig = 1 if ema_fast[i] > ema_slow[i] else -1
        
        if position != 0 and sig != position:
            # Exit
            exit_price = price * (1 - (SLIP_RATE if position == 1 else -SLIP_RATE))
            if position == 1:
                capital = shares * exit_price * (1 - COM_RATE)
            else:
                capital = entry_cap + (entry_cap / entry_price) * (entry_price - exit_price) - abs(shares * exit_price * COM_RATE)
                if capital < 0:
                    capital = 0
            
            pnl = (capital / entry_cap - 1) * 100 if entry_cap > 0 else 0
            trades.append({"entry_dt": entry_dt, "exit_dt": dt, "type": "LONG" if position == 1 else "SHORT", "pnl": pnl})
            position = 0
        
        if position == 0 and i >= slow + 1:
            sig_now = 1 if ema_fast[i] > ema_slow[i] else -1
            sig_prev = 1 if ema_fast[i-1] > ema_slow[i-1] else -1
            if sig_now != sig_prev and sig_now != 0:
                position = sig_now
                entry_price = price * (1 + (SLIP_RATE if sig_now == 1 else -SLIP_RATE))
                entry_cap = capital * leverage
                entry_dt = dt
                total_bp = capital * leverage
                loan = total_bp - capital
                comm = total_bp * COM_RATE
                shares = (total_bp - comm) / entry_price
    
    # Close final
    if position != 0:
        price = close[-1]
        exit_price = price * (1 - (SLIP_RATE if position == 1 else -SLIP_RATE))
        if position == 1:
            capital = shares * exit_price * (1 - COM_RATE)
        else:
            capital = entry_cap + (entry_cap / entry_price) * (entry_price - exit_price) - abs(shares * exit_price * COM_RATE)
            if capital < 0:
                capital = 0
        pnl = (capital / entry_cap - 1) * 100 if entry_cap > 0 else 0
        trades.append({"entry_dt": entry_dt, "exit_dt": data["time"].iloc[-1], "type": "LONG" if position == 1 else "SHORT", "pnl": pnl})
    
    total_ret = (capital / INITIAL_CAPITAL - 1) * 100
    n_days = len(data)
    monthly = total_ret / max(n_days / 21, 1)
    
    # Sharpe
    daily_close = close[slow:]
    daily_ret = pd.Series(daily_close).pct_change().dropna()
    sharpe = float(np.mean(daily_ret) / np.std(daily_ret) * np.sqrt(252)) if np.std(daily_ret) > 1e-10 else 0
    
    # Max DD
    eq = [INITIAL_CAPITAL]
    for t in trades:
        eq.append(eq[-1] * (1 + t["pnl"]/100))
    eq_series = np.array(eq)
    peak = np.maximum.accumulate(eq_series)
    dd = (eq_series - peak) / peak
    maxdd = float(np.min(dd)) * 100
    
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    w_rate = len(wins) / len(trades) * 100 if trades else 0
    gp = sum(t["pnl"] for t in wins)
    gl = abs(sum(t["pnl"] for t in losses))
    pf = gp / gl if gl > 0 else 0
    
    return {
        "return_pct": round(total_ret, 2),
        "monthly_pct": round(monthly, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(maxdd, 2),
        "trades": len(trades),
        "win_rate": round(w_rate, 1),
        "profit_factor": round(pf, 2),
        "capital": round(capital, 2),
        "params": f"EMA({fast},{slow})"
    }

def main():
    os.makedirs(FX_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(FX_DIR, "*_daily.csv")))
    if not files:
        print("No FX data files found. Run download_fx_moex.py first.")
        return
    
    print("=" * 90)
    print("  MOEX FX CURRENCY PAIR — EMA CROSSOVER BACKTEST")
    print("=" * 90)
    
    fast_list = [10, 12, 15, 20, 30]
    slow_list = [50, 80, 100, 120, 150, 200]
    
    for fpath in files:
        pair_name = os.path.basename(fpath).replace("_daily.csv", "")
        df = load_data(fpath)
        print(f"\n{'=' * 90}")
        print(f"  {pair_name} — {len(df)} daily candles ({df['time'].min().date()} to {df['time'].max().date()})")
        print(f"  Last close: {df['close'].iloc[-1]:.4f}")
        print(f"{'=' * 90}")
        
        # Grid search on training data
        best_train = None
        best_params = None
        print(f"\n  TRAINING (2023-2025) — Grid Search")
        print(f"  {'Fast':>5} {'Slow':>5} {'Return':>10} {'Monthly':>10} {'Sharpe':>8} {'MaxDD':>8} {'Trades':>7} {'Win%':>7}")
        print(f"  {'-'*5} {'-'*5} {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*7} {'-'*7}")
        
        for fast in fast_list:
            for slow in slow_list:
                if slow <= fast:
                    continue
                res = ema_crossover_backtest(df, fast, slow, "2023-01-01", "2025-12-31")
                if res is None:
                    continue
                print(f"  {fast:>5} {slow:>5} {res['return_pct']:>+9.2f}% {res['monthly_pct']:>+9.2f}% {res['sharpe']:>8.3f} {res['max_dd_pct']:>7.2f}% {res['trades']:>7d} {res['win_rate']:>6.1f}%")
                if best_train is None or res["monthly_pct"] > best_train["monthly_pct"]:
                    best_train = res
                    best_params = (fast, slow)
        
        if best_train is None:
            print("  No valid results")
            continue
        
        print(f"\n  BEST TRAIN: {best_train['params']} → {best_train['return_pct']:+.2f}% ({best_train['monthly_pct']:+.2f}%/mo)")
        
        # Test the best params on test set
        print(f"\n  TEST (2026) — {best_train['params']}")
        test_res = ema_crossover_backtest(df, best_params[0], best_params[1], "2026-01-01", "2026-06-17")
        if test_res:
            print(f"  Return: {test_res['return_pct']:+.2f}% | Monthly: {test_res['monthly_pct']:+.2f}% | Sharpe: {test_res['sharpe']:.3f} | MaxDD: {test_res['max_dd_pct']:.2f}% | Trades: {test_res['trades']} | Win: {test_res['win_rate']:.1f}%")
        
        # Leverage test
        print(f"\n  LEVERAGE TEST — {best_train['params']} on TEST 2026")
        print(f"  {'Lev':>5} {'Return':>10} {'Monthly':>10} {'Sharpe':>8} {'MaxDD':>8} {'Trades':>7} {'Win%':>7}")
        print(f"  {'-'*5} {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*7} {'-'*7}")
        
        for lev in [1, 2, 3, 5, 10]:
            res = ema_crossover_backtest(df, best_params[0], best_params[1], "2026-01-01", "2026-06-17", leverage=lev)
            if res:
                mc_flag = " ⚠" if res["return_pct"] < -90 else ""
                print(f"  {lev:>5}x {res['return_pct']:>+9.2f}% {res['monthly_pct']:>+9.2f}% {res['sharpe']:>8.3f} {res['max_dd_pct']:>7.2f}% {res['trades']:>7d} {res['win_rate']:>6.1f}%{mc_flag}")
        
        # Leverage test on TRAIN too
        print(f"\n  LEVERAGE TEST — {best_train['params']} on TRAIN (2023-2025)")
        print(f"  {'Lev':>5} {'Return':>10} {'Monthly':>10} {'Sharpe':>8} {'MaxDD':>8} {'Trades':>7} {'Win%':>7}")
        print(f"  {'-'*5} {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*7} {'-'*7}")
        for lev in [1, 2, 3, 5, 10]:
            res = ema_crossover_backtest(df, best_params[0], best_params[1], "2023-01-01", "2025-12-31", leverage=lev)
            if res:
                mc_flag = " ⚠" if res["return_pct"] < -90 else ""
                print(f"  {lev:>5}x {res['return_pct']:>+9.2f}% {res['monthly_pct']:>+9.2f}% {res['sharpe']:>8.3f} {res['max_dd_pct']:>7.2f}% {res['trades']:>7d} {res['win_rate']:>6.1f}%{mc_flag}")

if __name__ == "__main__":
    main()
