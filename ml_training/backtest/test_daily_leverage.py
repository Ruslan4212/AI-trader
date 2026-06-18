#!/usr/bin/env python3
import os, numpy as np, pandas as pd
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = "ml_training/data/daily"
INITIAL_CAPITAL = 20000.0
COM_RATE = 0.0005
SLIP_RATE = 0.001
MARGIN_INTEREST_APR = 0.20  # 20% annual margin rate

def load_sber():
    df = pd.read_csv(os.path.join(DATA_DIR, "SBER_daily.csv"), parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True)
    close = df["close"].values
    df["EMA12"] = pd.Series(close).ewm(span=12, adjust=False).mean()
    df["EMA120"] = pd.Series(close).ewm(span=120, adjust=False).mean()
    return df

def backtest(df, leverage, start_date="2023-01-01", end_date="2026-06-17"):
    mask = (df["time"] >= start_date) & (df["time"] <= end_date)
    df = df[mask].reset_index(drop=True)
    
    capital = INITIAL_CAPITAL
    equity_curve = []
    trades = []
    in_pos = False
    pos_type = 0  # 1=long, -1=short
    shares = 0.0
    loan = 0.0
    entry_capital = 0.0
    entry_idx = 0
    prev_signal = 0
    margin_calls = 0
    max_equity = capital
    
    for i in range(len(df)):
        row = df.iloc[i]
        price = float(row["close"])
        
        signal = 1 if row["EMA12"] > row["EMA120"] else -1
        
        if i == 0:
            prev_signal = signal
            equity_curve.append({"time": str(row["time"].date()), "equity": capital, "in_pos": False})
            continue
        
        sig_changed = signal != prev_signal
        
        # Calculate current equity
        if in_pos:
            market_value = shares * price
            equity = market_value - loan - abs(market_value - shares * price) * COM_RATE
        else:
            equity = capital
        
        # Track max equity for drawdown
        max_equity = max(max_equity, equity)
        equity_curve.append({"time": str(row["time"].date()), "equity": equity, "in_pos": in_pos})
        
        # Margin call check
        if in_pos:
            position_value = shares * price
            equity_pct = equity / position_value * 100 if position_value > 0 else 100
            if equity_pct < 25.0:  # Maintenance margin = 25%
                margin_calls += 1
                # Force close
                exit_price = price * (1 - SLIP_RATE)
                gross = shares * exit_price
                exit_comm = gross * COM_RATE
                capital = gross - exit_comm - loan
                in_pos = False
                trades.append({
                    "entry": str(df.iloc[entry_idx]["time"].date()),
                    "exit": str(row["time"].date()),
                    "type": "LONG" if pos_type == 1 else "SHORT",
                    "pnl_pct": round((capital / entry_capital - 1) * 100, 2),
                    "margin_call": True,
                })
                if capital <= 0:
                    break
                continue
            
            # Margin interest
            daily_interest = loan * MARGIN_INTEREST_APR / 365
            capital -= daily_interest
        
        # Exit signal
        if in_pos and sig_changed and signal != pos_type:
            if pos_type == 1:
                exit_price = price * (1 - SLIP_RATE)
                gross = shares * exit_price
                exit_comm = gross * COM_RATE
                capital = gross - exit_comm - loan
            else:
                exit_price = price * (1 + SLIP_RATE)
                cost = shares * exit_price
                exit_comm = cost * COM_RATE
                capital = entry_capital + (entry_capital / price) * (price - exit_price) - exit_comm - loan
            
            pnl_pct = (capital / entry_capital - 1) * 100 if entry_capital > 0 else 0
            trades.append({
                "entry": str(df.iloc[entry_idx]["time"].date()),
                "exit": str(row["time"].date()),
                "type": "LONG" if pos_type == 1 else "SHORT",
                "pnl_pct": round(pnl_pct, 2),
                "margin_call": False,
            })
            in_pos = False
        
        # Entry signal
        if not in_pos and sig_changed:
            pos_type = signal
            entry_capital = max(equity, capital)
            entry_idx = i
            
            if pos_type == 1:
                entry_price = price * (1 + SLIP_RATE)
                total_buying_power = entry_capital * leverage
                loan = total_buying_power - entry_capital
                commission = total_buying_power * COM_RATE
                shares = (total_buying_power - commission) / entry_price
            else:
                entry_price = price * (1 - SLIP_RATE)
                total_selling_power = entry_capital * leverage
                loan = total_selling_power - entry_capital
                commission = total_selling_power * COM_RATE
                shares = (total_selling_power - commission) / entry_price
            
            in_pos = True
        
        prev_signal = signal
    
    # Close final position
    if in_pos and capital > 0:
        last = df.iloc[-1]
        price = float(last["close"])
        if pos_type == 1:
            exit_price = price * (1 - SLIP_RATE)
            gross = shares * exit_price
            exit_comm = gross * COM_RATE
            capital = gross - exit_comm - loan
        else:
            exit_price = price * (1 + SLIP_RATE)
            cost = shares * exit_price
            exit_comm = cost * COM_RATE
            capital = entry_capital + (entry_capital / price) * (price - exit_price) - exit_comm - loan
        
        pnl_pct = (capital / entry_capital - 1) * 100 if entry_capital > 0 else 0
        trades.append({
            "entry": str(df.iloc[entry_idx]["time"].date()),
            "exit": str(last["time"].date()),
            "type": "LONG" if pos_type == 1 else "SHORT",
            "pnl_pct": round(pnl_pct, 2),
            "margin_call": False,
        })
    
    equity_curve_df = pd.DataFrame(equity_curve)
    return capital, trades, equity_curve_df, margin_calls

def compute_metrics(final_capital, trades, equity_df, margin_calls):
    ret = (final_capital / INITIAL_CAPITAL - 1) * 100
    n_trades = len(trades)
    wins = [t for t in trades if t["pnl_pct"] > 0]
    losses = [t for t in trades if t["pnl_pct"] <= 0]
    wr = len(wins) / n_trades * 100 if n_trades > 0 else 0
    gp = sum(t["pnl_pct"] for t in wins)
    gl = abs(sum(t["pnl_pct"] for t in losses))
    pf = gp / gl if gl > 0 else (gp if gp > 0 else 0)
    
    eq = equity_df["equity"].values
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak
    maxdd = float(np.min(dd)) * 100
    
    daily_rets = pd.Series(eq).pct_change().dropna()
    sharpe = float(np.mean(daily_rets) / np.std(daily_rets) * np.sqrt(252)) if np.std(daily_rets) > 1e-10 else 0
    
    n_days = len(equity_df)
    monthly = ret / max(n_days / 21, 1)
    
    return {
        "return_pct": round(ret, 2),
        "monthly_pct": round(monthly, 2),
        "cagr_pct": round((((final_capital / INITIAL_CAPITAL) ** (365 / max(n_days, 1)) - 1) * 100), 2) if n_days > 0 and final_capital > 0 else (-100 if final_capital <= 0 else 0),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(maxdd, 2),
        "margin_calls": margin_calls,
        "trades": n_trades,
        "win_rate_pct": round(wr, 1),
        "profit_factor": round(pf, 2),
        "final_capital": round(final_capital, 2),
    }

def main():
    print("=" * 80)
    print("  DAILY EMA(12,120) CROSSOVER — SBER LEVERAGE TEST")
    print("  Capital: 20,000 RUB | Commission: 0.05% | Slippage: 0.1%")
    print("  Margin interest: 20% APR | Maintenance margin: 25%")
    print("=" * 80)
    
    df = load_sber()
    print(f"\n  SBER daily data: {len(df)} rows ({df['time'].iloc[0].date()} to {df['time'].iloc[-1].date()})")
    
    test_end = "2026-06-17"
    
    for period_name, start, end in [("ALL TIME (2015-2026)", "2015-01-05", test_end),
                                      ("TRAINING (2023-2025)", "2023-01-01", "2025-12-31"),
                                      ("TEST (2026)", "2026-01-01", test_end)]:
        print(f"\n{'='*80}")
        print(f"  {period_name}")
        print(f"{'='*80}")
        
        leverages = [1, 2, 3, 4, 5]
        
        results = []
        for lev in leverages:
            capital, trades, eq_df, mc = backtest(df, lev, start, end)
            m = compute_metrics(capital, trades, eq_df, mc)
            results.append((lev, m))
        
        print(f"\n  {'Lev':>5} {'Return':>8} {'Monthly':>8} {'CAGR':>8} {'Sharpe':>7} {'MaxDD':>8} {'MCalls':>8} {'Win%':>7} {'PF':>6} {'Trades':>7}")
        print(f"  {'-'*5} {'-'*8} {'-'*8} {'-'*8} {'-'*7} {'-'*8} {'-'*8} {'-'*7} {'-'*6} {'-'*7}")
        
        best_monthly = -999
        best_lev = 1
        for lev, m in results:
            mc_flag = " ⚠BLOWN" if m["margin_calls"] > 0 else ""
            print(f"  {lev:>5}x {m['return_pct']:>+7.2f}% {m['monthly_pct']:>+7.2f}% {m['cagr_pct']:>+7.2f}% {m['sharpe']:>7.3f} {m['max_dd_pct']:>7.2f}% {m['margin_calls']:>8d} {m['win_rate_pct']:>6.1f}% {m['profit_factor']:>5.2f} {m['trades']:>7d} {mc_flag}")
            if m["monthly_pct"] > best_monthly and m["margin_calls"] == 0:
                best_monthly = m["monthly_pct"]
                best_lev = lev
        
        print(f"\n  Best safe leverage: {best_lev}x → +{best_monthly:.2f}%/month")
        
        # Show some trades
        print(f"\n  Sample trades (lev=1):")
        cap, tr, eq, mc = backtest(df, 1, start, end)
        for t in tr[:5]:
            mc_tag = " ⚠MARGIN CALL" if t.get("margin_call") else ""
            print(f"    {t['entry']} → {t['exit']} | {t['type']} | PnL: {t['pnl_pct']:+.2f}%{mc_tag}")
        if len(tr) > 5:
            print(f"    ... and {len(tr)-5} more trades")

if __name__ == "__main__":
    main()
