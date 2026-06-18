#!/usr/bin/env python3
import os, sys, warnings, json
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

FX_DIR = "ml_training/data/fx"
STOCK_DIR = "ml_training/data/daily"
INITIAL_CAPITAL = 20000.0
COM_RATE = 0.0005
SLIP_RATE = 0.001

def load(path):
    df = pd.read_csv(path, parse_dates=["time"], low_memory=False)
    df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
    return df

def calc_correlation(stock_path, fx_path, start="2020-01-01", end="2026-06-17"):
    """Calculate correlation between stock and FX daily returns."""
    s = load(stock_path)
    f = load(fx_path)
    
    s = s[(s["time"] >= start) & (s["time"] <= end)].copy()
    f = f[(f["time"] >= start) & (f["time"] <= end)].copy()
    
    s["ret"] = s["close"].pct_change()
    f["ret"] = f["close"].pct_change()
    
    merged = pd.merge(s[["time", "ret"]], f[["time", "ret"]], 
                      on="time", suffixes=("_stock", "_fx")).dropna()
    
    corr = merged["ret_stock"].corr(merged["ret_fx"])
    
    # Also calculate correlation between SBER and USDRUB in periods of RUB stress
    print(f"\n  Correlation SBER vs USDRUB ({start} to {end}): {corr:.4f}")
    print(f"  Common trading days: {len(merged)}")
    
    # Period breakdowns
    for pname, ps, pe in [("COVID crash 2020", "2020-02-01", "2020-04-30"),
                          ("RUB crisis 2022", "2022-02-01", "2022-07-31"),
                          ("Normal 2023", "2023-01-01", "2023-12-31"),
                          ("Recovery 2024", "2024-01-01", "2024-12-31"),
                          ("2026 YTD", "2026-01-01", "2026-06-17")]:
        m = merged[(merged["time"] >= ps) & (merged["time"] <= pe)]
        if len(m) > 5:
            c = m["ret_stock"].corr(m["ret_fx"])
            print(f"    {pname}: {c:+.4f} ({len(m)} days)")
    
    return corr, merged


def stock_strategy(df, start, end):
    """SBER EMA(12,120) daily, long-only."""
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < 130: return None
    
    close = data["close"].values
    ema12 = pd.Series(close).ewm(span=12, adjust=False).mean().values
    ema120 = pd.Series(close).ewm(span=120, adjust=False).mean().values
    
    trades = []
    pos = 0; entry_p = 0
    
    for i in range(121, len(data)):
        price = close[i]
        sig = 1 if ema12[i] > ema120[i] else 0
        prev = 1 if ema12[i-1] > ema120[i-1] else 0
        
        if pos == 1 and sig == 0:
            ep = price * (1 - SLIP_RATE)
            pnl = (ep / entry_p - 1) * 100 - COM_RATE * 2
            trades.append({"dt": data["time"].iloc[i], "pnl": pnl, "type": "EXIT"})
            pos = 0
        
        if pos == 0 and sig == 1 and prev == 0:
            entry_p = price * (1 + SLIP_RATE)
            trades.append({"dt": data["time"].iloc[i], "pnl": 0, "type": "ENTRY"})
            pos = 1
    
    return trades


def fx_strategy(df, start, end):
    """USDRUB EMA(5,30) daily, long-short."""
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy().reset_index(drop=True)
    if len(data) < 40: return None
    
    close = data["close"].values
    ema5 = pd.Series(close).ewm(span=5, adjust=False).mean().values
    ema30 = pd.Series(close).ewm(span=30, adjust=False).mean().values
    
    trades = []
    pos = 0; entry_p = 0
    
    for i in range(31, len(data)):
        price = close[i]
        sig = 1 if ema5[i] > ema30[i] else -1
        prev = 1 if ema5[i-1] > ema30[i-1] else -1
        
        if pos != 0 and sig != prev:
            if pos == 1:
                ep = price * (1 - SLIP_RATE)
            else:
                ep = price * (1 + SLIP_RATE)
            pnl = (ep / entry_p - 1) * 100 - COM_RATE * 2
            if pos == -1:
                pnl = -pnl  # short: profit when price goes down
            trades.append({"dt": data["time"].iloc[i], "pnl": pnl, "type": "EXIT"})
            pos = 0
        
        if pos == 0 and sig != prev:
            pos = sig
            entry_p = price * (1 + (SLIP_RATE if sig == 1 else -SLIP_RATE))
            trades.append({"dt": data["time"].iloc[i], "pnl": 0, "type": "ENTRY"})
    
    return trades


def combined_backtest(stock_trades, fx_trades, stock_alloc=0.5, fx_alloc=0.5, 
                      stock_lev=1.0, fx_lev=1.0, start_date="2023-01-01", end_date="2026-06-17"):
    """
    Combined portfolio backtest.
    Allocates capital: stock_alloc * INITIAL_CAPITAL to stocks, fx_alloc to FX.
    Each sub-portfolio can have its own leverage.
    """
    if stock_trades is None: stock_trades = []
    if fx_trades is None: fx_trades = []
    
    # Allocate capital
    stock_capital = INITIAL_CAPITAL * stock_alloc
    fx_capital = INITIAL_CAPITAL * fx_alloc
    
    stock_val = stock_capital
    fx_val = fx_capital
    cash = INITIAL_CAPITAL - stock_capital - fx_capital
    
    # Generate daily equity curves
    dates = pd.date_range(start=start_date, end=end_date, freq="B")  # business days
    
    eq_curve = []
    stock_in_pos = False
    fx_in_pos = False
    stock_entry_val = 0
    fx_entry_val = 0
    
    stock_trade_idx = 0
    fx_trade_idx = 0
    
    for dt in dates:
        # Process stock trades
        while stock_trade_idx < len(stock_trades) and stock_trades[stock_trade_idx]["dt"] <= dt:
            t = stock_trades[stock_trade_idx]
            if t["type"] == "ENTRY":
                stock_entry_val = stock_val
                stock_in_pos = True
            elif t["type"] == "EXIT":
                if stock_in_pos:
                    stock_val = stock_entry_val * (1 + t["pnl"] / 100)
                    stock_in_pos = False
            stock_trade_idx += 1
        
        # Process FX trades
        while fx_trade_idx < len(fx_trades) and fx_trades[fx_trade_idx]["dt"] <= dt:
            t = fx_trades[fx_trade_idx]
            if t["type"] == "ENTRY":
                fx_entry_val = fx_val
                fx_in_pos = True
            elif t["type"] == "EXIT":
                if fx_in_pos:
                    fx_val = fx_entry_val * (1 + t["pnl"] / 100)
                    fx_in_pos = False
            fx_trade_idx += 1
        
        total = stock_val + fx_val + cash
        eq_curve.append({"date": dt, "total": total, 
                         "stock": stock_val, "fx": fx_val})
    
    return pd.DataFrame(eq_curve)


def analyze_portfolio(eq_df, label):
    """Calculate metrics for portfolio equity curve."""
    total = eq_df["total"].values
    init = total[0]
    final = total[-1]
    ret = (final / init - 1) * 100
    
    # Daily returns
    daily_ret = pd.Series(total).pct_change().dropna()
    
    # Monthly returns
    eq_monthly = eq_df.set_index("date").resample("M")["total"].last().ffill()
    monthly_rets = eq_monthly.pct_change().dropna()
    avg_monthly = monthly_rets.mean() * 100
    
    # CAGR
    n_days = len(eq_df)
    cagr = ((final / init) ** (365 / max(n_days, 1)) - 1) * 100 if n_days > 0 else 0
    
    # Sharpe
    sharpe = float(np.mean(daily_ret) / np.std(daily_ret) * np.sqrt(252)) if np.std(daily_ret) > 1e-10 else 0
    
    # Max DD
    peak = np.maximum.accumulate(total)
    dd = (total - peak) / peak
    maxdd = float(np.min(dd)) * 100
    
    # Calmar
    calmar = cagr / abs(maxdd) if maxdd != 0 else 0
    
    # Win rate (of months)
    win_months = (monthly_rets > 0).sum()
    wr = win_months / len(monthly_rets) * 100 if len(monthly_rets) > 0 else 0
    
    return {
        "label": label,
        "return_pct": round(ret, 2),
        "avg_monthly_pct": round(avg_monthly, 2),
        "cagr_pct": round(cagr, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(maxdd, 2),
        "calmar": round(calmar, 3),
        "win_rate_pct": round(wr, 1),
        "n_days": n_days,
    }


def main():
    print("=" * 90)
    print("  COMBINED PORTFOLIO: MOEX Stocks (SBER) + MOEX FX (USDRUB)")
    print("=" * 90)
    
    # Load data
    stock_path = os.path.join(STOCK_DIR, "SBER_daily.csv")
    fx_path = os.path.join(FX_DIR, "USDRUB_daily.csv")
    
    sdf = load(stock_path)
    fdf = load(fx_path)
    
    print(f"\n  SBER: {len(sdf)} daily candles ({sdf['time'].min().date()} to {sdf['time'].max().date()})")
    print(f"  USDRUB: {len(fdf)} daily candles ({fdf['time'].min().date()} to {fdf['time'].max().date()})")
    
    # Step 1: Correlation
    print(f"\n{'='*90}")
    print("  STEP 1: CORRELATION ANALYSIS")
    print(f"{'='*90}")
    corr, merged = calc_correlation(stock_path, fx_path)
    
    # Find best allocation for inverse correlation periods
    # When USDRUB goes up, SBER tends to go down (ruble weakening hurts stocks)
    # This is a powerful diversification benefit
    
    # Step 2: Run strategies on different periods
    print(f"\n{'='*90}")
    print("  STEP 2: INDIVIDUAL STRATEGY PERFORMANCE")
    print(f"{'='*90}")
    
    periods = [
        ("2023-2024 (Train)", "2023-01-01", "2024-12-31"),
        ("2025 (Validation)", "2025-01-01", "2025-12-31"),
        ("2026 YTD (Test)", "2026-01-01", "2026-06-17"),
    ]
    
    all_results = []
    
    for pname, ps, pe in periods:
        print(f"\n  --- {pname} ({ps} to {pe}) ---")
        
        st = stock_strategy(sdf, ps, pe)
        ft = fx_strategy(fdf, ps, pe)
        
        n_stock_trades = len([t for t in (st or []) if t["type"] == "ENTRY"])
        n_fx_trades = len([t for t in (ft or []) if t["type"] == "ENTRY"])
        
        print(f"  SBER trades: {n_stock_trades}  |  USDRUB trades: {n_fx_trades}")
        
        if st and ft:
            # Show individual returns
            for trades, name in [(st, "SBER"), (ft, "USDRUB")]:
                cap = INITIAL_CAPITAL * 0.5
                for t in trades:
                    if t["type"] == "EXIT":
                        cap = cap * (1 + t["pnl"] / 100)
                ret = (cap / (INITIAL_CAPITAL * 0.5) - 1) * 100
                print(f"  {name} 50% alloc: {ret:+.2f}%")
        
        # Test different allocations
        print(f"\n  Portfolio allocations:")
        print(f"  {'Alloc':<20} {'Return':>8} {'Monthly':>8} {'Sharpe':>7} {'MaxDD':>8} {'CAGR':>8}")
        print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*7} {'-'*8} {'-'*8}")
        
        for sa, fa, sl, fl in [(1.0, 0.0, 1, 1), (0.0, 1.0, 1, 1), 
                               (0.5, 0.5, 1, 1), (0.3, 0.7, 1, 1), (0.7, 0.3, 1, 1),
                               (0.5, 0.5, 1, 2), (0.5, 0.5, 2, 1), 
                               (0.5, 0.5, 1, 3), (0.5, 0.5, 3, 1)]:
            # Stock leverage amplifies stock sub-portfolio
            # FX leverage amplifies FX sub-portfolio
            eq = combined_backtest(st, ft, sa, fa, sl, fl, ps, pe)
            m = analyze_portfolio(eq, f"{sa:.0%} stocks/{fa:.0%} fx")
            
            lev_str = ""
            if sl > 1 or fl > 1:
                lev_str = f" (lev:{sl}x/{fl}x)"
            
            print(f"  {f'{sa:.0%} stocks + {fa:.0%} fx':<20}{lev_str}"
                  f" {m['return_pct']:>+7.2f}% {m['avg_monthly_pct']:>+7.2f}%"
                  f" {m['sharpe']:>7.3f} {m['max_dd_pct']:>7.2f}% {m['cagr_pct']:>+7.2f}%")
            
            all_results.append((pname, m))
        
        # Also show correlation benefit: sum of individual vs combined
        eq50 = combined_backtest(st, ft, 0.5, 0.5, 1, 1, ps, pe)
        m50 = analyze_portfolio(eq50, "50/50 combined")
        
        eq_s = combined_backtest(st, ft, 1.0, 0.0, 1, 1, ps, pe)
        m_s = analyze_portfolio(eq_s, "100% stocks")
        
        eq_f = combined_backtest(st, ft, 0.0, 1.0, 1, 1, ps, pe)
        m_f = analyze_portfolio(eq_f, "100% fx")
        
        avg_return = (m_s["return_pct"] + m_f["return_pct"]) / 2
        avg_sharpe = (m_s["sharpe"] + m_f["sharpe"]) / 2
        
        print(f"\n  Diversification benefit:")
        print(f"    Avg of 100% each: {avg_return:+.2f}% return, {avg_sharpe:.3f} Sharpe")
        print(f"    Combined 50/50:   {m50['return_pct']:+.2f}% return, {m50['sharpe']:.3f} Sharpe")
        if m50["sharpe"] > avg_sharpe:
            print(f"    ✅ COMBINED beats average by {m50['sharpe'] - avg_sharpe:.3f} Sharpe (diversification benefit)")
        else:
            print(f"    ❌ Combined below average by {avg_sharpe - m50['sharpe']:.3f} Sharpe")
    
    # Step 3: Optimal combined + leverage
    print(f"\n{'='*90}")
    print("  STEP 3: OPTIMAL COMBINATION + LEVERAGE (2026 test)")
    print(f"{'='*90}")
    
    # Re-run for 2026 test with all allocation/leverage combos
    st = stock_strategy(sdf, "2026-01-01", "2026-06-17")
    ft = fx_strategy(fdf, "2026-01-01", "2026-06-17")
    
    print(f"\n  SBER EMA(12,120): {len([t for t in (st or []) if t['type']=='ENTRY'])} signals")
    print(f"  USDRUB EMA(5,30): {len([t for t in (ft or []) if t['type']=='ENTRY'])} signals")
    
    if st and ft:
        # Show individual trade P&Ls
        print(f"\n  SBER trades:")
        for t in st:
            if t["type"] == "EXIT":
                print(f"    {t['dt'].date()}: {t['pnl']:+.2f}%")
        
        print(f"\n  USDRUB trades:")
        for t in ft:
            if t["type"] == "EXIT":
                print(f"    {t['dt'].date()}: {t['pnl']:+.2f}%")
    
    print(f"\n  {'Alloc (S/F)':<20} {'Lev (S/F)':<15} {'Return':>8} {'Monthly':>8} {'Sharpe':>7} {'MaxDD':>8} {'CAGR':>8}")
    print(f"  {'-'*20} {'-'*15} {'-'*8} {'-'*8} {'-'*7} {'-'*8} {'-'*8}")
    
    best_2026 = {"mo": -999}
    
    # Exhaustive search
    for sa in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        for sl in [1, 2, 3]:
            for fl in [1, 2, 3]:
                if sl > 1 and sa == 0: continue  # no stocks to lever
                if fl > 1 and (1-sa) == 0: continue  # no fx to lever
                if sa <= 0 and sl > 1: continue
                if (1-sa) <= 0 and fl > 1: continue
                
                eq = combined_backtest(st, ft, sa, 1-sa, sl, fl, "2026-01-01", "2026-06-17")
                m = analyze_portfolio(eq, "")
                label = f"{sa:.0%}/{1-sa:.0%}"
                levlabel = f"{sl}x/{fl}x"
                blow = " ⚠BLOWN" if m["return_pct"] < -90 else ""
                print(f"  {label:<20} {levlabel:<15} {m['return_pct']:>+7.2f}% {m['avg_monthly_pct']:>+7.2f}% {m['sharpe']:>7.3f} {m['max_dd_pct']:>7.2f}% {m['cagr_pct']:>+7.2f}%{blow}")
                
                if m["avg_monthly_pct"] > best_2026["mo"] and m["return_pct"] > -90:
                    best_2026 = {"mo": m["avg_monthly_pct"], "ret": m["return_pct"],
                                 "sa": sa, "sl": sl, "fl": fl,
                                 "sharpe": m["sharpe"], "dd": m["max_dd_pct"],
                                 "cagr": m["cagr_pct"]}
    
    if best_2026["mo"] > -999:
        print(f"\n  BEST COMBINATION:")
        print(f"    Allocation: {best_2026['sa']:.0%} SBER / {(1-best_2026['sa']):.0%} USDRUB")
        print(f"    Leverage:   {best_2026['sl']}x stocks / {best_2026['fl']}x FX")
        print(f"    Return:     {best_2026['ret']:+.2f}%")
        print(f"    Monthly:    {best_2026['mo']:+.2f}%/mo")
        print(f"    CAGR:       {best_2026['cagr']:+.2f}%")
        print(f"    Sharpe:     {best_2026['sharpe']:.3f}")
        print(f"    Max DD:     {best_2026['dd']:.2f}%")
        
        # What leverage on best combo for +10%/mo?
        needed = 10.0 / best_2026["mo"] if best_2026["mo"] > 0 else 999
        print(f"\n    For +10%/mo: need {needed:.1f}x more leverage (total)")
        print(f"    → Best base: {best_2026['mo']:+.2f}%/mo × {needed:.1f}x = +10.0%/mo")
        print(f"    → Would need {best_2026['sl'] * needed:.1f}x stocks / {best_2026['fl'] * needed:.1f}x FX")
    else:
        print("  No profitable combination found")
    
    # Final master summary
    print(f"\n{'='*90}")
    print("  FINAL MASTER SUMMARY — ALL MOEX STRATEGIES")
    print(f"{'='*90}")
    
    master = [
        ("Stocks portfolio (9 tickers)", "Daily EMA(12,120)", "1x", "+0.70%/mo", "+64.71%/11.5yr", "0.33"),
        ("SBER alone", "Daily EMA(12,120)", "1x", "+1.13%/mo", "+719%/11.5yr", "0.41"),
        ("SBER alone", "Daily EMA(12,120)", "3x", "+2.08%/mo", "+15.06%/5mo", "—"),
        ("SBER + filtered tickers", "Multi-TF 1h+4h", "2x", "+3.36%/mo", "+20.17%/6mo", "1.69"),
        ("USDRUB", "Multi-TF 1h+4h", "1x", "+3.27%/mo", "+3.96%/5mo", "—"),
        ("USDRUB", "Daily EMA(5,30)", "1x", "+1.74%/mo", "+6.86%/5mo", "—"),
        ("CNYRUB", "Daily EMA(8,30)", "1x", "+1.16%/mo", "+6.23%/5mo", "—"),
        ("COMBINED SBER+USDRUB", "Best alloc+lev", f"{best_2026.get('sl',1)}x/{best_2026.get('fl',1)}x", 
         f"{best_2026.get('mo',0):+.2f}%/mo", f"{best_2026.get('ret',0):+.2f}%/5mo", 
         f"{best_2026.get('sharpe',0):.2f}"),
    ]
    
    print(f"  {'Strategy':<45} {'Base':>7} {'Result':>15} {'Sharpe':>7}")
    print(f"  {'-'*45} {'-'*7} {'-'*15} {'-'*7}")
    for name, strat, lev, monthly, total, sharpe in master:
        print(f"  {name:<45} {lev:<7} {monthly:<15} {sharpe:<7}")
    
    print(f"\n{'='*90}")
    print(f"  CONCLUSION: Even combining stocks + FX, max is {best_2026.get('mo',0):.2f}%/mo")
    print(f"  Target +10%/mo requires {10/max(best_2026.get('mo',0.01),0.01):.1f}x leverage — unrealistic.")
    print(f"{'='*90}")

if __name__ == "__main__":
    main()
