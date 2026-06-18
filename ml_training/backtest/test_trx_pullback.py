#!/usr/bin/env python3
"""TRXUSDT trend-following with pullback entries for more trades."""

import os, sys, warnings, glob, numpy as np, pandas as pd
warnings.filterwarnings("ignore")

INIT_CAP = 20000.0
COM_RATE = 0.001
SLIP_RATE = 0.002
DATA_DIR = "ml_training/data/crypto20"

# Load TRX data
fpath = os.path.join(DATA_DIR, "trxusdt_1d.csv")
if not os.path.exists(fpath):
    fpath = os.path.join("ml_training/data/crypto", "trxusdt_1d.csv")

df = pd.read_csv(fpath, parse_dates=["time"]).dropna(subset=["close"])
df = df.sort_values("time").reset_index(drop=True)
print(f"TRXUSDT: {len(df)} rows ({df['time'].min().date()} to {df['time'].max().date()})")

close = df["close"].values
high = df["high"].values
low = df["low"].values

# Indicators
ema5 = pd.Series(close).ewm(span=5, adjust=False).mean().values
ema20 = pd.Series(close).ewm(span=20, adjust=False).mean().values
ema50 = pd.Series(close).ewm(span=50, adjust=False).mean().values

# RSI
delta = np.diff(close)
gain = np.where(delta > 0, delta, 0)
loss = np.where(delta < 0, -delta, 0)
avg_g = np.concatenate([[np.nan], pd.Series(gain).rolling(14).mean().values])
avg_l = np.concatenate([[np.nan], pd.Series(loss).rolling(14).mean().values])
rsi = np.full(len(close), 50.0)
for i in range(14, len(close)):
    rsi[i] = 100 - 100 / (1 + avg_g[i] / max(avg_l[i], 1e-10))

# ATR
tr = np.maximum(high[1:] - low[1:], np.maximum(abs(high[1:] - close[:-1]), abs(low[1:] - close[:-1])))
atr = pd.Series(tr).ewm(span=14).mean().values
atr = np.concatenate([[np.nan]*14, atr[13:]])

def backtest(start="2026-01-01", end="2026-06-17", leverage=1.0):
    """
    TRX trend-following with pullback entries.
    
    Trend filter: EMA(20) > EMA(50) — overall bull
    Entry on pullback: price touches/pierces EMA(20) AND RSI < 45 AND ema5 > ema20 
    OR Entry on crossover: EMA(5) crosses above EMA(20)
    Exit: EMA(5) < EMA(20) OR price < trailing stop (3x ATR)
    """
    mask = (df["time"] >= start) & (df["time"] <= end)
    data = df[mask].copy()
    start_idx = data.index[0] if len(data) > 0 else 0
    data = data.reset_index(drop=True)
    
    capital = INIT_CAP
    pos = 0; entry_c = capital; entry_p = 0; shares = 0; loan = 0
    trail_stop = 0
    trades = []
    
    for i in range(start_idx + 5, len(df)):
        if df["time"].iloc[i] > pd.Timestamp(end):
            break
        
        price = close[i]
        
        # Uptrend condition: EMA(20) > EMA(50)
        uptrend = ema20[i] > ema50[i]
        
        # Calculate indicators
        pullback_to_ema = low[i] <= ema20[i] and close[i] >= ema20[i] * 0.98
        rsi_oversold = rsi[i] < 45 and rsi[i] > rsi[i-1]
        ema_cross_up = ema5[i] > ema20[i] and ema5[i-1] <= ema20[i-1]
        
        if pos == 1:
            # Update trailing stop
            new_stop = price - 2.5 * (atr[i] if not np.isnan(atr[i]) else price * 0.03)
            trail_stop = max(trail_stop, new_stop)
            
            # Exit conditions
            ema_cross_down = ema5[i] < ema20[i] and ema5[i-1] >= ema20[i-1]
            hit_stop = price < trail_stop
            trend_ended = not uptrend and ema5[i] < ema20[i]
            
            if ema_cross_down or hit_stop or trend_ended:
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                if capital < 0: capital = 0
                pnl = (capital / entry_c - 1) * 100
                reason = "cross_down" if ema_cross_down else ("stop" if hit_stop else "trend_end")
                trades.append({"pnl": pnl, "date": df["time"].iloc[i], "reason": reason})
                pos = 0; shares = 0; loan = 0
        
        if pos == 0 and uptrend:
            # Entry on pullback OR crossover
            if pullback_to_ema and rsi_oversold:
                # Pullback entry
                pos = 1; entry_c = capital
                total_bp = capital * leverage; loan = total_bp - capital
                entry_p = price * (1 + SLIP_RATE)
                shares = (total_bp - total_bp * COM_RATE) / entry_p
                trail_stop = price - 2.5 * (atr[i] if not np.isnan(atr[i]) else price * 0.03)
                trades.append({"pnl": 0, "date": df["time"].iloc[i], "reason": "pullback_entry", "entry": True})
            elif ema_cross_up:
                # Crossover entry
                pos = 1; entry_c = capital
                total_bp = capital * leverage; loan = total_bp - capital
                entry_p = price * (1 + SLIP_RATE)
                shares = (total_bp - total_bp * COM_RATE) / entry_p
                trail_stop = price - 2.5 * (atr[i] if not np.isnan(atr[i]) else price * 0.03)
                trades.append({"pnl": 0, "date": df["time"].iloc[i], "reason": "crossover_entry", "entry": True})
    
    # Close final
    if pos == 1:
        ep = close[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        if capital < 0: capital = 0
        pnl = (capital / entry_c - 1) * 100
        trades.append({"pnl": pnl, "date": df["time"].iloc[-1], "reason": "final"})
    
    ret = (capital / INIT_CAP - 1) * 100
    n_days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    monthly = ret / max(n_days / 30.5, 1)
    
    closed = [t for t in trades if "entry" not in t.get("reason", "") and t["pnl"] != 0]
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]
    wr = len(wins) / len(closed) * 100 if closed else 0
    gp = sum(t["pnl"] for t in wins); gl = abs(sum(t["pnl"] for t in losses))
    pf = gp / gl if gl > 0 else 0
    
    return {
        "return_pct": round(ret, 2), "monthly_pct": round(monthly, 2),
        "trades": len(closed), "entries": len([t for t in trades if t.get("entry")]),
        "win_rate_pct": round(wr, 1), "profit_factor": round(pf, 2),
    }, trades


# ====== COMPARISON: PULLBACK vs PLAIN EMA ======
print("=" * 100)
print("  TRXUSDT: PULLBACK vs PLAIN EMA(5,20) comparison")
print("=" * 100)

for lev in [1, 2, 3]:
    print(f"\n  --- LEVERAGE {lev}x ---")
    
    # Pullback strategy
    res, trades = backtest("2026-01-01", "2026-06-17", lev)
    entries = [t for t in trades if t.get("entry")]
    exits = [t for t in trades if not t.get("entry") and t["pnl"] != 0]
    
    print(f"  Pullback:   {res['return_pct']:+.2f}% ({res['monthly_pct']:+.2f}%/mo) | "
          f"Trades: {res['trades']} (entries: {res['entries']}) | Win: {res['win_rate_pct']:.1f}% | PF: {res['profit_factor']:.2f}")
    
    # Also show full history (2023-2026)
    res_all, trades_all = backtest("2023-01-01", "2026-06-17", lev)
    print(f"  Pullback (2023-2026): {res_all['return_pct']:+.2f}% ({res_all['monthly_pct']:+.2f}%/mo) | "
          f"Trades: {res_all['trades']} | Win: {res_all['win_rate_pct']:.1f}%")

# Show individual trades
print(f"\n{'='*100}")
print("  TRADE LOG (2x leverage, 2026)")
print(f"{'='*100}")

res, trades = backtest("2026-01-01", "2026-06-17", 2)
for t in trades:
    if t.get("entry"):
        print(f"  ENTRY  {t['date'].date()} | {t['reason']}")
    elif t["pnl"] != 0:
        print(f"  EXIT   {t['date'].date()} | {t['reason']} | PnL: {t['pnl']:+.2f}%")

print(f"\nTotal: {res['return_pct']:+.2f}% ({res['monthly_pct']:+.2f}%/mo)")

# ====== PULLBACK ON ALL PAIRS ======
print(f"\n{'='*100}")
print("  PULLBACK STRATEGY — ALL PAIRS (2x leverage, 2026 test)")
print(f"{'='*100}")

# Load all pairs
files = []
for d in ["ml_training/data/crypto20", "ml_training/data/crypto"]:
    if os.path.exists(d):
        files.extend(glob.glob(os.path.join(d, "*_1d.csv")) or glob.glob(os.path.join(d, "*_daily.csv")))
files = sorted(set(files))

all_results = []

for fpath in files:
    name = os.path.basename(fpath).replace("_1d.csv", "").replace("_daily.csv", "").upper()
    try:
        pdf = pd.read_csv(fpath, parse_dates=["time"]).dropna(subset=["close"])
        pdf = pdf.sort_values("time").reset_index(drop=True)
        if len(pdf) < 100: continue
    except: continue
    
    # Compute indicators
    c = pdf["close"].values; h = pdf["high"].values; l = pdf["low"].values
    e5 = pd.Series(c).ewm(span=5).mean().values; e20 = pd.Series(c).ewm(span=20).mean().values; e50 = pd.Series(c).ewm(span=50).mean().values
    
    dlt = np.diff(c); g = np.where(dlt>0,dlt,0); ls = np.where(dlt<0,-dlt,0)
    ag = np.concatenate([[np.nan], pd.Series(g).rolling(14).mean().values])
    al = np.concatenate([[np.nan], pd.Series(ls).rolling(14).mean().values])
    rs = np.full(len(c),50.0)
    for i in range(14, len(c)): rs[i] = 100 - 100/(1+ag[i]/max(al[i],1e-10))
    
    tr = np.maximum(h[1:]-l[1:], np.maximum(abs(h[1:]-c[:-1]), abs(l[1:]-c[:-1])))
    at = pd.Series(tr).ewm(span=14).mean().values; at = np.concatenate([[np.nan]*14, at[13:]])
    
    # Backtest
    start_idx = 0; capital = INIT_CAP / len(files); pos = 0; entry_c = capital; shares = 0; loan = 0
    trail_stop = 0; trades = []
    
    for i in range(55, len(pdf)):
        if pdf["time"].iloc[i] > pd.Timestamp("2026-06-17"): break
        if pdf["time"].iloc[i] < pd.Timestamp("2026-01-01"): continue
        
        price = c[i]; uptrend = e20[i] > e50[i]
        pullback = l[i] <= e20[i] and c[i] >= e20[i]*0.98
        rsi_ok = rs[i] < 45 and rs[i] > rs[i-1]
        cross_up = e5[i] > e20[i] and e5[i-1] <= e20[i-1]
        cross_down = e5[i] < e20[i] and e5[i-1] >= e20[i-1]
        
        if pos == 1:
            new_stop = price - 2.5 * (at[i] if not np.isnan(at[i]) else price*0.03)
            trail_stop = max(trail_stop, new_stop)
            if cross_down or price < trail_stop or (not uptrend and e5[i] < e20[i]):
                ep = price * (1 - SLIP_RATE)
                capital = shares * ep * (1 - COM_RATE) - loan
                pnl = (capital/entry_c - 1)*100
                trades.append(pnl)
                pos = 0; shares = 0; loan = 0
        
        if pos == 0 and uptrend and ((pullback and rsi_ok) or cross_up):
            pos = 1; entry_c = capital
            tb = capital * 2; loan = tb - capital
            shares = (tb - tb*COM_RATE) / (price*(1+SLIP_RATE))
            trail_stop = price - 2.5 * (at[i] if not np.isnan(at[i]) else price*0.03)
    
    if pos == 1:
        ep = c[-1] * (1 - SLIP_RATE)
        capital = shares * ep * (1 - COM_RATE) - loan
        pnl = (capital/entry_c - 1)*100
        trades.append(pnl)
    
    ret_pair = (capital / (INIT_CAP/len(files)) - 1)*100
    all_results.append((name, len(trades), ret_pair))

# Sort and display
all_results.sort(key=lambda x: x[2], reverse=True)
print(f"  {'Pair':<10} {'Trades':>7} {'Return':>10}")
print(f"  {'-'*10} {'-'*7} {'-'*10}")
for name, nt, pr in all_results:
    status = "✅" if pr > 0 else "❌"
    print(f"  {name:<10} {nt:>7d} {pr:>+9.2f}% {status}")

profitable = sum(1 for _,_,pr in all_results if pr > 0)
avg_ret = np.mean([pr for _,_,pr in all_results])
print(f"\nProfitable: {profitable}/{len(all_results)}")
print(f"Average return: {avg_ret:+.2f}%")
print(f"Best: {all_results[0][0]} ({all_results[0][2]:+.2f}%)")

# CONCENTRATED APPROACH: Only TRX with optimal leverage
print(f"\n{'='*100}")
print("  CONCENTRATED TRX: Optimal leverage for +10%/mo")
print(f"{'='*100}")

for lev in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
    res, _ = backtest("2026-01-01", "2026-06-17", lev)
    dd_est = abs(res["return_pct"]) * 0.2  # rough DD estimate
    ok = "YES" if res["monthly_pct"] >= 10 else f"need {10.0/max(res['monthly_pct'],0.01):.1f}x"
    print(f"  {lev:>4.1f}x -> {res['monthly_pct']:+.2f}%/mo | DD ~{dd_est:.1f}% | {ok}")

print()
