#!/usr/bin/env python3
"""
Leverage Test: Multi-TF EMA(12,120) on MOEX data (SBER)
Tests leverage levels 1x-5x with margin calls and interest.
"""
import os, sys, numpy as np, pandas as pd
import warnings
warnings.filterwarnings("ignore")

# === CONFIG ===
TRAIN_PATH = "ml_training/data/raw/moex_10min_2023_2025.parquet"
TEST_PATH  = "ml_training/data/raw/moex_10min_2026.parquet"
SYMBOL = "SBER"
INIT_CAP = 20000.0
COMM = 0.0005
SLIP = 0.001
INT_APR = 0.20
MAINT_MARG = 0.25
FAST = 12
SLOW = 120
LEVS = [1, 2, 3, 4, 5]


def aggregate(df_10min, rule):
    df = df_10min.sort_values("time").set_index("time")
    resampled = df.resample(rule, closed="left", label="left")
    agg = pd.DataFrame()
    agg["open"] = resampled["open"].first()
    agg["high"] = resampled["high"].max()
    agg["low"] = resampled["low"].min()
    agg["close"] = resampled["close"].last()
    agg["volume"] = resampled["volume"].sum()
    agg = agg.dropna(subset=["open"]).reset_index()
    return agg


def compute_metrics(eq_series, trades, margin_calls):
    eq = eq_series.values.astype(float)
    if len(eq) < 2 or eq[0] <= 0:
        return {
            "total_return": 0.0, "avg_monthly": 0.0, "cagr": 0.0,
            "sharpe": 0.0, "max_dd": 0.0, "margin_calls": margin_calls,
            "win_rate": 0.0, "profit_factor": 0.0, "n_trades": len(trades),
            "risk_of_ruin": False,
        }

    total_ret = (eq[-1] / eq[0] - 1) * 100
    n_trades = len(trades)
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    win_rate = len(wins) / n_trades * 100 if n_trades > 0 else 0.0
    gross_profit = sum(t["pnl"] for t in wins) if wins else 0.0
    gross_loss = abs(sum(t["pnl"] for t in losses)) if losses else 0.0
    pf = gross_profit / gross_loss if gross_loss > 1e-10 else (gross_profit if gross_profit > 0 else 0.0)

    daily_r = pd.Series(eq).pct_change().dropna()
    daily_r = daily_r[np.abs(daily_r) < 10.0]
    sharpe = float(np.sqrt(252) * daily_r.mean() / daily_r.std()) if daily_r.std() > 1e-10 else 0.0

    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak
    max_dd = float(np.min(dd)) * 100

    years = (eq_series.index[-1] - eq_series.index[0]).days / 365.25 if len(eq_series.index) > 1 else 1.0
    cagr = ((eq[-1] / eq[0]) ** (1 / years) - 1) * 100 if years > 0 else 0.0

    eq_s = pd.Series(eq, index=pd.to_datetime(eq_series.index))
    monthly_rets = eq_s.resample("M").last().ffill().pct_change().dropna().values * 100
    avg_monthly = float(np.mean(monthly_rets)) if len(monthly_rets) > 0 else 0.0

    return {
        "total_return": total_ret, "avg_monthly": avg_monthly, "cagr": cagr,
        "sharpe": sharpe, "max_dd": max_dd, "margin_calls": margin_calls,
        "win_rate": win_rate, "profit_factor": pf, "n_trades": n_trades,
        "risk_of_ruin": max_dd < -99,
    }


def run_backtest(df_10min, leverage, capital):
    df_1h = aggregate(df_10min, "1h")
    df_4h = aggregate(df_10min, "4h")

    if len(df_1h) < 10 or len(df_4h) < 5:
        dummy_idx = pd.date_range(end="2023-01-05", periods=5, freq="D")
        return capital, [], 0, pd.Series([capital] * 5, index=dummy_idx)

    df_1h["ema12"] = df_1h["close"].ewm(span=FAST, adjust=False).mean()
    df_1h["ema120"] = df_1h["close"].ewm(span=SLOW, adjust=False).mean()
    df_4h["ema12"] = df_4h["close"].ewm(span=FAST, adjust=False).mean()
    df_4h["ema120"] = df_4h["close"].ewm(span=SLOW, adjust=False).mean()

    start_idx = max(FAST, SLOW)
    if len(df_1h) > start_idx:
        df_1h = df_1h.iloc[start_idx:].reset_index(drop=True)
    if len(df_4h) > start_idx:
        df_4h = df_4h.iloc[start_idx:].reset_index(drop=True)

    df_1h["_4h_bucket"] = df_1h["time"].dt.floor("4h")
    df_1h["_4h_prev"] = df_1h["_4h_bucket"] - pd.Timedelta("4h")

    df_4h_merge = df_4h[["time", "ema12", "ema120"]].rename(
        columns={"time": "_4h_prev", "ema12": "ema12_4h", "ema120": "ema120_4h"}
    )
    df = df_1h.merge(df_4h_merge, on="_4h_prev", how="left")
    df = df.dropna(subset=["ema12_4h", "ema120_4h"]).reset_index(drop=True)

    if len(df) < 10:
        dummy_idx = pd.date_range(end="2023-01-05", periods=5, freq="D")
        return capital, [], 0, pd.Series([capital] * 5, index=dummy_idx)

    closes = df["close"].values
    times = df["time"].values
    ema12_1h = df["ema12"].values
    ema120_1h = df["ema120"].values
    ema12_4h = df["ema12_4h"].values
    ema120_4h = df["ema120_4h"].values
    n = len(df)

    in_pos = False
    entry_price = 0.0
    entry_capital = capital
    shares = 0.0
    loan = 0.0
    entry_idx = 0
    trades = []
    margin_calls = 0
    bankrupt = False
    daily_equity = {}
    prev_date = None

    for i in range(n):
        t = pd.Timestamp(times[i])
        date = t.date()
        cp = closes[i]

        is_last_of_day = (i == n - 1) or (pd.Timestamp(times[i + 1]).date() != date)

        if bankrupt:
            if is_last_of_day:
                daily_equity[date] = 0.0
            continue

        sig1 = ema12_1h[i] > ema120_1h[i]
        sig4 = ema12_4h[i] > ema120_4h[i]
        both_up = sig1 and sig4
        both_dn = (not sig1) and (not sig4)
        diverge = sig1 != sig4

        if not in_pos:
            if both_up:
                in_pos = True
                entry_capital = capital
                entry_idx = i
                entry_price = cp
                loan = capital * (leverage - 1)
                total_inv = capital * leverage
                entry_adj = cp * (1 + SLIP)
                comm_cost = total_inv * COMM
                shares = (total_inv - comm_cost) / entry_adj
                prev_date = date
        else:
            if both_dn or diverge:
                exit_adj = cp * (1 - SLIP)
                proceeds = shares * exit_adj
                exit_comm = proceeds * COMM
                capital = max(0.0, proceeds - exit_comm - loan)
                pnl = capital - entry_capital
                pnl_pct = (capital / entry_capital - 1) * 100 if entry_capital > 0 else 0.0
                trades.append({
                    "entry_date": str(pd.Timestamp(times[entry_idx]).date()),
                    "exit_date": str(date), "entry_price": entry_price,
                    "exit_price": cp, "pnl": pnl, "pnl_pct": pnl_pct,
                    "margin_call": False, "bars_held": i - entry_idx,
                })
                in_pos = False; shares = 0.0; loan = 0.0
                if capital <= 0:
                    bankrupt = True

        if in_pos and leverage > 1:
            pos_val = shares * cp
            equity = pos_val - loan
            if equity < MAINT_MARG * pos_val:
                exit_adj = cp * (1 - SLIP)
                proceeds = shares * exit_adj
                exit_comm = proceeds * COMM
                capital = max(0.0, proceeds - exit_comm - loan)
                pnl = capital - entry_capital
                pnl_pct = (capital / entry_capital - 1) * 100 if entry_capital > 0 else 0.0
                trades.append({
                    "entry_date": str(pd.Timestamp(times[entry_idx]).date()),
                    "exit_date": str(date), "entry_price": entry_price,
                    "exit_price": cp, "pnl": pnl, "pnl_pct": pnl_pct,
                    "margin_call": True, "bars_held": i - entry_idx,
                })
                margin_calls += 1
                in_pos = False; shares = 0.0; loan = 0.0
                bankrupt = True
                if is_last_of_day:
                    daily_equity[date] = max(0.0, capital)
                continue

        if is_last_of_day:
            if in_pos and leverage > 1:
                daily_int = loan * INT_APR / 365
                loan += daily_int
                pos_val = shares * cp
                equity = pos_val - loan
                if equity < MAINT_MARG * pos_val:
                    exit_adj = cp * (1 - SLIP)
                    proceeds = shares * exit_adj
                    exit_comm = proceeds * COMM
                    capital = max(0.0, proceeds - exit_comm - loan)
                    pnl = capital - entry_capital
                    pnl_pct = (capital / entry_capital - 1) * 100 if entry_capital > 0 else 0.0
                    trades.append({
                        "entry_date": str(pd.Timestamp(times[entry_idx]).date()),
                        "exit_date": str(date), "entry_price": entry_price,
                        "exit_price": cp, "pnl": pnl, "pnl_pct": pnl_pct,
                        "margin_call": True, "bars_held": i - entry_idx,
                    })
                    margin_calls += 1
                    in_pos = False; shares = 0.0; loan = 0.0
                    bankrupt = True
                    daily_equity[date] = max(0.0, capital)
                    continue

            if in_pos:
                daily_equity[date] = shares * cp - loan
            else:
                daily_equity[date] = capital

        prev_date = date

    if in_pos and not bankrupt:
        i = n - 1
        cp = closes[-1]
        exit_adj = cp * (1 - SLIP)
        proceeds = shares * exit_adj
        exit_comm = proceeds * COMM
        capital = max(0.0, proceeds - exit_comm - loan)
        pnl = capital - entry_capital
        pnl_pct = (capital / entry_capital - 1) * 100 if entry_capital > 0 else 0.0
        trades.append({
            "entry_date": str(pd.Timestamp(times[entry_idx]).date()),
            "exit_date": str(pd.Timestamp(times[-1]).date()),
            "entry_price": entry_price, "exit_price": cp,
            "pnl": pnl, "pnl_pct": pnl_pct, "margin_call": False,
            "bars_held": n - 1 - entry_idx,
        })
        if daily_equity:
            last_date = list(daily_equity.keys())[-1]
            daily_equity[last_date] = capital

    if not daily_equity and len(times) > 0:
        daily_equity[pd.Timestamp(times[0]).date()] = capital

    dates_sorted = sorted(daily_equity.keys())
    eq_series = pd.Series(
        [daily_equity[d] for d in dates_sorted],
        index=pd.to_datetime(dates_sorted)
    )
    if len(eq_series) > 0 and abs(eq_series.iloc[0] - INIT_CAP) > 1:
        first_date = pd.Timestamp(dates_sorted[0])
        eq_series.loc[first_date - pd.Timedelta(days=1)] = INIT_CAP
        eq_series = eq_series.sort_index()

    return capital, trades, margin_calls, eq_series


# ===== MAIN =====
print("=" * 80)
print("  LEVERAGE TEST — Multi-TF EMA(12,120) on SBER (hourly data)")
print("=" * 80)

print("\nLoading data...")
df_train_all = pd.read_parquet(TRAIN_PATH)
df_train = df_train_all[df_train_all["symbol"] == SYMBOL].copy()
print(f"  Training: {df_train['time'].min().date()} to {df_train['time'].max().date()}  "
      f"({len(df_train)} rows, {df_train['time'].nunique()} timestamps)")

df_test_all = pd.read_parquet(TEST_PATH)
df_test = df_test_all[df_test_all["symbol"] == SYMBOL].copy()
print(f"  Test:     {df_test['time'].min().date()} to {df_test['time'].max().date()}  "
      f"({len(df_test)} rows, {df_test['time'].nunique()} timestamps)")

all_results = {}
for period_name, df_data in [("TRAINING (2023-2025)", df_train), ("TEST (2026)", df_test)]:
    print(f"\n  Running {period_name}...")
    period_results = []
    for lev in LEVS:
        fc, trades, mc, eq_s = run_backtest(df_data, lev, INIT_CAP)
        met = compute_metrics(eq_s, trades, mc)
        period_results.append((lev, met, trades, eq_s))
        print(f"    Lev {lev}x: return={met['total_return']:.2f}%, "
              f"trades={met['n_trades']}, marginCalls={mc}")
    all_results[period_name] = period_results

# ── Output tables ──
HEADER = (
    f"  {'Lev':>4} | {'Return':>9} | {'Monthly':>9} | {'CAGR':>7} | "
    f"{'Sharpe':>7} | {'MaxDD':>7} | {'MargCalls':>9} | {'Win%':>6} | "
    f"{'PF':>6} | {'Trades':>6}"
)
SEP = (
    f"  {'-'*4}+{'-'*10}+{'-'*10}+{'-'*8}+{'-'*8}+{'-'*8}+"
    f"{'-'*10}+{'-'*7}+{'-'*7}+{'-'*7}"
)

for period_name in ["TRAINING (2023-2025)", "TEST (2026)"]:
    print(f"\n{'=' * 80}")
    print(f"  {period_name}")
    print(f"{'=' * 80}")
    print(HEADER)
    print(SEP)
    for lev, met, _, _ in all_results[period_name]:
        print(
            f"  {lev:>4}x | {met['total_return']:>+8.2f}% | "
            f"{met['avg_monthly']:>+8.2f}% | {met['cagr']:>6.2f}% | "
            f"{met['sharpe']:>6.3f} | {met['max_dd']:>6.2f}% | "
            f"{met['margin_calls']:>9} | {met['win_rate']:>5.1f}% | "
            f"{met['profit_factor']:>5.2f} | {met['n_trades']:>5}"
        )

    # Best & Kelly
    valid = [(l, m) for l, m, _, _ in all_results[period_name] if m["margin_calls"] == 0]
    print(f"\n  BEST LEVERAGE (no margin call wipeout):")
    if valid:
        best_lev, best_met = max(valid, key=lambda x: x[1]["avg_monthly"])
        print(f"    {best_lev}x leverage → +{best_met['avg_monthly']:.2f}%/month, "
              f"+{best_met['total_return']:.2f}% total")
        w = best_met["win_rate"] / 100
        pf = best_met["profit_factor"]
        if pf > 0:
            kelly = w - (1 - w) / pf
            print(f"    Kelly-optimal leverage: {kelly:.2f}x")
            if best_lev > kelly:
                print(f"    ⚠ Best ({best_lev}x) exceeds Kelly ({kelly:.2f}x) — elevated ruin risk!")
        else:
            print(f"    Kelly-optimal leverage: N/A (profit factor = 0)")
    else:
        all_with_data = [(l, m) for l, m, _, _ in all_results[period_name]]
        if all_with_data:
            best_lev, best_met = max(all_with_data, key=lambda x: x[1]["avg_monthly"])
            print(f"    All levels had margin calls! Best surviving: {best_lev}x "
                  f"({best_met['avg_monthly']:.2f}%/month)")
        else:
            print(f"    No data available")

print(f"\n{'='*80}")
print("  DONE")
print(f"{'='*80}")
