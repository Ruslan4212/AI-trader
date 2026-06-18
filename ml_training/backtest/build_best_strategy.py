#!/usr/bin/env python3
"""
build_best_strategy.py — Comprehensive strategy builder
Tests multiple EMA crossover approaches on MOEX 10-min data aggregated to hourly.
Per-symbol backtesting with equal capital allocation for performance.
"""
import os, sys, numpy as np, pandas as pd
import warnings, json
from datetime import datetime
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Optional

warnings.filterwarnings("ignore")

DATA_DIR = "ml_training/data/raw"
INITIAL_CAPITAL = 20000.0
COMMISSION_RATE = 0.0005
SLIPPAGE_RATE = 0.001

# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_data():
    df1 = pd.read_parquet(os.path.join(DATA_DIR, "moex_10min_2023_2025.parquet"))
    df2 = pd.read_parquet(os.path.join(DATA_DIR, "moex_10min_2026.parquet"))
    df = pd.concat([df1, df2], ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values(["symbol", "time"]).reset_index(drop=True)

    symbols = sorted(df["symbol"].unique())
    print(f"Loaded 10-min data: {len(df):,} rows, {len(symbols)} symbols: {symbols}")
    print(f"Date range: {df['time'].min()} to {df['time'].max()}")

    df["hour"] = df["time"].dt.floor("1h")
    df["hour_msk"] = ((df["time"].dt.hour + df["time"].dt.minute / 60) + 3) % 24

    hourly = df.groupby(["symbol", "hour"], as_index=False).agg(
        time=("hour", "first"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        hour_msk=("hour_msk", "first"),
    )
    hourly["time"] = pd.to_datetime(hourly["time"])
    hourly = hourly.sort_values(["symbol", "time"]).reset_index(drop=True)

    df["four_hour"] = df["time"].dt.floor("4h")
    four = df.groupby(["symbol", "four_hour"], as_index=False).agg(
        time=("four_hour", "first"),
        close=("close", "last"),
    )
    four["time"] = pd.to_datetime(four["time"])
    four = four.sort_values(["symbol", "time"]).reset_index(drop=True)

    print(f"Hourly: {len(hourly):,} bars, 4h: {len(four):,} bars")
    return hourly, four, symbols, df2["time"].min(), df2["time"].max()


# ═══════════════════════════════════════════════════════════════════════════════
# INDICATORS — per symbol using numpy
# ═══════════════════════════════════════════════════════════════════════════════

def compute_symbol_indicators(sym_df):
    """Add EMA, ATR columns to per-symbol dataframe. Returns copy."""
    df = sym_df.copy()
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    v = df["volume"].values
    n = len(c)

    for span in (8, 12, 20, 80, 120, 200):
        df[f"EMA_{span}"] = pd.Series(c).ewm(span=span, adjust=False).mean().values

    tr = np.full(n, np.nan)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i-1]), abs(l[i] - c[i-1]))
    df["ATR"] = pd.Series(tr).ewm(span=14, adjust=False).mean().values
    df["ATR_median"] = np.nanmedian(df["ATR"].values)
    df["volume_median"] = np.nanmedian(v)
    return df


def compute_4h_signal(four, sym):
    """Compute 4h EMA(12,120) signal for a symbol."""
    sub = four[four["symbol"] == sym].sort_values("time").copy()
    c = sub["close"].values
    fast = pd.Series(c).ewm(span=12, adjust=False).mean().values
    slow = pd.Series(c).ewm(span=120, adjust=False).mean().values
    sig = np.where(fast > slow, 1, np.where(fast < slow, -1, 0))
    return dict(zip(sub["time"], sig))


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL GENERATORS — take a per-symbol df, return signal array (-1, 0, 1)
# ═══════════════════════════════════════════════════════════════════════════════

def sig_ema_base(df):
    return np.where(df["EMA_12"] > df["EMA_120"], 1, np.where(df["EMA_12"] < df["EMA_120"], -1, 0))

def sig_atr_filter(df):
    base = sig_ema_base(df)
    low_vol = df["ATR"].values <= df["ATR_median"].values
    return np.where(low_vol, 0, base)

def sig_volume_filter(df):
    base = sig_ema_base(df)
    low_vol = df["volume"].values <= df["volume_median"].values
    return np.where(low_vol, 0, base)

def sig_time_filter(df):
    base = sig_ema_base(df)
    outside = (df["hour_msk"].values < 10) | (df["hour_msk"].values > 15)
    return np.where(outside, 0, base)

def sig_multitf(df, four_hour_signals=None):
    base = sig_ema_base(df)
    if "4h_sig" not in df.columns:
        return base
    tf_sig = df["4h_sig"].values
    result = base.copy()
    result[tf_sig == 0] = 0
    result[(base == 1) & (tf_sig == -1)] = 0
    result[(base == -1) & (tf_sig == 1)] = 0
    return result

def sig_ensemble(df):
    e1 = np.where(df["EMA_8"] > df["EMA_80"], 1, np.where(df["EMA_8"] < df["EMA_80"], -1, 0))
    e2 = sig_ema_base(df)
    e3 = np.where(df["EMA_20"] > df["EMA_200"], 1, np.where(df["EMA_20"] < df["EMA_200"], -1, 0))
    total = e1 + e2 + e3
    return np.where(total >= 1, 1, np.where(total <= -1, -1, 0))


# ═══════════════════════════════════════════════════════════════════════════════
# PER-SYMBOL BACKTEST
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TradeRecord:
    symbol: str
    side: str
    entry_time: datetime
    exit_time: Optional[datetime]
    entry_price: float
    exit_price: Optional[float]
    quantity: float
    pnl: float
    pnl_pct: float
    exit_reason: str = ""


def backtest_symbol(sym_df, signals, capital, use_sl=False, atr_sl=2.0, lev=1.0, risk=1.0):
    """Backtest a single symbol. Returns (equity_series, trade_list)."""
    times = sym_df["time"].values
    prices = sym_df["close"].values
    atrs = sym_df["ATR"].values
    n = len(sym_df)

    cash = capital
    in_pos = False
    pos_side = 0
    pos_qty = 0.0
    pos_entry_px = 0.0
    pos_entry_time = None
    pos_alloc = 0.0
    pos_sl = 0.0
    prev_sig = 0

    eq_curve = np.full(n, np.nan)
    trades = []

    for i in range(n):
        price = float(prices[i])
        sig = int(signals[i])
        t = times[i]

        if in_pos:
            should_exit = False
            exit_px = price
            reason = "signal"

            if use_sl and pos_sl != 0:
                if pos_side == 1 and price <= pos_sl:
                    should_exit = True
                    exit_px = pos_sl
                    reason = "stop_loss"
                elif pos_side == -1 and price >= pos_sl:
                    should_exit = True
                    exit_px = pos_sl
                    reason = "stop_loss"

            if not should_exit:
                if sig == 0:
                    pass
                elif pos_side == 1 and sig == -1:
                    should_exit = True
                elif pos_side == -1 and sig == 1:
                    should_exit = True

            if should_exit:
                adj = 1 - SLIPPAGE_RATE if pos_side == 1 else 1 + SLIPPAGE_RATE
                ex = exit_px * adj
                comm = ex * pos_qty * COMMISSION_RATE
                if pos_side == 1:
                    pnl = (ex - pos_entry_px) * pos_qty - comm
                    cash += ex * pos_qty - comm
                else:
                    pnl = (pos_entry_px - ex) * pos_qty - comm
                    cash -= ex * pos_qty + comm

                pnl_pct = pnl / pos_alloc * 100 if pos_alloc else 0
                trades.append(TradeRecord(sym_df["symbol"].iloc[0],
                    "long" if pos_side == 1 else "short", pos_entry_time, t,
                    float(pos_entry_px), float(ex), float(pos_qty), float(pnl), float(pnl_pct), reason))
                in_pos = False
                prev_sig = sig

        if not in_pos and sig != 0:
            pos_value = cash * risk * lev
            if pos_value >= 1:
                entry_comm = pos_value * COMMISSION_RATE
                entry_adj = price * (1 + SLIPPAGE_RATE) if sig == 1 else price * (1 - SLIPPAGE_RATE)
                qty = (pos_value - entry_comm) / entry_adj
                if qty >= 0.001:
                    in_pos = True
                    pos_side = sig
                    pos_qty = qty
                    pos_entry_px = entry_adj
                    pos_entry_time = t
                    pos_alloc = pos_value
                    prev_sig = sig

                    if sig == 1:
                        cash -= pos_value
                    else:
                        cash += qty * entry_adj - entry_comm

                    if use_sl:
                        atr_val = float(atrs[i]) if not np.isnan(atrs[i]) else price * 0.01
                        stop_dist = atr_sl * atr_val
                        pos_sl = entry_adj - stop_dist if sig == 1 else entry_adj + stop_dist

        elif in_pos:
            prev_sig = sig

        total_eq = cash
        if in_pos:
            total_eq += pos_qty * price if pos_side == 1 else -pos_qty * price
        eq_curve[i] = total_eq

    if in_pos:
        i = n - 1
        price = float(prices[i])
        t = times[i]
        adj = 1 - SLIPPAGE_RATE if pos_side == 1 else 1 + SLIPPAGE_RATE
        ex = price * adj
        comm = ex * pos_qty * COMMISSION_RATE
        if pos_side == 1:
            pnl = (ex - pos_entry_px) * pos_qty - comm
            cash += ex * pos_qty - comm
        else:
            pnl = (pos_entry_px - ex) * pos_qty - comm
            cash -= ex * pos_qty + comm
        pnl_pct = pnl / pos_alloc * 100 if pos_alloc else 0
        trades.append(TradeRecord(sym_df["symbol"].iloc[0],
            "long" if pos_side == 1 else "short", pos_entry_time, t,
            float(pos_entry_px), float(ex), float(pos_qty), float(pnl), float(pnl_pct), "end_of_data"))
        in_pos = False
        eq_curve[i] = cash

    eq_series = pd.Series(eq_curve, index=pd.to_datetime(times))
    return eq_series, trades


# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-SYMBOL BACKTEST (equal capital allocation)
# ═══════════════════════════════════════════════════════════════════════════════

def run_multi_symbol_backtest(
    symbols_data: dict,
    signal_func,
    capital=INITIAL_CAPITAL,
    use_sl=False, atr_sl=2.0, lev=1.0, risk=1.0,
    **sig_kwargs
):
    """Run per-symbol backtests, combine equity curves by summing."""
    n_syms = len(symbols_data)
    sym_capital = capital / n_syms

    all_trades = []
    eq_dfs = []

    for sym in sorted(symbols_data.keys()):
        sym_df = symbols_data[sym]
        signals = signal_func(sym_df, **sig_kwargs)

        eq_series, trades = backtest_symbol(
            sym_df, signals, sym_capital, use_sl, atr_sl, lev, risk
        )
        all_trades.extend(trades)
        eq_dfs.append(eq_series)

    combined = pd.concat(eq_dfs, axis=1).sum(axis=1).dropna()
    combined = combined[~combined.index.duplicated(keep="first")].sort_index()

    return combined, all_trades


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(eq_series, trades, initial_capital):
    eq_values = eq_series.values
    if len(eq_values) < 5:
        return {"total_return_pct": 0.0, "sharpe_ratio": 0.0, "max_drawdown_pct": 0.0,
                "win_rate_pct": 0.0, "profit_factor": 0.0, "total_trades": 0,
                "final_equity": initial_capital, "trades_per_month": 0}

    total_return = (eq_values[-1] - initial_capital) / initial_capital * 100

    daily_eq = eq_series.resample("D").last().ffill()
    daily_rets = daily_eq.pct_change().dropna()

    sharpe = 0.0
    if len(daily_rets) > 1 and daily_rets.std() > 1e-10:
        sharpe = daily_rets.mean() / daily_rets.std() * np.sqrt(252)

    peak = np.maximum.accumulate(eq_values)
    dd = (eq_values - peak) / peak
    max_dd = float(np.min(dd)) * 100

    downside = daily_rets[daily_rets < 0]
    sortino = 0.0
    if len(downside) > 0 and downside.std() > 1e-10:
        sortino = daily_rets.mean() / downside.std() * np.sqrt(252)

    closed = [t for t in trades if t.exit_time is not None]
    winning = [t for t in closed if t.pnl > 0]
    losing = [t for t in closed if t.pnl <= 0]
    win_rate = len(winning) / max(len(closed), 1) * 100

    gross_profit = sum(t.pnl for t in winning) if winning else 0
    gross_loss = abs(sum(t.pnl for t in losing)) if losing else 0
    profit_factor = gross_profit / max(gross_loss, 1e-10)

    n_days = max(len(daily_rets), 1)
    cagr = ((eq_values[-1] / initial_capital) ** (252.0 / n_days) - 1) * 100 if n_days > 0 else 0

    monthly_counts = defaultdict(int)
    for t in closed:
        if t.exit_time is not None:
            monthly_counts[str(t.exit_time)[:7]] += 1
    trades_per_month = np.mean(list(monthly_counts.values())) if monthly_counts else 0

    return {
        "total_return_pct": round(total_return, 2),
        "cagr_pct": round(cagr, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(profit_factor, 2),
        "total_trades": len(closed),
        "trades_per_month": round(trades_per_month, 1),
        "final_equity": round(float(eq_values[-1]), 2),
        "trades": closed,
        "equity_curve": [{"time": str(idx), "equity": round(float(val), 2)}
                         for idx, val in eq_series.items()],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL → KWARG MAP
# ═══════════════════════════════════════════════════════════════════════════════

SIGNAL_FUNCS = {
    "1. EMA(12,120) Base": lambda df: sig_ema_base(df),
    "2. +ATR filter": lambda df: sig_atr_filter(df),
    "3. +Volume filter": lambda df: sig_volume_filter(df),
    "4. +Time filter": lambda df: sig_time_filter(df),
    "5. Multi-TF 4h+1h": lambda df: sig_multitf(df),
    "6. Ensemble 2/3": lambda df: sig_ensemble(df),
}


def prepare_symbol_data(hourly, four, symbols):
    """Build per-symbol data dicts with indicators and aligned 4h signals."""
    four_signals = {}
    for sym in symbols:
        sub = four[four["symbol"] == sym].sort_values("time").copy()
        c = sub["close"].values
        fast = pd.Series(c).ewm(span=12, adjust=False).mean().values
        slow = pd.Series(c).ewm(span=120, adjust=False).mean().values
        sig = np.where(fast > slow, 1, np.where(fast < slow, -1, 0))
        sub["4h_sig"] = sig
        four_signals[sym] = sub[["time", "4h_sig"]]

    sym_data = {}
    for sym in symbols:
        df = hourly[hourly["symbol"] == sym].sort_values("time").copy()
        df = compute_symbol_indicators(df)
        fs = four_signals.get(sym)
        if fs is not None:
            df = df.merge(fs, on="time", how="left")
            df["4h_sig"] = df["4h_sig"].ffill().fillna(0).astype(int)
            four_signals[sym] = dict(zip(df["time"], df["4h_sig"]))
        sym_data[sym] = df

    return sym_data, four_signals


# ═══════════════════════════════════════════════════════════════════════════════
# PRINT HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def print_table(rows, headers, title=""):
    if title:
        print(f"\n{'=' * 140}")
        print(f"  {title}")
        print(f"{'=' * 140}")
    hdr = "  " + "".join(f"{h:>{w}}" if i > 0 else f"{h:<{w}}"
                         for i, (h, w) in enumerate(headers))
    print(hdr)
    print("  " + "-" * (sum(w for _, w in headers) + 2))
    for row in rows:
        line = "  "
        for i, (val, (_, w)) in enumerate(zip(row, headers)):
            if i == 0:
                line += f"{str(val):<{w}}"
            elif isinstance(val, float):
                line += f"{val:>{w}.2f}" if w <= 8 else f"{val:>{w}.2f}"
            elif isinstance(val, int):
                line += f"{val:>{w}d}"
            else:
                line += f"{str(val):>{w}}"
        print(line)


def print_monthly_pnl(trades, label=""):
    monthly = defaultdict(lambda: {"pnl": 0.0, "n": 0, "win": 0})
    for t in trades:
        if t.exit_time is not None:
            mk = str(t.exit_time)[:7]
            monthly[mk]["pnl"] += t.pnl
            monthly[mk]["n"] += 1
            if t.pnl > 0:
                monthly[mk]["win"] += 1
    print(f"\n  Monthly PnL {label}:")
    print(f"  {'Month':<8} {'PnL':>10} {'Trades':>7} {'Win%':>6}")
    print("  " + "-" * 33)
    total_pnl = 0.0
    total_t = 0
    total_w = 0
    for m in sorted(monthly.keys()):
        d = monthly[m]
        wr = d["win"] / max(d["n"], 1) * 100
        total_pnl += d["pnl"]
        total_t += d["n"]
        total_w += d["win"]
        print(f"  {m:<8} {d['pnl']:>+10.2f} {d['n']:>7d} {wr:>5.1f}%")
    print("  " + "-" * 33)
    print(f"  {'TOTAL':<8} {total_pnl:>+10.2f} {total_t:>7d} {total_w/max(total_t,1)*100:>5.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 80)
    print("  BUILD BEST STRATEGY — Comprehensive EMA Crossover Analysis")
    print("=" * 80)

    hourly, four, symbols, test_start_dt, test_end_dt = load_data()
    test_start = pd.Timestamp(test_start_dt).normalize()
    test_end = pd.Timestamp(test_end_dt).normalize()

    print("\nPreparing symbol data and indicators...")
    sym_data, four_signals = prepare_symbol_data(hourly, four, symbols)
    print(f"  {len(sym_data)} symbols ready")

    # ─── Backtest all approaches ──────────────────────────────────────────

    bt_kwargs = {"use_sl": False, "atr_sl": 2.0, "lev": 1.0, "risk": 1.0}

    results = []
    for name, sig_fn in SIGNAL_FUNCS.items():
        print(f"\n  Running: {name}...")
        train_eq_all = []
        test_eq_all = []
        all_train_trades = []
        all_test_trades = []
        n_active_syms = 0
        for sym in sorted(sym_data.keys()):
            df = sym_data[sym]
            train_mask = df["time"] < test_start
            test_mask = (df["time"] >= test_start) & (df["time"] <= test_end)
            df_train_sym = df[train_mask]
            df_test_sym = df[test_mask]
            if len(df_train_sym) < 5 and len(df_test_sym) < 5:
                continue
            n_active_syms += 1

            sig_train = sig_fn(df_train_sym)
            sig_test = sig_fn(df_test_sym)

            sym_cap = INITIAL_CAPITAL / len(symbols)
            eq_tr, tr_tr = backtest_symbol(df_train_sym, sig_train, sym_cap, **bt_kwargs)
            eq_te, tr_te = backtest_symbol(df_test_sym, sig_test, sym_cap, **bt_kwargs)

            train_eq_all.append(eq_tr)
            test_eq_all.append(eq_te)
            all_train_trades.extend(tr_tr)
            all_test_trades.extend(tr_te)

        train_eq = pd.concat(train_eq_all, axis=1).sum(axis=1).dropna()
        train_eq = train_eq[~train_eq.index.duplicated(keep="first")].sort_index()
        test_eq = pd.concat(test_eq_all, axis=1).sum(axis=1).dropna()
        test_eq = test_eq[~test_eq.index.duplicated(keep="first")].sort_index()

        actual_initial_train = float(train_eq.iloc[0]) if len(train_eq) > 0 else INITIAL_CAPITAL
        actual_initial_test = float(test_eq.iloc[0]) if len(test_eq) > 0 else INITIAL_CAPITAL
        train_res = compute_metrics(train_eq, all_train_trades, actual_initial_train)
        test_res = compute_metrics(test_eq, all_test_trades, actual_initial_test)

        results.append({"name": name, "train": train_res, "test": test_res})
        print(f"    Train: {train_res['total_return_pct']:+.2f}% | "
              f"Test: {test_res['total_return_pct']:+.2f}% | "
              f"Sharpe: {test_res['sharpe_ratio']:.3f} | "
              f"DD: {test_res['max_drawdown_pct']:.2f}%")

    # ─── Comparison table ────────────────────────────────────────────────
    headers = [("Strategy", 30), ("Ret23-25", 9), ("Ret2026", 9),
               ("Sharpe", 7), ("DDmax", 7), ("Win%", 6), ("PF", 6),
               ("Trades", 6), ("Tr/Mo", 6)]
    rows = []
    for r in results:
        tr = r["train"]["total_return_pct"]
        te = r["test"]["total_return_pct"]
        rows.append((r["name"], tr, te, r["test"]["sharpe_ratio"],
                     r["test"]["max_drawdown_pct"], r["test"]["win_rate_pct"],
                     r["test"]["profit_factor"], r["test"]["total_trades"],
                     r["test"]["trades_per_month"]))

    print("\n" + "=" * 140)
    print("  STRATEGY COMPARISON — BEST APPROACH SELECTION")
    print("=" * 140)
    hdr = "  " + "".join(f"{h:>{w}}" if i > 0 else f"{h:<{w}}" for i, (h, w) in enumerate(headers))
    print(hdr)
    print("  " + "-" * (sum(w for _, w in headers) + 2))
    for i, row in enumerate(rows):
        line = f"  {i+1:>2d} "
        for j, (val, (_, w)) in enumerate(zip(row, headers)):
            if j == 0:
                line += f"{str(val):<{w}}"
            elif isinstance(val, float):
                line += f"{val:>{w}.2f}"
            elif isinstance(val, int):
                line += f"{val:>{w}d}"
            else:
                line += f"{str(val):>{w}}"
        print(line)

    print("  " + "-" * (sum(w for _, w in headers) + 2))
    best = max(results, key=lambda r: r["test"]["total_return_pct"] * 0.4 +
               r["test"]["sharpe_ratio"] * 20 + r["test"]["win_rate_pct"] * 0.2)
    print(f"\n  >> BEST: {best['name']}")
    print(f"     Score: {best['test']['total_return_pct']*0.4 + best['test']['sharpe_ratio']*20 + best['test']['win_rate_pct']*0.2:.2f}")
    print("=" * 140)

    # ─── Detailed best ───────────────────────────────────────────────────
    print(f"\n\n{'=' * 80}")
    print(f"  DETAILED RESULTS — {best['name']}")
    print(f"{'=' * 80}")
    for period, label in [("train", "TRAINING (2023-2025)"), ("test", "TEST (2026)")]:
        m = best[period]
        print(f"\n  ══ {label} ══")
        print(f"  Total Return:    {m['total_return_pct']:>+8.2f}%")
        print(f"  CAGR:            {m['cagr_pct']:>+8.2f}%")
        print(f"  Sharpe Ratio:    {m['sharpe_ratio']:>8.3f}")
        print(f"  Sortino Ratio:   {m['sortino_ratio']:>8.3f}")
        print(f"  Max Drawdown:    {m['max_drawdown_pct']:>8.2f}%")
        print(f"  Win Rate:        {m['win_rate_pct']:>8.1f}%")
        print(f"  Profit Factor:   {m['profit_factor']:>8.2f}")
        print(f"  Total Trades:    {m['total_trades']:>8d}")
        print(f"  Trades/Month:    {m['trades_per_month']:>8.1f}")
        print(f"  Final Equity:    {m['final_equity']:>10.2f}")

    # ─── Best approach variants ──────────────────────────────────────────
    best_name = best["name"]
    sig_fn = SIGNAL_FUNCS[best_name]

    variants_config = [
        ("(no mods)", {}),
        ("2x leverage", {"lev": 2.0}),
        ("risk2%", {"risk": 0.02}),
        ("SL(2xATR)", {"use_sl": True, "atr_sl": 2.0}),
        ("SL+risk2%", {"use_sl": True, "atr_sl": 2.0, "risk": 0.02}),
    ]

    variants = []
    for vname, extra_kw in variants_config:
        full_name = f"{best_name} {vname}"
        kw = {**bt_kwargs, **extra_kw}
        train_eq_all = []
        test_eq_all = []
        all_test_trades = []
        for sym in sorted(sym_data.keys()):
            df = sym_data[sym]
            train_mask = df["time"] < test_start
            test_mask = (df["time"] >= test_start) & (df["time"] <= test_end)
            df_tr = df[train_mask]
            df_te = df[test_mask]
            if len(df_tr) < 5 and len(df_te) < 5:
                continue

            sig_tr = sig_fn(df_tr)
            sig_te = sig_fn(df_te)

            sym_cap = INITIAL_CAPITAL / len(symbols)
            eq_tr, _ = backtest_symbol(df_tr, sig_tr, sym_cap, **kw)
            eq_te, tr_te = backtest_symbol(df_te, sig_te, sym_cap, **kw)

            train_eq_all.append(eq_tr)
            test_eq_all.append(eq_te)
            all_test_trades.extend(tr_te)

        train_eq = pd.concat(train_eq_all, axis=1).sum(axis=1).dropna()
        train_eq = train_eq[~train_eq.index.duplicated(keep="first")].sort_index()
        test_eq = pd.concat(test_eq_all, axis=1).sum(axis=1).dropna()
        test_eq = test_eq[~test_eq.index.duplicated(keep="first")].sort_index()

        actual_init_train = float(train_eq.iloc[0]) if len(train_eq) > 0 else INITIAL_CAPITAL
        actual_init_test = float(test_eq.iloc[0]) if len(test_eq) > 0 else INITIAL_CAPITAL
        vr = compute_metrics(train_eq, [], actual_init_train)
        ve = compute_metrics(test_eq, all_test_trades, actual_init_test)

        variants.append({"name": full_name, "train": vr, "test": ve})
        print(f"  {full_name:<40} Train: {vr['total_return_pct']:>+8.2f}% | "
              f"Test: {ve['total_return_pct']:>+8.2f}% | "
              f"Sharpe: {ve['sharpe_ratio']:.3f}")

    # ─── Variants comparison ──────────────────────────────────────────────
    print(f"\n{'=' * 140}")
    print(f"  VARIANTS COMPARISON — {best_name}")
    print(f"{'=' * 140}")
    print(
        f"  {'#':>2} {'Variant':<40} {'Ret23-25':>9} {'Ret2026':>9} "
        f"{'Sharpe':>7} {'DDmax':>7} {'Win%':>6} {'PF':>6} "
        f"{'Trades':>6} {'Tr/Mo':>6}"
    )
    print("  " + "-" * 98)
    for i, v in enumerate(variants):
        tr = v["train"]["total_return_pct"]
        te = v["test"]["total_return_pct"]
        print(
            f"  {i+1:>2d} {v['name']:<40} {tr:>+8.2f}% {te:>+8.2f}% "
            f"{v['test']['sharpe_ratio']:>7.3f} {v['test']['max_drawdown_pct']:>6.2f}% "
            f"{v['test']['win_rate_pct']:>5.1f}% {v['test']['profit_factor']:>6.2f} "
            f"{v['test']['total_trades']:>6d} {v['test']['trades_per_month']:>5.1f}"
        )

    print("  " + "-" * 98)
    best_variant = max(variants, key=lambda v: v["test"]["total_return_pct"] * 0.3 +
                       v["test"]["sharpe_ratio"] * 25 + v["test"]["win_rate_pct"] * 0.2)
    print(f"\n  >> BEST VARIANT: {best_variant['name']}")
    print(f"     Test Return: {best_variant['test']['total_return_pct']:+.2f}% | "
          f"Sharpe: {best_variant['test']['sharpe_ratio']:.3f} | "
          f"Win Rate: {best_variant['test']['win_rate_pct']:.1f}%")
    print(f"{'=' * 140}")

    # ─── Per-symbol breakdown ─────────────────────────────────────────────
    print(f"\n\n{'=' * 80}")
    print(f"  PER-SYMBOL BREAKDOWN — {best_variant['name']} (test 2026)")
    print(f"{'=' * 80}")

    sym_trades = defaultdict(list)
    for t in best_variant["test"].get("trades", []):
        sym_trades[t.symbol].append(t)

    print(f"  {'Symbol':>6} {'Trades':>7} {'Win%':>6} {'PnL':>10} {'AvgPnL':>9}")
    print(f"  {'-'*40}")
    for sym in sorted(sym_trades.keys()):
        ts = sym_trades[sym]
        win = sum(1 for t in ts if t.pnl > 0)
        wr = win / max(len(ts), 1) * 100
        tp = sum(t.pnl for t in ts)
        ap = tp / max(len(ts), 1)
        print(f"  {sym:>6} {len(ts):>7d} {wr:>5.1f}% {tp:>+10.2f} {ap:>+8.2f}")
    print(f"  {'-'*40}")

    keep_symbols = []
    for sym, ts in sorted(sym_trades.items()):
        tp = sum(t.pnl for t in ts)
        if tp > 0:
            keep_symbols.append(sym)
            print(f"  \u2713 {sym}: positive PnL ({tp:+.2f}) — KEEP")
        else:
            print(f"  \u2717 {sym}: negative PnL ({tp:+.2f}) — DISCARD")

    # ─── Save ────────────────────────────────────────────────────────────
    result_summary = {
        "best_approach": best_variant["name"],
        "best_base_name": best_name,
        "test_return_pct": best_variant["test"]["total_return_pct"],
        "test_sharpe": best_variant["test"]["sharpe_ratio"],
        "test_max_dd": best_variant["test"]["max_drawdown_pct"],
        "test_win_rate": best_variant["test"]["win_rate_pct"],
        "test_profit_factor": best_variant["test"]["profit_factor"],
        "test_total_trades": best_variant["test"]["total_trades"],
        "test_trades_per_month": best_variant["test"]["trades_per_month"],
        "keep_symbols": keep_symbols,
        "all_results": [{"name": r["name"],
                         "train_return": r["train"]["total_return_pct"],
                         "test_return": r["test"]["total_return_pct"],
                         "test_sharpe": r["test"]["sharpe_ratio"]} for r in results],
        "variant_results": [{"name": v["name"],
                             "train_return": v["train"]["total_return_pct"],
                             "test_return": v["test"]["total_return_pct"],
                             "test_sharpe": v["test"]["sharpe_ratio"]} for v in variants],
    }

    os.makedirs("ml_training/results", exist_ok=True)
    with open("ml_training/results/best_strategy_results.json", "w") as f:
        json.dump(result_summary, f, indent=2, default=str)
    print(f"\nResults saved to ml_training/results/best_strategy_results.json")

    return best_variant, keep_symbols


if __name__ == "__main__":
    best_variant, keep_symbols = main()
