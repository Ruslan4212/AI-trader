#!/usr/bin/env python3
"""Comprehensive backtest of 8 strategies across 9 MOEX symbols."""

import os, sys, json, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "daily")
RESULTS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "strategy_comparison.json")
SYMBOLS = ["SBER", "GAZP", "LKOH", "ROSN", "TATN", "NVTK", "MGNT", "MOEX", "VTBR"]
CAPITAL = 20000.0
COM_RATE = 0.0005
SLIP_RATE = 0.001

STRATEGY_NAMES = [
    "EMA50 Binary",
    "EMA50 ATR-Adaptive",
    "EMA Crossover",
    "EMA + RSI Filter",
    "Regime Switching",
    "BB + RSI Reversal",
    "Volatility Breakout",
    "Triple EMA Trend"
]


def compute_indicators(df):
    df = df.copy()
    close = df["close"].values.astype(np.float64)
    high = df["high"].values.astype(np.float64)
    low = df["low"].values.astype(np.float64)

    n = len(df)

    # EMA20, EMA50
    df["EMA20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["SMA20"] = df["close"].rolling(20).mean()
    df["SMA50"] = df["close"].rolling(50).mean()

    # ATR14
    tr = np.maximum(high - low,
                    np.maximum(np.abs(high - np.roll(close, 1)),
                               np.abs(low - np.roll(close, 1))))
    tr[0] = high[0] - low[0]
    df["ATR14"] = pd.Series(tr).ewm(span=14, adjust=False).mean().values

    # RSI14
    delta = np.diff(close, prepend=close[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain).ewm(span=14, adjust=False).mean().values
    avg_loss = pd.Series(loss).ewm(span=14, adjust=False).mean().values
    rs = np.divide(avg_gain, avg_loss, out=np.full_like(avg_gain, np.nan), where=avg_loss > 1e-10)
    df["RSI14"] = 100.0 - (100.0 / (1.0 + rs))

    # ADX14
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    prev_low = np.roll(low, 1)
    prev_low[0] = low[0]
    prev_high = np.roll(high, 1)
    prev_high[0] = high[0]

    up_move = high - prev_high
    down_move = prev_low - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr_smooth = pd.Series(tr).rolling(14).mean().values
    plus_dm_smooth = pd.Series(plus_dm).rolling(14).mean().values
    minus_dm_smooth = pd.Series(minus_dm).rolling(14).mean().values

    plus_di = np.divide(100.0 * plus_dm_smooth, tr_smooth,
                        out=np.full_like(tr_smooth, np.nan), where=tr_smooth > 1e-10)
    minus_di = np.divide(100.0 * minus_dm_smooth, tr_smooth,
                         out=np.full_like(tr_smooth, np.nan), where=tr_smooth > 1e-10)
    dx = np.divide(100.0 * np.abs(plus_di - minus_di), plus_di + minus_di,
                   out=np.full_like(plus_di, np.nan), where=(plus_di + minus_di) > 1e-10)
    df["ADX14"] = pd.Series(dx).rolling(14).mean().values

    # Bollinger Bands
    bb_std = df["close"].rolling(20).std()
    df["UpperBB"] = df["SMA20"] + 2.0 * bb_std
    df["LowerBB"] = df["SMA20"] - 2.0 * bb_std

    return df


def load_symbol_data(symbol):
    path = os.path.join(DATA_DIR, f"{symbol}_daily.csv")
    df = pd.read_csv(path, parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True)
    df = compute_indicators(df)
    return df


def run_backtest(df, capital, com_rate, slip_rate, entry_logic, exit_logic, get_stop_levels):
    """
    Universal backtest loop.
    
    entry_logic(df, i) -> "long" | "short" | None
    exit_logic(df, i, pos) -> bool: True if should exit (signal-based)
    get_stop_levels(entry_price, side, df, i) -> (sl, tp)
    """
    n = len(df)
    cash = float(capital)
    position = None
    trades = []
    daily_equity = []

    for i in range(n):
        row = df.iloc[i]

        # Record equity
        if position is None:
            eq = cash
        elif position["side"] == "long":
            eq = cash + position["qty"] * row["close"]
        else:
            eq = cash - position["qty"] * row["close"]
        daily_equity.append({
            "time": str(row["time"]),
            "equity": round(eq, 2),
            "cash": round(cash, 2)
        })

        # --- EXIT CHECKS ---
        if position is not None:
            exited = False
            exit_price = None
            exit_reason = None
            qty = position["qty"]

            # SL/TP hit (using intraday range)
            if position["side"] == "long":
                if position["sl"] is not None and row["low"] <= position["sl"]:
                    exit_price = position["sl"]
                    exit_reason = "sl"
                    exited = True
                elif position["tp"] is not None and row["high"] >= position["tp"]:
                    exit_price = position["tp"]
                    exit_reason = "tp"
                    exited = True
            else:
                if position["tp"] is not None and row["low"] <= position["tp"]:
                    exit_price = position["tp"]
                    exit_reason = "tp"
                    exited = True
                elif position["sl"] is not None and row["high"] >= position["sl"]:
                    exit_price = position["sl"]
                    exit_reason = "sl"
                    exited = True

            if not exited:
                # Signal-based exit
                if exit_logic(df, i, position):
                    exit_price = row["close"]
                    exit_reason = "signal"
                    exited = True

            if exited:
                com_cost = exit_price * qty * com_rate
                slip_cost = exit_price * qty * slip_rate
                if position["side"] == "long":
                    fill = exit_price * qty * (1.0 - com_rate - slip_rate)
                    cash += fill
                    pnl = fill - position["entry_value"]
                else:
                    fill = exit_price * qty * (1.0 + com_rate + slip_rate)
                    cash -= fill
                    pnl = position["entry_value"] - fill

                trades.append({
                    "entry_date": position["entry_date"],
                    "exit_date": str(row["time"]),
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "side": position["side"],
                    "pnl": round(pnl, 2),
                    "commission_paid": round(position["entry_commission"] + com_cost, 2),
                    "slippage_paid": round(position["entry_slippage"] + slip_cost, 2),
                    "quantity": qty,
                    "exit_reason": exit_reason
                })
                position = None
                continue

        # --- ENTRY CHECK ---
        if position is None:
            signal = entry_logic(df, i)
            if signal is not None:
                entry_price = float(row["close"])
                side = signal

                if side == "long":
                    cost_per_unit = entry_price * (1.0 + com_rate + slip_rate)
                    qty = int(cash / cost_per_unit)
                    if qty <= 0:
                        continue
                    entry_value = entry_price * qty * (1.0 + com_rate + slip_rate)
                    cash -= entry_value
                else:
                    cost_per_unit = entry_price * (1.0 + com_rate + slip_rate)
                    qty = int(cash / cost_per_unit)
                    if qty <= 0:
                        continue
                    entry_value = entry_price * qty * (1.0 - com_rate - slip_rate)
                    cash += entry_value

                sl, tp = get_stop_levels(entry_price, side, df, i)

                position = {
                    "side": side,
                    "qty": qty,
                    "entry_price": entry_price,
                    "entry_value": entry_value,
                    "entry_date": str(row["time"]),
                    "sl": sl,
                    "tp": tp,
                    "entry_commission": entry_price * qty * com_rate,
                    "entry_slippage": entry_price * qty * slip_rate,
                }

    # Close any open position at last bar
    if position is not None:
        last = df.iloc[-1]
        exit_price = last["close"]
        qty = position["qty"]
        com_cost = exit_price * qty * com_rate
        slip_cost = exit_price * qty * slip_rate
        if position["side"] == "long":
            fill = exit_price * qty * (1.0 - com_rate - slip_rate)
            cash += fill
            pnl = fill - position["entry_value"]
        else:
            fill = exit_price * qty * (1.0 + com_rate + slip_rate)
            cash -= fill
            pnl = position["entry_value"] - fill

        trades.append({
            "entry_date": position["entry_date"],
            "exit_date": str(last["time"]),
            "entry_price": position["entry_price"],
            "exit_price": exit_price,
            "side": position["side"],
            "pnl": round(pnl, 2),
            "commission_paid": round(position["entry_commission"] + com_cost, 2),
            "slippage_paid": round(position["entry_slippage"] + slip_cost, 2),
            "quantity": qty,
            "exit_reason": "end_of_data"
        })
        position = None

    return trades, daily_equity


# ========== STRATEGY 1: EMA50 Binary ==========

def strat1_entry(df, i):
    row = df.iloc[i]
    if pd.isna(row["EMA50"]):
        return None
    if row["close"] > row["EMA50"] * 1.02:
        return "long"
    elif row["close"] < row["EMA50"] * 0.98:
        return "short"
    return None

def strat1_exit(df, i, pos):
    return False

def strat1_stops(entry_price, side, df, i):
    if side == "long":
        return entry_price * 0.97, entry_price * 1.05
    else:
        return entry_price * 1.03, entry_price * 0.95

def run_strategy1(df):
    return run_backtest(df, CAPITAL, COM_RATE, SLIP_RATE,
                        strat1_entry, strat1_exit, strat1_stops)


# ========== STRATEGY 2: EMA50 ATR-Adaptive ==========

def strat2_entry(df, i):
    row = df.iloc[i]
    if pd.isna(row["EMA50"]) or pd.isna(row["ATR14"]) or row["ATR14"] <= 0:
        return None
    if row["close"] > row["EMA50"] + 1.5 * row["ATR14"]:
        return "long"
    elif row["close"] < row["EMA50"] - 1.5 * row["ATR14"]:
        return "short"
    return None

def strat2_exit(df, i, pos):
    return False

def strat2_stops(entry_price, side, df, i):
    row = df.iloc[i]
    atr = max(row["ATR14"], 0.01)
    if side == "long":
        return entry_price - 2.0 * atr, entry_price + 3.0 * atr
    else:
        return entry_price + 2.0 * atr, entry_price - 3.0 * atr

def run_strategy2(df):
    return run_backtest(df, CAPITAL, COM_RATE, SLIP_RATE,
                        strat2_entry, strat2_exit, strat2_stops)


# ========== STRATEGY 3: EMA Crossover ==========

def strat3_entry(df, i):
    if i < 1:
        return None
    row = df.iloc[i]
    prev = df.iloc[i - 1]
    if pd.isna(row["EMA20"]) or pd.isna(row["EMA50"]):
        return None
    if row["EMA20"] > row["EMA50"] and prev["EMA20"] <= prev["EMA50"]:
        return "long"
    elif row["EMA20"] < row["EMA50"] and prev["EMA20"] >= prev["EMA50"]:
        return "short"
    return None

def strat3_exit(df, i, pos):
    if i < 1:
        return False
    row = df.iloc[i]
    prev = df.iloc[i - 1]
    if pos["side"] == "long":
        if row["EMA20"] < row["EMA50"] and prev["EMA20"] >= prev["EMA50"]:
            return True
    else:
        if row["EMA20"] > row["EMA50"] and prev["EMA20"] <= prev["EMA50"]:
            return True
    return False

def strat3_stops(entry_price, side, df, i):
    return None, None

def run_strategy3(df):
    return run_backtest(df, CAPITAL, COM_RATE, SLIP_RATE,
                        strat3_entry, strat3_exit, strat3_stops)


# ========== STRATEGY 4: EMA + RSI Filter ==========

def strat4_entry(df, i):
    row = df.iloc[i]
    if pd.isna(row["EMA50"]) or pd.isna(row["RSI14"]):
        return None
    rsi = row["RSI14"]
    if row["close"] > row["EMA50"] * 1.02 and rsi > 35.0 and rsi < 70.0:
        return "long"
    elif row["close"] < row["EMA50"] * 0.98 and rsi < 65.0 and rsi > 30.0:
        return "short"
    return None

def strat4_exit(df, i, pos):
    return False

def strat4_stops(entry_price, side, df, i):
    if side == "long":
        return entry_price * 0.97, entry_price * 1.05
    else:
        return entry_price * 1.03, entry_price * 0.95

def run_strategy4(df):
    return run_backtest(df, CAPITAL, COM_RATE, SLIP_RATE,
                        strat4_entry, strat4_exit, strat4_stops)


# ========== STRATEGY 5: Regime Switching ==========

def strat5_entry(df, i):
    row = df.iloc[i]
    if pd.isna(row["ADX14"]) or pd.isna(row["EMA50"]):
        return None
    if pd.isna(row["EMA20"]):
        return None

    adx = row["ADX14"]

    if adx > 25:
        # Trending: use EMA Crossover
        if i < 1:
            return None
        prev = df.iloc[i - 1]
        if row["EMA20"] > row["EMA50"] and prev["EMA20"] <= prev["EMA50"]:
            return "long"
        elif row["EMA20"] < row["EMA50"] and prev["EMA20"] >= prev["EMA50"]:
            return "short"
    else:
        # Ranging: use EMA50 Binary
        if row["close"] > row["EMA50"] * 1.02:
            return "long"
        elif row["close"] < row["EMA50"] * 0.98:
            return "short"

    return None

def strat5_exit(df, i, pos):
    row = df.iloc[i]
    if pd.isna(row["ADX14"]):
        return False
    if pd.isna(row["EMA20"]) or pd.isna(row["EMA50"]):
        return False

    if row["ADX14"] > 25:
        # Trending: crossover exit
        if i < 1:
            return False
        prev = df.iloc[i - 1]
        if pos["side"] == "long":
            if row["EMA20"] < row["EMA50"] and prev["EMA20"] >= prev["EMA50"]:
                return True
        else:
            if row["EMA20"] > row["EMA50"] and prev["EMA20"] <= prev["EMA50"]:
                return True
    else:
        # Ranging: no signal-based exit
        pass

    return False

def strat5_stops(entry_price, side, df, i):
    row = df.iloc[i]
    if pd.isna(row["ADX14"]):
        if side == "long":
            return entry_price * 0.97, entry_price * 1.05
        else:
            return entry_price * 1.03, entry_price * 0.95

    if row["ADX14"] > 25:
        return None, None
    else:
        if side == "long":
            return entry_price * 0.97, entry_price * 1.05
        else:
            return entry_price * 1.03, entry_price * 0.95

def run_strategy5(df):
    return run_backtest(df, CAPITAL, COM_RATE, SLIP_RATE,
                        strat5_entry, strat5_exit, strat5_stops)


# ========== STRATEGY 6: BB + RSI Reversal ==========

def strat6_entry(df, i):
    row = df.iloc[i]
    if pd.isna(row["LowerBB"]) or pd.isna(row["UpperBB"]) or pd.isna(row["RSI14"]):
        return None
    if pd.isna(row["SMA20"]):
        return None

    if row["close"] < row["LowerBB"] and row["RSI14"] < 30.0:
        return "long"
    elif row["close"] > row["UpperBB"] and row["RSI14"] > 70.0:
        return "short"
    return None

def strat6_exit(df, i, pos):
    row = df.iloc[i]
    if pd.isna(row["SMA20"]):
        return False
    if pos["side"] == "long" and row["close"] >= row["SMA20"]:
        return True
    elif pos["side"] == "short" and row["close"] <= row["SMA20"]:
        return True
    return False

def strat6_stops(entry_price, side, df, i):
    row = df.iloc[i]
    atr = row["ATR14"] if not pd.isna(row["ATR14"]) and row["ATR14"] > 0 else 0.01
    if side == "long":
        return entry_price - 1.5 * atr, None  # TP is SMA20 exit (handled in exit_logic)
    else:
        return entry_price + 1.5 * atr, None

def run_strategy6(df):
    return run_backtest(df, CAPITAL, COM_RATE, SLIP_RATE,
                        strat6_entry, strat6_exit, strat6_stops)


# ========== STRATEGY 7: Volatility Breakout (ATR Channel) ==========

def strat7_entry(df, i):
    if i < 1:
        return None
    row = df.iloc[i]
    prev = df.iloc[i - 1]
    if pd.isna(row["ATR14"]) or row["ATR14"] <= 0:
        return None
    if row["close"] > prev["close"] + 1.0 * row["ATR14"]:
        return "long"
    elif row["close"] < prev["close"] - 1.0 * row["ATR14"]:
        return "short"
    return None

def strat7_exit(df, i, pos):
    return False

def strat7_stops(entry_price, side, df, i):
    row = df.iloc[i]
    atr = max(row["ATR14"], 0.01)
    if side == "long":
        return entry_price - 1.5 * atr, entry_price + 2.0 * atr
    else:
        return entry_price + 1.5 * atr, entry_price - 2.0 * atr

def run_strategy7(df):
    return run_backtest(df, CAPITAL, COM_RATE, SLIP_RATE,
                        strat7_entry, strat7_exit, strat7_stops)


# ========== STRATEGY 8: Triple EMA Trend ==========

def strat8_entry(df, i):
    row = df.iloc[i]
    if pd.isna(row["EMA20"]) or pd.isna(row["EMA50"]):
        return None
    if row["close"] > row["EMA20"] > row["EMA50"]:
        return "long"
    elif row["close"] < row["EMA20"] < row["EMA50"]:
        return "short"
    return None

def strat8_exit(df, i, pos):
    row = df.iloc[i]
    if pd.isna(row["EMA20"]) or pd.isna(row["EMA50"]):
        return False
    if pos["side"] == "long":
        if not (row["close"] > row["EMA20"] > row["EMA50"]):
            return True
    else:
        if not (row["close"] < row["EMA20"] < row["EMA50"]):
            return True
    return False

def strat8_stops(entry_price, side, df, i):
    row = df.iloc[i]
    atr = row["ATR14"] if not pd.isna(row["ATR14"]) and row["ATR14"] > 0 else 0.01
    if side == "long":
        return entry_price - 2.0 * atr, None
    else:
        return entry_price + 2.0 * atr, None

def run_strategy8(df):
    return run_backtest(df, CAPITAL, COM_RATE, SLIP_RATE,
                        strat8_entry, strat8_exit, strat8_stops)


STRATEGIES = [
    run_strategy1,
    run_strategy2,
    run_strategy3,
    run_strategy4,
    run_strategy5,
    run_strategy6,
    run_strategy7,
    run_strategy8,
]


def compute_metrics(trades, equity_curve, capital):
    if len(equity_curve) < 2:
        return {
            "total_return_pct": 0.0, "monthly_return_pct": 0.0,
            "num_trades": 0, "win_rate_pct": 0.0, "profit_factor": 0.0,
            "max_drawdown_pct": 0.0, "sharpe_ratio": 0.0,
            "total_commission": 0.0, "total_slippage": 0.0
        }

    eq_values = np.array([e["equity"] for e in equity_curve])
    total_return_pct = (eq_values[-1] - capital) / capital * 100.0

    # daily returns for Sharpe
    daily_returns = np.diff(eq_values) / eq_values[:-1]
    sharpe = 0.0
    if len(daily_returns) > 0 and np.std(daily_returns) > 1e-10:
        sharpe = float(np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252))

    # max drawdown
    peak = np.maximum.accumulate(eq_values)
    dd = (eq_values - peak) / peak
    max_dd_pct = float(np.min(dd) * 100.0)

    # trades
    completed = [t for t in trades if t.get("exit_reason") != "end_of_data" or True]
    num_trades = len(completed)

    if num_trades == 0:
        return {
            "total_return_pct": round(total_return_pct, 2),
            "monthly_return_pct": 0.0,
            "num_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": round(max_dd_pct, 2),
            "sharpe_ratio": round(sharpe, 2),
            "total_commission": 0.0,
            "total_slippage": 0.0
        }

    wins = [t for t in completed if t["pnl"] > 0]
    losses = [t for t in completed if t["pnl"] <= 0]
    win_rate = len(wins) / num_trades * 100.0

    gross_profit = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    pf = gross_profit / gross_loss if gross_loss > 1e-10 else (gross_profit if gross_profit > 0 else 0.0)

    total_com = sum(t["commission_paid"] for t in completed)
    total_slip = sum(t["slippage_paid"] for t in completed)

    # monthly return
    n_days = len(daily_returns)
    monthly_return_pct = total_return_pct / max(n_days / 21.0, 1)

    return {
        "total_return_pct": round(total_return_pct, 2),
        "monthly_return_pct": round(monthly_return_pct, 2),
        "num_trades": num_trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(pf, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "sharpe_ratio": round(sharpe, 2),
        "total_commission": round(total_com, 2),
        "total_slippage": round(total_slip, 2),
    }


def print_separator(char="=", width=40):
    print(char * width)


def main():
    print("=" * 80)
    print("  BACKTEST: 8 Strategies x 9 MOEX Symbols")
    print("  Data: daily CSVs | Capital: {:,} RUB/symbol".format(int(CAPITAL)))
    print("  Commission: {}% entry + {}% exit | Slippage: {}%".format(COM_RATE * 100, COM_RATE * 100, SLIP_RATE * 100))
    print("=" * 80)

    # Load all symbol data
    symbol_data = {}
    for sym in SYMBOLS:
        df = load_symbol_data(sym)
        symbol_data[sym] = df
        print(f"  Loaded {sym}: {len(df)} bars ({df['time'].iloc[0].date()} to {df['time'].iloc[-1].date()})")

    all_results = {}

    for sidx, strategy_fn in enumerate(STRATEGIES):
        sname = STRATEGY_NAMES[sidx]
        print()
        print_separator("=", 45)
        print(f"  Strategy {sidx + 1}: {sname}")
        print_separator("=", 45)

        symbol_metrics = []
        all_trades = []
        all_equity = []

        for sym in SYMBOLS:
            df = symbol_data[sym]
            trades, equity_curve = strategy_fn(df)
            metrics = compute_metrics(trades, equity_curve, CAPITAL)
            symbol_metrics.append((sym, metrics, trades, equity_curve))
            all_trades.extend(trades)
            all_equity.extend(equity_curve)

        # Print table
        header = f"  {'Symbol':<7} {'Return%':>8} {'Mo%':>7} {'Trades':>7} {'Win%':>7} {'PF':>5} {'MaxDD%':>8} {'Sharpe':>7}"
        print(header)
        print(f"  {'-'*7} {'-'*8} {'-'*7} {'-'*7} {'-'*7} {'-'*5} {'-'*8} {'-'*7}")

        for sym, met, tr, eq in symbol_metrics:
            r = met["total_return_pct"]
            mo = met["monthly_return_pct"]
            nt = met["num_trades"]
            wr = met["win_rate_pct"]
            pf = met["profit_factor"]
            dd = met["max_drawdown_pct"]
            sh = met["sharpe_ratio"]
            print(f"  {sym:<7} {r:>+7.2f}% {mo:>+6.2f}% {nt:>7} {wr:>6.1f}% {pf:>5.2f} {dd:>7.2f}% {sh:>7.2f}")

        # Portfolio metrics (equal-weighted average)
        avg_return = np.mean([m["total_return_pct"] for _, m, _, _ in symbol_metrics])
        avg_monthly = np.mean([m["monthly_return_pct"] for _, m, _, _ in symbol_metrics])
        total_trades = sum(m["num_trades"] for _, m, _, _ in symbol_metrics)
        avg_winrate = np.mean([m["win_rate_pct"] for _, m, _, _ in symbol_metrics])

        # Portfolio PF: aggregate across symbols
        gp = sum(t["pnl"] for t in all_trades if t["pnl"] > 0)
        gl = abs(sum(t["pnl"] for t in all_trades if t["pnl"] <= 0))
        port_pf = gp / gl if gl > 1e-10 else (gp if gp > 0 else 0.0)

        # Portfolio max DD: combine equity curves by date
        eq_by_date = {}
        for sym, m, tr, eq_curve in symbol_metrics:
            for entry in eq_curve:
                d = entry["time"]
                eq_by_date.setdefault(d, []).append(entry["equity"])
        dates_sorted = sorted(eq_by_date.keys())
        if dates_sorted:
            port_equity = np.array([sum(eq_by_date[d]) for d in dates_sorted])
            port_peak = np.maximum.accumulate(port_equity)
            port_dd = (port_equity - port_peak) / port_peak
            port_maxdd = float(np.min(port_dd) * 100.0)

            port_daily_ret = np.diff(port_equity) / port_equity[:-1]
            port_sharpe = 0.0
            if len(port_daily_ret) > 0 and np.std(port_daily_ret) > 1e-10:
                port_sharpe = float(np.mean(port_daily_ret) / np.std(port_daily_ret) * np.sqrt(252))
        else:
            port_maxdd = 0.0
            port_sharpe = 0.0

        print(f"  {'-'*7} {'-'*8} {'-'*7} {'-'*7} {'-'*7} {'-'*5} {'-'*8} {'-'*7}")
        print(f"  {'PORTF':<7} {avg_return:>+7.2f}% {avg_monthly:>+6.2f}% {total_trades:>7} {avg_winrate:>6.1f}% {port_pf:>5.2f} {port_maxdd:>7.2f}% {port_sharpe:>7.2f}")

        # Store results
        strat_key = f"strategy_{sidx+1}"
        all_results[strat_key] = {
            "name": sname,
            "symbols": {},
            "portfolio": {
                "total_return_pct": round(avg_return, 2),
                "monthly_return_pct": round(avg_monthly, 2),
                "num_trades": total_trades,
                "win_rate_pct": round(avg_winrate, 2),
                "profit_factor": round(port_pf, 2),
                "max_drawdown_pct": round(port_maxdd, 2),
                "sharpe_ratio": round(port_sharpe, 2),
            }
        }
        for sym, met, tr, eq in symbol_metrics:
            all_results[strat_key]["symbols"][sym] = met

    # Save results
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {RESULTS_FILE}")

    # Final summary
    print()
    print_separator("=", 80)
    print("  SUMMARY — ALL STRATEGIES PORTFOLIO COMPARISON")
    print_separator("=", 80)
    print(f"  {'Strategy':<25} {'Return%':>8} {'Mo%':>8} {'Trades':>7} {'Win%':>7} {'PF':>6} {'MaxDD%':>8} {'Sharpe':>7}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*7} {'-'*7} {'-'*6} {'-'*8} {'-'*7}")
    for sidx in range(len(STRATEGIES)):
        sk = f"strategy_{sidx+1}"
        if sk in all_results:
            p = all_results[sk]["portfolio"]
            r = p["total_return_pct"]
            mo = p["monthly_return_pct"]
            nt = p["num_trades"]
            wr = p["win_rate_pct"]
            pf = p["profit_factor"]
            dd = p["max_drawdown_pct"]
            sh = p["sharpe_ratio"]
            print(f"  S{sidx+1}: {STRATEGY_NAMES[sidx]:<21} {r:>+7.2f}% {mo:>+7.2f}% {nt:>7} {wr:>6.1f}% {pf:>6.2f} {dd:>7.2f}% {sh:>7.2f}")
    print_separator("=", 80)
    print("  Done.")


if __name__ == "__main__":
    main()
