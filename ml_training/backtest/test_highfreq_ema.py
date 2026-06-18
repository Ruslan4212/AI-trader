#!/usr/bin/env python3
import os, sys, numpy as np, pandas as pd
import warnings
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict
import uuid

warnings.filterwarnings("ignore")

DATA_DIR = "ml_training/data/raw"
TRAIN_FILE = "moex_10min_2023_2025.parquet"
TEST_FILE = "moex_10min_2026.parquet"
INITIAL_CAPITAL = 20000.0
COMMISSION_RATE = 0.0005
SLIPPAGE_RATE = 0.001

FREQ_CONFIGS = {
    "10min": {"fast": [18, 24, 36], "slow": [72, 96, 144]},
    "15min": {"fast": [12, 16, 24], "slow": [48, 64, 96]},
    "30min": {"fast": [8, 10, 12], "slow": [32, 40, 48]},
}

FILTER_NAMES = [
    "no_filter", "ADX", "RSI", "Volume", "ADX_RSI",
    "ADX_Volume", "ADX_RSI_Volume", "ATR", "ADX_ATR_RSI", "ALL",
]

@dataclass
class Trade:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str = ""
    side: str = ""
    quantity: float = 0.0
    entry_price: float = 0.0
    exit_price: float = 0.0
    entry_time: any = None
    exit_time: any = None
    pnl: float = 0.0
    pnl_pct: float = 0.0

def load_data():
    print("Loading data...")
    train = pd.read_parquet(os.path.join(DATA_DIR, TRAIN_FILE))
    test = pd.read_parquet(os.path.join(DATA_DIR, TEST_FILE))
    print(f"  Train: {len(train)} rows, {train['time'].min()} to {train['time'].max()}")
    print(f"  Test:  {len(test)} rows, {test['time'].min()} to {test['time'].max()}")
    return train, test

def resample_to_freq(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    df = df.set_index("time")
    resampled = df.groupby("symbol").resample(freq).agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "volume": "sum", "value": "sum",
    }).dropna().reset_index()
    return resampled.sort_values(["symbol", "time"]).reset_index(drop=True)

def precompute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for symbol in df["symbol"].unique():
        mask = df["symbol"] == symbol
        idx = df.index[mask]
        close = df.loc[idx, "close"].values
        high = df.loc[idx, "high"].values
        low = df.loc[idx, "low"].values
        volume = df.loc[idx, "volume"].values

        tr = np.maximum(high - low, np.maximum(
            np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
        tr[0] = high[0] - low[0]
        df.loc[idx, "ATR14"] = pd.Series(tr).ewm(span=14, adjust=False).mean().values

        up = np.diff(close, prepend=close[0])
        down = -up
        avg_gain = pd.Series(np.where(up > 0, up, 0)).ewm(span=14, adjust=False).mean().values
        avg_loss = pd.Series(np.where(down > 0, down, 0)).ewm(span=14, adjust=False).mean().values
        rs = np.divide(avg_gain, avg_loss, out=np.ones_like(avg_gain), where=avg_loss != 0)
        df.loc[idx, "RSI14"] = 100 - (100 / (1 + rs))

        up_move = np.diff(high, prepend=high[0])
        down_move = np.diff(low, prepend=low[0])
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
        atr = df.loc[idx, "ATR14"].values
        plus_di = 100 * pd.Series(plus_dm).ewm(span=14, adjust=False).mean().values / np.maximum(atr, 1e-10)
        minus_di = 100 * pd.Series(minus_dm).ewm(span=14, adjust=False).mean().values / np.maximum(atr, 1e-10)
        dx = 100 * np.abs(plus_di - minus_di) / np.maximum(plus_di + minus_di, 1e-10)
        df.loc[idx, "ADX14"] = pd.Series(dx).ewm(span=14, adjust=False).mean().values

        df.loc[idx, "Volume_SMA20"] = pd.Series(volume).rolling(20, min_periods=20).mean().values
        df.loc[idx, "ATR_median_20"] = pd.Series(df.loc[idx, "ATR14"].values).rolling(20, min_periods=20).median().values
    return df

def compute_emas(df: pd.DataFrame, fast: int, slow: int) -> pd.DataFrame:
    for symbol in df["symbol"].unique():
        mask = df["symbol"] == symbol
        idx = df.index[mask]
        close = df.loc[idx, "close"].values
        df.loc[idx, "EMA_fast"] = pd.Series(close).ewm(span=fast, adjust=False).mean().values
        df.loc[idx, "EMA_slow"] = pd.Series(close).ewm(span=slow, adjust=False).mean().values
    return df

def get_filter_mask(df: pd.DataFrame, filter_name: str) -> np.ndarray:
    n = len(df)
    mask = np.ones(n, dtype=bool)
    if filter_name in ("ADX", "ADX_RSI", "ADX_Volume", "ADX_RSI_Volume", "ADX_ATR_RSI", "ALL"):
        mask &= df["ADX14"].values > 20
    if filter_name in ("RSI", "ADX_RSI", "ADX_RSI_Volume", "ADX_ATR_RSI", "ALL"):
        rsi = df["RSI14"].values
        ema_fast = df["EMA_fast"].values
        ema_slow = df["EMA_slow"].values
        long_mask = ema_fast > ema_slow
        short_mask = ema_fast < ema_slow
        condition = np.ones(n, dtype=bool)
        condition[long_mask] = rsi[long_mask] > 35
        condition[short_mask] = rsi[short_mask] < 65
        mask &= condition
    if filter_name in ("Volume", "ADX_Volume", "ADX_RSI_Volume", "ALL"):
        mask &= df["volume"].values > df["Volume_SMA20"].values
    if filter_name in ("ATR", "ADX_ATR_RSI", "ALL"):
        mask &= df["ATR14"].values > df["ATR_median_20"].values
    return mask

def fast_backtest(df: pd.DataFrame, filter_name: str, start_idx: int) -> tuple:
    closes = df["close"].values
    times = df["time"].values
    ema_fast = df["EMA_fast"].values
    ema_slow = df["EMA_slow"].values
    n = len(df)

    filt_mask = get_filter_mask(df, filter_name)

    capital = INITIAL_CAPITAL
    equity = np.full(n, np.nan)
    trades = []

    in_pos = False
    pos_type = 0
    entry_price_v = 0.0
    entry_cap = 0.0
    qty = 0.0
    entry_idx = 0

    for i in range(n):
        if i < start_idx:
            equity[i] = capital
            continue

        price = closes[i]
        sig = 0
        if ema_fast[i] > ema_slow[i]:
            sig = 1
        elif ema_fast[i] < ema_slow[i]:
            sig = -1

        filter_ok = (sig == 0) or (filt_mask[i] if sig != 0 else True)

        if not in_pos:
            if sig != 0 and filter_ok:
                entry_idx = i
                entry_cap = capital
                pos_type = sig
                in_pos = True
                if sig == 1:
                    entry_price_v = price * (1 + SLIPPAGE_RATE)
                    comm = capital * COMMISSION_RATE
                    qty = (capital - comm) / entry_price_v
                else:
                    entry_price_v = price * (1 - SLIPPAGE_RATE)
                    comm = capital * COMMISSION_RATE
                    qty = (capital - comm) / entry_price_v
        else:
            exit_trade = False
            exit_price_v = price
            sig_changed = (sig != 0 and sig != pos_type)
            if sig_changed:
                exit_trade = True
                exit_price_v = price
            elif sig == 0:
                exit_trade = True
                exit_price_v = price

            if exit_trade:
                if pos_type == 1:
                    exit_adj = exit_price_v * (1 - SLIPPAGE_RATE)
                    gross = qty * exit_adj
                    exit_comm = gross * COMMISSION_RATE
                    new_cap = gross - exit_comm
                else:
                    exit_adj = exit_price_v * (1 + SLIPPAGE_RATE)
                    cost = qty * exit_adj
                    exit_comm = cost * COMMISSION_RATE
                    new_cap = entry_cap + (entry_price_v - exit_adj) * qty - exit_comm

                pnl = new_cap - entry_cap
                pnl_pct = (new_cap / entry_cap - 1) * 100
                trades.append(Trade(
                    symbol=df["symbol"].iloc[0],
                    side="long" if pos_type == 1 else "short",
                    quantity=qty, entry_price=float(entry_price_v),
                    exit_price=float(exit_adj),
                    entry_time=times[entry_idx], exit_time=times[i],
                    pnl=pnl, pnl_pct=pnl_pct,
                ))
                capital = new_cap
                in_pos = False

                if sig_changed and sig != 0 and filter_ok:
                    entry_idx = i
                    entry_cap = capital
                    pos_type = sig
                    in_pos = True
                    if sig == 1:
                        entry_price_v = price * (1 + SLIPPAGE_RATE)
                        comm = capital * COMMISSION_RATE
                        qty = (capital - comm) / entry_price_v
                    else:
                        entry_price_v = price * (1 - SLIPPAGE_RATE)
                        comm = capital * COMMISSION_RATE
                        qty = (capital - comm) / entry_price_v

        if in_pos:
            equity[i] = qty * price if pos_type == 1 else entry_cap + (entry_price_v - price) * qty
        else:
            equity[i] = capital

    if in_pos:
        i = n - 1
        price = closes[-1]
        if pos_type == 1:
            exit_adj = price * (1 - SLIPPAGE_RATE)
            gross = qty * exit_adj
            exit_comm = gross * COMMISSION_RATE
            capital = gross - exit_comm
        else:
            exit_adj = price * (1 + SLIPPAGE_RATE)
            cost = qty * exit_adj
            exit_comm = cost * COMMISSION_RATE
            capital = entry_cap + (entry_price_v - exit_adj) * qty - exit_comm
        pnl = capital - entry_cap
        pnl_pct = (capital / entry_cap - 1) * 100
        trades.append(Trade(
            symbol=df["symbol"].iloc[0],
            side="long" if pos_type == 1 else "short",
            quantity=qty, entry_price=float(entry_price_v),
            exit_price=float(exit_adj),
            entry_time=times[entry_idx], exit_time=times[i],
            pnl=pnl, pnl_pct=pnl_pct,
        ))
        equity[i] = capital

    eq_df = pd.DataFrame({"time": times, "equity": equity})
    return capital, trades, eq_df

def run_single_config(train_df: pd.DataFrame, test_df: pd.DataFrame,
                      fast: int, slow: int, filter_name: str, freq: str) -> dict:
    start_idx = max(fast, slow, 14, 20) + 1

    train_ema = compute_emas(train_df.copy(), fast, slow)
    test_ema = compute_emas(test_df.copy(), fast, slow)

    train_total = 0.0
    test_total = 0.0
    all_train_trades = []
    all_test_trades = []
    train_eq_parts = []
    test_eq_parts = []
    per_symbol = {}

    for symbol in train_ema["symbol"].unique():
        sym_train = train_ema[train_ema["symbol"] == symbol].copy()
        fin, tr, eq = fast_backtest(sym_train, filter_name, start_idx)
        train_total += fin
        all_train_trades.extend(tr)
        train_eq_parts.append(eq)

    for symbol in test_ema["symbol"].unique():
        sym_test = test_ema[test_ema["symbol"] == symbol].copy()
        fin, tr, eq = fast_backtest(sym_test, filter_name, start_idx)
        test_total += fin
        all_test_trades.extend(tr)
        test_eq_parts.append(eq)
        per_symbol[symbol] = {
            "final_capital": round(fin, 2),
            "return_pct": round((fin / INITIAL_CAPITAL - 1) * 100, 2),
            "trades": len(tr),
        }

    train_eq = pd.concat(train_eq_parts).groupby("time")["equity"].sum().reset_index()
    test_eq = pd.concat(test_eq_parts).groupby("time")["equity"].sum().reset_index()

    train_metrics = calc_metrics(INITIAL_CAPITAL * len(train_ema["symbol"].unique()), train_total, all_train_trades, train_eq)
    test_metrics = calc_metrics(INITIAL_CAPITAL * len(test_ema["symbol"].unique()), test_total, all_test_trades, test_eq)

    score = (test_metrics["total_return_pct"] * 0.5 +
             train_metrics["total_return_pct"] * 0.2 +
             test_metrics["sharpe_ratio"] * 100 +
             test_metrics["profit_factor"] * 20 -
             abs(test_metrics["max_drawdown_pct"]) * 5)

    return {
        "freq": freq, "fast": fast, "slow": slow, "filter": filter_name, "score": round(score, 2),
        "train_return": train_metrics["total_return_pct"],
        "test_return": test_metrics["total_return_pct"],
        "train_monthly": train_metrics["monthly_return_pct"],
        "test_monthly": test_metrics["monthly_return_pct"],
        "train_sharpe": train_metrics["sharpe_ratio"],
        "test_sharpe": test_metrics["sharpe_ratio"],
        "train_dd": train_metrics["max_drawdown_pct"],
        "test_dd": test_metrics["max_drawdown_pct"],
        "train_winrate": train_metrics["win_rate_pct"],
        "test_winrate": test_metrics["win_rate_pct"],
        "train_pf": train_metrics["profit_factor"],
        "test_pf": test_metrics["profit_factor"],
        "train_trades": train_metrics["total_trades"],
        "test_trades": test_metrics["total_trades"],
        "train_tpm": train_metrics["trades_per_month"],
        "test_tpm": test_metrics["trades_per_month"],
        "per_symbol": per_symbol,
    }

def calc_metrics(initial: float, final: float, trades: List[Trade], eq_df: pd.DataFrame) -> dict:
    eq = eq_df["equity"].dropna().values
    if len(eq) < 2:
        return {"total_return_pct": 0, "monthly_return_pct": 0, "sharpe_ratio": 0,
                "max_drawdown_pct": 0, "win_rate_pct": 0, "profit_factor": 0,
                "total_trades": 0, "trades_per_month": 0}
    total_return = (final / initial - 1) * 100
    eq_series = pd.Series(eq, index=pd.to_datetime(eq_df["time"].dropna().values[:len(eq)]))
    rets = eq_series.pct_change().dropna()
    monthly_ret = 0.0
    try:
        monthly = rets.groupby(rets.index.to_period("M")).apply(lambda x: (1 + x).prod() - 1)
        monthly_ret = float(monthly.mean() * 100) if len(monthly) > 0 else 0.0
    except Exception:
        monthly_ret = 0.0
    sharpe = 0.0
    if len(rets) > 1 and rets.std() > 1e-10:
        sharpe = float(rets.mean() / rets.std() * np.sqrt(252))
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak
    max_dd = float(np.min(dd)) * 100
    closed = [t for t in trades if t.pnl != 0]
    winning = [t for t in closed if t.pnl > 0]
    losing = [t for t in closed if t.pnl < 0]
    win_rate = len(winning) / max(len(closed), 1) * 100
    gp = sum(t.pnl for t in winning)
    gl = abs(sum(t.pnl for t in losing))
    pf = gp / max(gl, 1) if gl > 0 else (gp if gp > 0 else 0)
    return {
        "total_return_pct": round(total_return, 2),
        "monthly_return_pct": round(monthly_ret, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(pf, 2),
        "total_trades": len(closed),
        "trades_per_month": round(len(closed) / max(len(eq) / (22 * 12), 1), 1),
    }

def main():
    print("=" * 90)
    print("  COMPREHENSIVE HIGH-FREQUENCY EMA CROSSOVER TEST")
    print("  Frequencies: 10-min, 15-min, 30-min | Filters: 10 variants")
    print("=" * 90)

    train_raw, test_raw = load_data()

    all_results = []
    total_combos = sum(len(v["fast"]) * len(v["slow"]) * len(FILTER_NAMES) for v in FREQ_CONFIGS.values())
    print(f"\nTotal configurations: {total_combos}")
    start_time = datetime.now()
    combo_idx = 0

    for freq, freq_params in FREQ_CONFIGS.items():
        print(f"\n{'=' * 60}")
        print(f"  Processing frequency: {freq}")
        print(f"{'=' * 60}")

        print(f"  Resampling...")
        train_df = resample_to_freq(train_raw, freq)
        test_df = resample_to_freq(test_raw, freq)
        print(f"    Train: {len(train_df)} rows, Test: {len(test_df)} rows")

        print(f"  Pre-computing indicators (ADX, RSI, ATR, Volume)...")
        train_df = precompute_indicators(train_df)
        test_df = precompute_indicators(test_df)
        print(f"  Done.")

        for fast in freq_params["fast"]:
            for slow in freq_params["slow"]:
                if fast >= slow:
                    continue

                for filter_name in FILTER_NAMES:
                    combo_idx += 1

                    result = run_single_config(
                        train_df, test_df, fast, slow, filter_name, freq
                    )
                    all_results.append(result)

                    if combo_idx % 10 == 0 or combo_idx == 1 or combo_idx == total_combos:
                        elapsed = (datetime.now() - start_time).total_seconds()
                        pct = combo_idx / total_combos * 100
                        print(f"  [{combo_idx}/{total_combos} {pct:.0f}%] {elapsed:.0f}s | "
                              f"{freq} F{fast} S{slow} {filter_name:>16} | "
                              f"Train: {result['train_return']:+.1f}% "
                              f"Test: {result['test_return']:+.1f}% "
                              f"Score: {result['score']:.1f}")

    all_results.sort(key=lambda r: r["score"], reverse=True)

    print(f"\n{'=' * 90}")
    print(f"  TOP 30 CONFIGURATIONS BY FINAL SCORE")
    print(f"{'=' * 90}")
    hdr = (f"  {'#':>3} {'Freq':>6} {'Fast':>4} {'Slow':>4} {'Filter':>18} "
           f"{'Score':>7} {'TrainR':>7} {'TestR':>7} {'TrSharpe':>8} "
           f"{'TeSharpe':>8} {'TrDD':>6} {'TeDD':>6} {'TrPF':>6} {'TePF':>6} "
           f"{'Trades':>6}")
    print(hdr)
    print("  " + "-" * len(hdr))
    for i, r in enumerate(all_results[:30]):
        print(f"  {i+1:>3} {r['freq']:>6} {r['fast']:>4d} {r['slow']:>4d} "
              f"{r['filter']:>18} {r['score']:>7.1f} "
              f"{r['train_return']:>+6.2f}% {r['test_return']:>+6.2f}% "
              f"{r['train_sharpe']:>8.3f} {r['test_sharpe']:>8.3f} "
              f"{r['train_dd']:>+5.2f}% {r['test_dd']:>+5.2f}% "
              f"{r['train_pf']:>6.2f} {r['test_pf']:>6.2f} "
              f"{r['test_trades']:>6d}")

    print(f"\n{'=' * 90}")
    print(f"  TOP 5 CONFIGURATIONS — FULL PER-SYMBOL BREAKDOWN")
    print(f"{'=' * 90}")
    for rank, r in enumerate(all_results[:5]):
        print(f"\n{'─' * 90}")
        print(f"  #{rank+1}: {r['freq']} | F={r['fast']} S={r['slow']} | Filter: {r['filter']} | Score: {r['score']}")
        print(f"{'─' * 90}")
        print(f"  {'Metric':<25} {'Train':>15} {'Test':>15}")
        print(f"  {'─' * 55}")
        print(f"  {'Total Return':<25} {r['train_return']:>+14.2f}% {r['test_return']:>+14.2f}%")
        print(f"  {'Monthly Return':<25} {r['train_monthly']:>+14.2f}% {r['test_monthly']:>+14.2f}%")
        print(f"  {'Sharpe Ratio':<25} {r['train_sharpe']:>15.3f} {r['test_sharpe']:>15.3f}")
        print(f"  {'Max Drawdown':<25} {r['train_dd']:>+14.2f}% {r['test_dd']:>+14.2f}%")
        print(f"  {'Win Rate':<25} {r['train_winrate']:>14.1f}% {r['test_winrate']:>14.1f}%")
        print(f"  {'Profit Factor':<25} {r['train_pf']:>15.2f} {r['test_pf']:>15.2f}")
        print(f"  {'Total Trades':<25} {r['train_trades']:>15d} {r['test_trades']:>15d}")
        print(f"  {'Trades/Month':<25} {r['train_tpm']:>15.1f} {r['test_tpm']:>15.1f}")
        print(f"\n  Per-symbol test breakdown:")
        print(f"  {'Symbol':>6} {'FinalCap':>10} {'Return':>8} {'Trades':>6}")
        print(f"  {'─' * 32}")
        for sym, sinfo in sorted(r["per_symbol"].items()):
            print(f"  {sym:>6} {sinfo['final_capital']:>10.2f} {sinfo['return_pct']:>+7.2f}% {sinfo['trades']:>6d}")

    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"\n{'=' * 90}")
    print(f"  Total time: {elapsed:.0f}s ({elapsed / 60:.1f} min)")
    print(f"  Total combos tested: {total_combos}")
    print(f"{'=' * 90}")

if __name__ == "__main__":
    main()
