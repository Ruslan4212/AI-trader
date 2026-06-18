#!/usr/bin/env python3
import os, sys, numpy as np, pandas as pd
import warnings, itertools, json
from datetime import datetime
warnings.filterwarnings("ignore")

DATA_DIR = "ml_training/data/daily"
RESULTS_DIR = "ml_training/results"
INITIAL_CAPITAL = 20000.0
COMMISSION_RATE = 0.0005
SLIPPAGE_RATE = 0.001

FAST_PERIODS = [5, 8, 10, 12, 15, 20, 25]
SLOW_PERIODS = [30, 40, 50, 60, 80, 100, 120]
USE_SL_TP_OPTIONS = [False, True]
ATR_MULT_SL_OPTIONS = [1.0, 1.5, 2.0]
ATR_MULT_TP_OPTIONS = [2.0, 3.0, 4.0]

def load_all_data():
    symbols_data = {}
    for fname in sorted(os.listdir(DATA_DIR)):
        if fname.endswith("_daily.csv"):
            symbol = fname.replace("_daily.csv", "")
            df = pd.read_csv(os.path.join(DATA_DIR, fname), parse_dates=["time"])
            df = df.sort_values("time").reset_index(drop=True)
            symbols_data[symbol] = df
            print(f"  Loaded {symbol}: {len(df)} rows, {df['time'].iloc[0].date()} to {df['time'].iloc[-1].date()}")
    return symbols_data

def compute_all_indicators(data):
    all_periods = sorted(set(FAST_PERIODS + SLOW_PERIODS))
    for symbol, df in data.items():
        close = df["close"].values
        high = df["high"].values
        low = df["low"].values
        for p in all_periods:
            df[f"EMA_{p}"] = pd.Series(close).ewm(span=p, adjust=False).mean().values
        tr = np.maximum(high - low,
                        np.maximum(np.abs(high - np.roll(close, 1)),
                                   np.abs(low - np.roll(close, 1))))
        tr[0] = high[0] - low[0]
        df["ATR14"] = pd.Series(tr).ewm(span=14, adjust=False).mean().values
        data[symbol] = df

def backtest_symbol(df, fast_period, slow_period, use_sl_tp, atr_mult_sl, atr_mult_tp):
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    dates = df["time"].values
    ema_fast = df[f"EMA_{fast_period}"].values
    ema_slow = df[f"EMA_{slow_period}"].values
    atr = df["ATR14"].values
    n = len(df)
    start_idx = max(fast_period, slow_period, 14)

    capital = INITIAL_CAPITAL
    trades = []
    equity_values = np.full(n, np.nan)

    in_pos = False
    pos_type = 0
    entry_price = 0.0
    entry_capital_val = 0.0
    shares = 0.0
    sl_price = 0.0
    tp_price = 0.0
    entry_idx = 0
    prev_signal = 0

    for i in range(n):
        if i < start_idx:
            equity_values[i] = capital
            continue

        price = closes[i]
        signal = 1 if ema_fast[i] > ema_slow[i] else -1
        sig_changed = (signal != prev_signal) and (prev_signal != 0)
        prev_signal = signal

        if not in_pos:
            if sig_changed or (i == start_idx):
                pos_type = signal
                in_pos = True
                entry_capital_val = capital
                entry_idx = i

                if pos_type == 1:
                    entry_price = price * (1 + SLIPPAGE_RATE)
                    commission = entry_capital_val * COMMISSION_RATE
                    shares = (entry_capital_val - commission) / entry_price
                else:
                    entry_price = price * (1 - SLIPPAGE_RATE)
                    commission = entry_capital_val * COMMISSION_RATE
                    shares = (entry_capital_val - commission) / entry_price

                if use_sl_tp:
                    if pos_type == 1:
                        sl_price = entry_price - atr_mult_sl * atr[i]
                        tp_price = entry_price + atr_mult_tp * atr[i]
                    else:
                        sl_price = entry_price + atr_mult_sl * atr[i]
                        tp_price = entry_price - atr_mult_tp * atr[i]
        else:
            exit_trade = False
            exit_price = price
            exit_on_sl_tp = False

            if use_sl_tp:
                if pos_type == 1:
                    if lows[i] <= sl_price:
                        exit_trade = True
                        exit_price = sl_price
                        exit_on_sl_tp = True
                    elif highs[i] >= tp_price:
                        exit_trade = True
                        exit_price = tp_price
                        exit_on_sl_tp = True
                else:
                    if highs[i] >= sl_price:
                        exit_trade = True
                        exit_price = sl_price
                        exit_on_sl_tp = True
                    elif lows[i] <= tp_price:
                        exit_trade = True
                        exit_price = tp_price
                        exit_on_sl_tp = True

            if not exit_trade and sig_changed and signal != pos_type:
                exit_trade = True
                exit_price = price

            if exit_trade:
                if pos_type == 1:
                    exit_price_adj = exit_price * (1 - SLIPPAGE_RATE)
                    gross = shares * exit_price_adj
                    exit_comm = gross * COMMISSION_RATE
                    capital = gross - exit_comm
                else:
                    exit_price_adj = exit_price * (1 + SLIPPAGE_RATE)
                    cost = shares * exit_price_adj
                    exit_comm = cost * COMMISSION_RATE
                    capital = entry_capital_val + (entry_price - exit_price_adj) * shares - exit_comm

                pnl_pct = (capital / entry_capital_val - 1) * 100
                trades.append({
                    "type": "long" if pos_type == 1 else "short",
                    "entry_price": float(entry_price),
                    "exit_price": float(exit_price_adj),
                    "entry_date": str(dates[entry_idx]),
                    "exit_date": str(dates[i]),
                    "pnl": float(capital - entry_capital_val),
                    "pnl_pct": float(pnl_pct),
                })

                in_pos = False

                if sig_changed and signal != pos_type:
                    pos_type = signal
                    in_pos = True
                    entry_capital_val = capital
                    entry_idx = i
                    if pos_type == 1:
                        entry_price = price * (1 + SLIPPAGE_RATE)
                        commission = entry_capital_val * COMMISSION_RATE
                        shares = (entry_capital_val - commission) / entry_price
                    else:
                        entry_price = price * (1 - SLIPPAGE_RATE)
                        commission = entry_capital_val * COMMISSION_RATE
                        shares = (entry_capital_val - commission) / entry_price
                    if use_sl_tp:
                        if pos_type == 1:
                            sl_price = entry_price - atr_mult_sl * atr[i]
                            tp_price = entry_price + atr_mult_tp * atr[i]
                        else:
                            sl_price = entry_price + atr_mult_sl * atr[i]
                            tp_price = entry_price - atr_mult_tp * atr[i]

        if in_pos:
            if pos_type == 1:
                equity_values[i] = shares * price
            else:
                equity_values[i] = entry_capital_val + (entry_price - price) * shares
        else:
            equity_values[i] = capital

    if in_pos:
        i = n - 1
        price = closes[-1]
        if pos_type == 1:
            exit_price_adj = price * (1 - SLIPPAGE_RATE)
            gross = shares * exit_price_adj
            exit_comm = gross * COMMISSION_RATE
            capital = gross - exit_comm
        else:
            exit_price_adj = price * (1 + SLIPPAGE_RATE)
            cost = shares * exit_price_adj
            exit_comm = cost * COMMISSION_RATE
            capital = entry_capital_val + (entry_price - exit_price_adj) * shares - exit_comm

        pnl_pct = (capital / entry_capital_val - 1) * 100
        trades.append({
            "type": "long" if pos_type == 1 else "short",
            "entry_price": float(entry_price),
            "exit_price": float(exit_price_adj),
            "entry_date": str(dates[entry_idx]),
            "exit_date": str(dates[i]),
            "pnl": float(capital - entry_capital_val),
            "pnl_pct": float(pnl_pct),
        })
        equity_values[i] = capital

    return capital, trades, pd.DataFrame({"time": dates, "equity": equity_values})

def compute_portfolio_metrics(all_symbol_results):
    all_trades = []
    combined_equity = None

    for symbol, (final_cap, trades, eq_df) in all_symbol_results.items():
        all_trades.extend([{**t, "symbol": symbol} for t in trades])
        if combined_equity is None:
            combined_equity = eq_df[["time", "equity"]].rename(columns={"equity": symbol})
        else:
            combined_equity = combined_equity.merge(
                eq_df[["time", "equity"]].rename(columns={"equity": symbol}),
                on="time", how="outer"
            )

    combined_equity = combined_equity.sort_values("time").ffill().bfill()
    eq_cols = [c for c in combined_equity.columns if c != "time"]
    combined_equity["portfolio"] = combined_equity[eq_cols].sum(axis=1)
    port = combined_equity["portfolio"].values

    total_initial = INITIAL_CAPITAL * len(all_symbol_results)
    total_final = port[-1]
    total_return = (total_final / total_initial - 1) * 100

    n_trades = len(all_trades)
    win_trades = [t for t in all_trades if t["pnl"] > 0]
    loss_trades = [t for t in all_trades if t["pnl"] <= 0]
    win_rate = len(win_trades) / n_trades * 100 if n_trades > 0 else 0
    gross_profit = sum(t["pnl"] for t in win_trades)
    gross_loss = abs(sum(t["pnl"] for t in loss_trades))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (gross_profit if gross_profit > 0 else 0)

    eq_series = pd.Series(port, index=pd.to_datetime(combined_equity["time"]))
    daily_rets = eq_series.pct_change().dropna()

    monthly_rets = []
    for ym, grp in daily_rets.groupby(daily_rets.index.to_period("M")):
        if len(grp) > 0:
            monthly_ret = (1 + grp).prod() - 1
            monthly_rets.append(monthly_ret)

    avg_monthly_return = float(np.mean(monthly_rets)) * 100 if monthly_rets else 0
    monthly_std = float(np.std(monthly_rets, ddof=1)) if len(monthly_rets) > 1 else 1e-6
    sharpe = float(np.mean(monthly_rets) / monthly_std * np.sqrt(12)) if monthly_std > 1e-10 else 0

    peak = np.maximum.accumulate(port)
    dd = (port - peak) / peak
    max_dd = float(np.min(dd)) * 100

    return {
        "total_return_pct": round(total_return, 2),
        "avg_monthly_return_pct": round(avg_monthly_return, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "total_trades": n_trades,
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(profit_factor, 2),
        "final_portfolio": round(total_final, 2),
        "initial_portfolio": round(total_initial, 2),
    }, all_trades, combined_equity

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 80)
    print("  EMA CROSSOVER OPTIMIZATION — Grid Search")
    print("=" * 80)

    print("\nLoading daily data...")
    all_data = load_all_data()
    symbols = sorted(all_data.keys())
    print(f"\nLoaded {len(symbols)} symbols: {', '.join(symbols)}")

    print("\nPre-computing EMA indicators for all periods...")
    compute_all_indicators(all_data)
    print("Done.")

    param_grid = list(itertools.product(
        FAST_PERIODS, SLOW_PERIODS, USE_SL_TP_OPTIONS,
        ATR_MULT_SL_OPTIONS, ATR_MULT_TP_OPTIONS
    ))

    valid_configs = []
    for fast, slow, use_sl, atr_sl, atr_tp in param_grid:
        if fast >= slow:
            continue
        if fast / slow > 0.8:
            continue
        valid_configs.append({
            "fast_period": fast,
            "slow_period": slow,
            "use_sl_tp": use_sl,
            "atr_mult_sl": atr_sl,
            "atr_mult_tp": atr_tp,
        })

    print(f"\nTotal parameter combinations: {len(param_grid)}")
    print(f"Valid combinations (fast < slow, ratio <= 0.8): {len(valid_configs)}")

    all_results = []
    total_combos = len(valid_configs)
    start_time = datetime.now()

    for idx, config in enumerate(valid_configs):
        fast = config["fast_period"]
        slow = config["slow_period"]
        use_sl = config["use_sl_tp"]
        atr_sl = config["atr_mult_sl"]
        atr_tp = config["atr_mult_tp"]

        symbol_results = {}
        for symbol in symbols:
            df = all_data[symbol]
            fin_cap, trades, eq_df = backtest_symbol(
                df, fast, slow, use_sl, atr_sl, atr_tp
            )
            symbol_results[symbol] = (fin_cap, trades, eq_df)

        metrics, all_trades, combined_eq = compute_portfolio_metrics(symbol_results)

        result_entry = {
            **config,
            **metrics,
            "per_symbol": {
                sym: {
                    "final_capital": round(symbol_results[sym][0], 2),
                    "return_pct": round((symbol_results[sym][0] / INITIAL_CAPITAL - 1) * 100, 2),
                    "trades": len(symbol_results[sym][1]),
                }
                for sym in symbols
            },
        }
        all_results.append(result_entry)

        if (idx + 1) % 50 == 0 or idx == 0 or idx == total_combos - 1:
            elapsed = (datetime.now() - start_time).total_seconds()
            pct = (idx + 1) / total_combos * 100
            print(f"  Progress: {idx + 1}/{total_combos} ({pct:.1f}%) | "
                  f"Elapsed: {elapsed:.1f}s | Config: F{fast} S{slow} "
                  f"{'SL/TP' if use_sl else 'NoSL'}"
                  f"{' [ATRsl=' + str(atr_sl) + ' TP=' + str(atr_tp) + ']' if use_sl else ''} "
                  f"| Ret: {metrics['total_return_pct']:+.2f}% "
                  f"Sharpe: {metrics['sharpe_ratio']:.3f}")

    def dedup(results):
        seen = set()
        deduped = []
        for r in results:
            key = (r["fast_period"], r["slow_period"], r["use_sl_tp"],
                   r["atr_mult_sl"] if r["use_sl_tp"] else 0,
                   r["atr_mult_tp"] if r["use_sl_tp"] else 0)
            if key not in seen:
                seen.add(key)
                deduped.append(r)
        return deduped

    def print_results(results, title, top_n, sort_key, show_per_symbol=False):
        sorted_res = sorted(results, key=lambda r: r[sort_key], reverse=True)
        deduped = dedup(sorted_res)[:top_n]
        print("\n" + "=" * 80)
        print(f"  TOP {top_n} CONFIGURATIONS — SORTED BY {sort_key.upper().replace('_', ' ')}")
        print("=" * 80)
        hdr = f"  {'#':>3} {'Fast':>4} {'Slow':>4} {'SL/TP':<5} {'ATRsl':>5} {'ATRtp':>5} {'Return':>7} {'Monthly':>7} {'Sharpe':>6} {'DD':>6} {'Trades':>5} {'Win%':>5} {'ProfitF':>6}"
        print(hdr)
        print("  " + "-" * len(hdr))
        for i, r in enumerate(deduped):
            sl_flag = "Y" if r["use_sl_tp"] else "N"
            print(f"  {i+1:>3} {r['fast_period']:>4d} {r['slow_period']:>4d} "
                  f"{sl_flag:<5} {r['atr_mult_sl'] if r['use_sl_tp'] else '-':>5} "
                  f"{r['atr_mult_tp'] if r['use_sl_tp'] else '-':>5} "
                  f"{r['total_return_pct']:>+6.2f}% {r['avg_monthly_return_pct']:>+6.2f}% "
                  f"{r['sharpe_ratio']:>6.3f} {r['max_drawdown_pct']:>5.2f}% "
                  f"{r['total_trades']:>5d} {r['win_rate_pct']:>4.1f}% "
                  f"{r['profit_factor']:>6.2f}")
            if show_per_symbol:
                print(f"\n  Per-symbol breakdown for #{i+1}:")
                print(f"  {'Symbol':>6} {'FinalCap':>10} {'Return':>8} {'Trades':>6}")
                print(f"  {'-' * 32}")
                for sym, sinfo in sorted(r["per_symbol"].items()):
                    print(f"  {sym:>6} {sinfo['final_capital']:>10.2f} {sinfo['return_pct']:>+7.2f}% {sinfo['trades']:>6d}")
                print()

    print_results(all_results, "TOTAL RETURN", 20, "total_return_pct")
    print_results(all_results, "SHARPE RATIO", 10, "sharpe_ratio")
    print_results(all_results, "MONTHLY RETURN", 5, "avg_monthly_return_pct", show_per_symbol=True)

    all_results.sort(key=lambda r: r["total_return_pct"], reverse=True)

    save_data = {
        "optimization_params": {
            "fast_periods": FAST_PERIODS,
            "slow_periods": SLOW_PERIODS,
            "use_sl_tp_options": USE_SL_TP_OPTIONS,
            "atr_mult_sl_options": ATR_MULT_SL_OPTIONS,
            "atr_mult_tp_options": ATR_MULT_TP_OPTIONS,
            "initial_capital_per_symbol": INITIAL_CAPITAL,
            "commission_rate": COMMISSION_RATE,
            "slippage_rate": SLIPPAGE_RATE,
        },
        "top_by_return": [
            {k: r[k] for k in r if k != "per_symbol"}
            for r in sorted(all_results, key=lambda x: x["total_return_pct"], reverse=True)[:20]
        ],
        "top_by_sharpe": [
            {k: r[k] for k in r if k != "per_symbol"}
            for r in sorted(all_results, key=lambda x: x["sharpe_ratio"], reverse=True)[:20]
        ],
        "top_by_monthly": [
            {k: r[k] for k in r if k != "per_symbol"}
            for r in sorted(all_results, key=lambda x: x["avg_monthly_return_pct"], reverse=True)[:20]
        ],
        "all_results": [
            {k: r[k] for k in r if k != "per_symbol"}
            for r in all_results
        ],
    }

    save_path = os.path.join(RESULTS_DIR, "optimization_results.json")
    with open(save_path, "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\nResults saved to {save_path}")
    print(f"Total time: {(datetime.now() - start_time).total_seconds():.1f}s")

if __name__ == "__main__":
    main()
