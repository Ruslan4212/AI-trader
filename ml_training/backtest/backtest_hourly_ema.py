#!/usr/bin/env python3
import os, sys, numpy as np, pandas as pd
import warnings
warnings.filterwarnings("ignore")

DATA_FILES = {
    "training": "ml_training/data/raw/moex_10min_2023_2025.parquet",
    "test": "ml_training/data/raw/moex_10min_2026.parquet",
}
INITIAL_CAPITAL = 20000.0
COMMISSION_RATE = 0.0005
SLIPPAGE_RATE = 0.001

FAST = 12
SLOW = 120

AGGREGATIONS = {
    "1hour": {"rule": "1h", "label": "1H"},
    "15min": {"rule": "15min", "label": "15min"},
}


def aggregate_ohlcv(df, rule):
    df = df.sort_values("time")
    df = df.set_index("time")
    resampled = df.resample(rule, closed="left", label="left")
    agg = pd.DataFrame()
    agg["open"] = resampled["open"].first()
    agg["high"] = resampled["high"].max()
    agg["low"] = resampled["low"].min()
    agg["close"] = resampled["close"].last()
    agg["volume"] = resampled["volume"].sum()
    agg = agg.dropna(subset=["open"]).reset_index()
    agg.rename(columns={"index": "time"}, inplace=True)
    return agg


def compute_ema(values, period):
    return pd.Series(values).ewm(span=period, adjust=False).mean().values


def backtest_ema(df, fast, slow, capital, commission, slippage):
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    dates = df["time"].values
    n = len(df)

    ema_fast = compute_ema(closes, fast)
    ema_slow = compute_ema(closes, slow)
    start_idx = max(fast, slow)

    trades = []
    equity_values = np.full(n, np.nan)

    in_pos = False
    pos_type = 0
    entry_price = 0.0
    entry_capital = 0.0
    shares = 0.0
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
                entry_capital = capital
                entry_idx = i

                if pos_type == 1:
                    entry_price = price * (1 + slippage)
                    commission_cost = entry_capital * commission
                    shares = (entry_capital - commission_cost) / entry_price
                else:
                    entry_price = price * (1 - slippage)
                    commission_cost = entry_capital * commission
                    shares = (entry_capital - commission_cost) / entry_price
        else:
            exit_trade = False
            exit_price = price

            if sig_changed and signal != pos_type:
                exit_trade = True
                exit_price = price

            if exit_trade:
                if pos_type == 1:
                    exit_price_adj = exit_price * (1 - slippage)
                    gross = shares * exit_price_adj
                    exit_comm = gross * commission
                    capital = gross - exit_comm
                else:
                    exit_price_adj = exit_price * (1 + slippage)
                    cost = shares * exit_price_adj
                    exit_comm = cost * commission
                    capital = entry_capital + (entry_price - exit_price_adj) * shares - exit_comm

                pnl_pct = (capital / entry_capital - 1) * 100
                trades.append({
                    "type": "long" if pos_type == 1 else "short",
                    "entry_price": float(entry_price),
                    "exit_price": float(exit_price_adj),
                    "entry_date": str(dates[entry_idx]),
                    "exit_date": str(dates[i]),
                    "pnl": float(capital - entry_capital),
                    "pnl_pct": float(pnl_pct),
                })
                in_pos = False

                if sig_changed and signal != pos_type:
                    pos_type = signal
                    in_pos = True
                    entry_capital = capital
                    entry_idx = i
                    if pos_type == 1:
                        entry_price = price * (1 + slippage)
                        commission_cost = entry_capital * commission
                        shares = (entry_capital - commission_cost) / entry_price
                    else:
                        entry_price = price * (1 - slippage)
                        commission_cost = entry_capital * commission
                        shares = (entry_capital - commission_cost) / entry_price

        if in_pos:
            if pos_type == 1:
                equity_values[i] = shares * price
            else:
                equity_values[i] = entry_capital + (entry_price - price) * shares
        else:
            equity_values[i] = capital

    if in_pos:
        i = n - 1
        price = closes[-1]
        if pos_type == 1:
            exit_price_adj = price * (1 - slippage)
            gross = shares * exit_price_adj
            exit_comm = gross * commission
            capital = gross - exit_comm
        else:
            exit_price_adj = price * (1 + slippage)
            cost = shares * exit_price_adj
            exit_comm = cost * commission
            capital = entry_capital + (entry_price - exit_price_adj) * shares - exit_comm

        pnl_pct = (capital / entry_capital - 1) * 100
        trades.append({
            "type": "long" if pos_type == 1 else "short",
            "entry_price": float(entry_price),
            "exit_price": float(exit_price_adj),
            "entry_date": str(dates[entry_idx]),
            "exit_date": str(dates[i]),
            "pnl": float(capital - entry_capital),
            "pnl_pct": float(pnl_pct),
        })
        equity_values[i] = capital

    return capital, trades, pd.DataFrame({"time": dates, "equity": equity_values})


def compute_metrics(symbol_results, init_capital_per_sym):
    all_trades = []
    combined_equity = None

    for symbol, (final_cap, trades, eq_df) in symbol_results.items():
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

    total_initial = init_capital_per_sym * len(symbol_results)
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


def run_test(label, df_10min, agg_cfg, symbols_subset=None):
    rule = agg_cfg["rule"]
    rule_label = agg_cfg["label"]
    print(f"\n{'='*80}")
    print(f"  EMA({FAST},{SLOW}) on {label.upper()} — Aggregated to {rule_label}")
    print(f"{'='*80}")
    print(f"  Commission: {COMMISSION_RATE*100:.2f}% | Slippage: {SLIPPAGE_RATE*100:.1f}%")
    print(f"  Capital per symbol: ${INITIAL_CAPITAL:,.0f}")

    symbols = df_10min["symbol"].unique()
    if symbols_subset:
        symbols = [s for s in symbols if s in symbols_subset]
    symbols = sorted(symbols)

    print(f"  Symbols: {', '.join(symbols)}")

    symbol_results = {}
    for sym in symbols:
        sym_df = df_10min[df_10min["symbol"] == sym].copy()
        if len(sym_df) < 10:
            continue
        agg_df = aggregate_ohlcv(sym_df, rule)
        print(f"  {sym}: {len(sym_df)} 10-min bars -> {len(agg_df)} {rule_label} bars "
              f"({agg_df['time'].iloc[0].date()} to {agg_df['time'].iloc[-1].date()})")
        fin_cap, trades, eq_df = backtest_ema(
            agg_df, FAST, SLOW, INITIAL_CAPITAL, COMMISSION_RATE, SLIPPAGE_RATE
        )
        ret_pct = (fin_cap / INITIAL_CAPITAL - 1) * 100
        print(f"    -> Final: ${fin_cap:,.2f} ({ret_pct:+.2f}%) | Trades: {len(trades)}")
        symbol_results[sym] = (fin_cap, trades, eq_df)

    metrics, all_trades, combined_eq = compute_metrics(symbol_results, INITIAL_CAPITAL)
    print(f"\n  {'='*50}")
    print(f"  PORTFOLIO RESULTS ({label.upper()} - {rule_label})")
    print(f"  {'='*50}")
    print(f"  Total Return:      {metrics['total_return_pct']:>+8.2f}%")
    print(f"  Avg Monthly Return:{metrics['avg_monthly_return_pct']:>+8.2f}%")
    print(f"  Sharpe Ratio:      {metrics['sharpe_ratio']:>8.3f}")
    print(f"  Max Drawdown:      {metrics['max_drawdown_pct']:>8.2f}%")
    print(f"  Total Trades:      {metrics['total_trades']:>8d}")
    print(f"  Win Rate:          {metrics['win_rate_pct']:>8.1f}%")
    print(f"  Profit Factor:     {metrics['profit_factor']:>8.2f}")
    print(f"  Initial Portfolio: ${metrics['initial_portfolio']:>10,.2f}")
    print(f"  Final Portfolio:   ${metrics['final_portfolio']:>10,.2f}")

    if all_trades:
        print(f"\n  Top 5 Trades:")
        sorted_trades = sorted(all_trades, key=lambda t: abs(t["pnl_pct"]), reverse=True)[:5]
        for t in sorted_trades:
            print(f"    {t['symbol']:>6} {t['type']:>5} | "
                  f"Entry: ${t['entry_price']:<8.2f} Exit: ${t['exit_price']:<8.2f} | "
                  f"PnL: ${t['pnl']:<+8.2f} ({t['pnl_pct']:<+6.2f}%) | "
                  f"{t['entry_date']} -> {t['exit_date']}")

    return metrics, symbol_results


def main():
    print("=" * 80)
    print("  EMA CROSSOVER ON AGGREGATED 10-MIN MOEX DATA")
    print(f"  Strategy: EMA Fast={FAST}, EMA Slow={SLOW}")
    print("=" * 80)

    # Load data
    for period_name, path in DATA_FILES.items():
        if not os.path.exists(path):
            print(f"ERROR: {path} not found!")
            sys.exit(1)

    print("\nLoading 10-min training data (2023-2025)...")
    df_train = pd.read_parquet(DATA_FILES["training"])
    print(f"  {len(df_train)} rows, symbols: {df_train['symbol'].nunique()}")
    print(f"  Time: {df_train['time'].min()} -> {df_train['time'].max()}")

    print("\nLoading 10-min test data (2026)...")
    df_test = pd.read_parquet(DATA_FILES["test"])
    print(f"  {len(df_test)} rows, symbols: {df_test['symbol'].nunique()}")
    print(f"  Time: {df_test['time'].min()} -> {df_test['time'].max()}")

    # Test aggregations
    for label, agg_cfg in AGGREGATIONS.items():
        print(f"\n{'#'*80}")
        print(f"  PERIOD: TRAINING (2023-2025)")
        run_test(f"training {label}", df_train, agg_cfg)

        print(f"\n{'#'*80}")
        print(f"  PERIOD: TEST (2026)")
        run_test(f"test {label}", df_test, agg_cfg)

    print(f"\n{'='*80}")
    print("  DONE")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
