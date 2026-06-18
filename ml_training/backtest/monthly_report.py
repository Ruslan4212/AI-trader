import os, sys, json, numpy as np, pandas as pd, yaml, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.moex_loader import load_data, generate_synthetic_data
from data.features import prepare_features, get_feature_columns, create_target
from backtest.backtest_engine import BacktestEngine

def compute_monthly_with_positions(engine, all_dates):
    """Compute monthly breakdown including unrealized P&L from open positions."""
    equity_points = engine.equity_curve
    if not equity_points:
        return {}

    eq_df = pd.DataFrame(equity_points)
    eq_df["time"] = pd.to_datetime(eq_df["time"])
    eq_df["month"] = eq_df["time"].dt.to_period("M")

    # Get trade data
    trades = engine.trades
    trade_data = []
    for t in trades:
        ts = pd.to_datetime(t.timestamp) if not isinstance(t.timestamp, pd.Timestamp) else t.timestamp
        trade_data.append({
            "time": ts,
            "symbol": t.symbol,
            "side": t.side,
            "pnl": t.pnl,
            "quantity": t.quantity,
            "price": t.price,
        })
    trade_df = pd.DataFrame(trade_data) if trade_data else pd.DataFrame()

    all_months = pd.period_range("2026-01", "2026-12", freq="M")
    monthly = {}

    prev_equity = engine.initial_capital

    for m in all_months:
        meq = eq_df[eq_df["month"] == m]
        mt = trade_df[trade_df["time"].dt.to_period("M") == m] if not trade_df.empty else pd.DataFrame()

        if not meq.empty:
            start_eq = meq.iloc[0]["equity"]
            end_eq = meq.iloc[-1]["equity"]
            max_eq = meq["equity"].max()
            min_eq = meq["equity"].min()
            peak = meq["equity"].cummax()
            dd = ((meq["equity"] - peak) / peak * 100).min()
        else:
            start_eq = prev_equity
            end_eq = prev_equity
            max_eq = prev_equity
            min_eq = prev_equity
            dd = 0.0

        # Closed trades (sell side with realized P&L)
        sells = mt[mt["side"] == "sell"] if not mt.empty else pd.DataFrame()
        num_trades = len(sells)
        gross_profit = sells[sells["pnl"] > 0]["pnl"].sum() if num_trades > 0 else 0.0
        gross_loss = sells[sells["pnl"] < 0]["pnl"].sum() if num_trades > 0 else 0.0
        realized_pnl = gross_profit + gross_loss

        win_rate = 0.0
        if num_trades > 0:
            win_rate = len(sells[sells["pnl"] > 0]) / num_trades * 100

        net_change = end_eq - start_eq
        unrealized_pnl = net_change - realized_pnl

        monthly[m] = {
            "month": str(m),
            "starting_equity": round(start_eq, 2),
            "ending_equity": round(end_eq, 2),
            "net_change": round(net_change, 2),
            "return_pct": round((net_change / start_eq) * 100, 2) if start_eq > 0 else 0.0,
            "closed_trades": num_trades,
            "realized_pnl": round(realized_pnl, 2),
            "unrealized_pnl": round(unrealized_pnl, 2),
            "gross_profit": round(gross_profit, 2),
            "gross_loss": round(abs(gross_loss), 2),
            "max_drawdown_pct": round(dd, 2),
            "win_rate_pct": round(win_rate, 1),
            "max_equity": round(max_eq, 2),
            "min_equity": round(min_eq, 2),
        }
        prev_equity = end_eq

    return monthly


def main():
    with open("configs/train_config.yaml") as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print("AI Quant Trading Platform — 2026 Monthly P&L Backtest")
    print("=" * 60)
    print(f"Initial Capital: {config['backtest']['initial_capital']} RUB")
    print(f"Commission: {config['backtest']['commission_rate']*100:.3f}%")
    print("=" * 60)

    # Load full dataset (2023-2026) so features compute correctly
    print("\nLoading full synthetic dataset (2023-2026)...")
    df = load_data(use_synthetic=True)
    print(f"Total rows: {len(df)}")

    # Compute features on FULL data to avoid NaN from lookback windows
    print("Computing features on full dataset...")
    df = prepare_features(df)
    df = df.dropna()
    print(f"After features/dropna: {len(df)} rows")

    # Now slice to 2026 only
    test_df = df[(df["time"] >= config["backtest"]["start"]) &
                 (df["time"] <= config["backtest"]["end"])].copy()
    print(f"2026 trading rows: {len(test_df)}")
    date_range = sorted(test_df["time"].unique())
    print(f"Trading days: {len(date_range)} ({date_range[0]} to {date_range[-1]})")

    # Generate mock predictions
    feature_cols = get_feature_columns()
    X_test = test_df[feature_cols].values
    np.random.seed(42)
    predictions = np.random.uniform(0.3, 0.7, len(X_test))

    # Run backtest
    print("Running backtest...")
    engine = BacktestEngine(config)
    results = engine.run(test_df, test_df, predictions)

    # Monthly breakdown
    monthly = compute_monthly_with_positions(engine, date_range)

    # Buy & Hold per symbol
    symbols = sorted(test_df["symbol"].unique())
    bh_returns = {}
    for symbol in symbols:
        sym_data = test_df[test_df["symbol"] == symbol].sort_values("time")
        if len(sym_data) > 1:
            bh = (sym_data["close"].iloc[-1] / sym_data["close"].iloc[0] - 1) * 100
            bh_returns[symbol] = round(bh, 2)

    # Print monthly table
    print("\n" + "=" * 155)
    print("MONTHLY PROFIT & LOSS BREAKDOWN — 2026")
    print("=" * 155)
    header = (
        f"{'Month':<10} {'Start Eq':>10} {'End Eq':>10} {'Change':>10} {'Return':>8} "
        f"{'Trades':>7} {'Realized':>10} {'Unrealized':>12} {'Gross P':>10} {'Gross L':>10} "
        f"{'Max DD':>8} {'Win%':>7}"
    )
    print(header)
    print("-" * 155)

    annual_start = list(monthly.values())[0]["starting_equity"] if monthly else engine.initial_capital
    annual_end = list(monthly.values())[-1]["ending_equity"] if monthly else engine.initial_capital
    annual_trades = 0
    annual_realized = 0.0
    annual_unrealized = 0.0
    annual_gp = 0.0
    annual_gl = 0.0
    annual_dd = 0.0

    for m in sorted(monthly.keys()):
        d = monthly[m]
        print(
            f"{d['month']:<10} {d['starting_equity']:>10.2f} {d['ending_equity']:>10.2f} "
            f"{d['net_change']:>+10.2f} {d['return_pct']:>+7.2f}% "
            f"{d['closed_trades']:>7d} {d['realized_pnl']:>+10.2f} {d['unrealized_pnl']:>+11.2f} "
            f"{d['gross_profit']:>10.2f} {d['gross_loss']:>10.2f} {d['max_drawdown_pct']:>7.2f}% {d['win_rate_pct']:>6.1f}%"
        )
        annual_trades += d["closed_trades"]
        annual_realized += d["realized_pnl"]
        annual_unrealized += d["unrealized_pnl"]
        annual_gp += d["gross_profit"]
        annual_gl += d["gross_loss"]

    print("-" * 155)
    annual_return = ((annual_end - annual_start) / annual_start) * 100 if annual_start > 0 else 0
    print(
        f"{'ANNUAL':<10} {annual_start:>10.2f} {annual_end:>10.2f} "
        f"{annual_end - annual_start:>+10.2f} {annual_return:>+7.2f}% "
        f"{annual_trades:>7d} {annual_realized:>+10.2f} {annual_unrealized:>+11.2f} "
        f"{annual_gp:>10.2f} {annual_gl:>10.2f} {'':>8} {'':>6}"
    )
    print("=" * 155)

    # Comparison table
    print("\n" + "=" * 60)
    print("AI TRADER vs BUY & HOLD — 2026")
    print("=" * 60)
    ai_return = results["total_return_pct"]
    print(f"{'Symbol':<10} {'Buy & Hold':>12} {'AI Trader':>12} {'Advantage':>12}")
    print("-" * 46)
    for symbol in sorted(bh_returns.keys()):
        bh = bh_returns[symbol]
        print(f"{symbol:<10} {bh:>11.2f}% {ai_return:>11.2f}% {ai_return - bh:>11.2f}%")
    print("-" * 46)
    avg_bh = np.mean(list(bh_returns.values()))
    print(f"{'AVERAGE':<10} {avg_bh:>11.2f}% {ai_return:>11.2f}% {ai_return - avg_bh:>11.2f}%")
    print("=" * 46)

    # Key metrics
    print("\n" + "=" * 55)
    print("KEY METRICS (Annual)")
    print("=" * 55)
    km = [
        ("Initial Capital", f"{config['backtest']['initial_capital']:,.2f} RUB"),
        ("Final Equity", f"{results['final_equity']:,.2f} RUB"),
        ("Total Return", f"{results['total_return_pct']:+.2f}%"),
        ("CAGR", f"{results['cagr_pct']:+.2f}%"),
        ("Sharpe Ratio", f"{results['sharpe_ratio']:.3f}"),
        ("Sortino Ratio", f"{results['sortino_ratio']:.3f}"),
        ("Max Drawdown", f"{results['max_drawdown_pct']:.2f}%"),
        ("Win Rate", f"{results['win_rate_pct']:.1f}%"),
        ("Profit Factor", f"{results['profit_factor']:.2f}"),
        ("Total Trades", f"{results['total_trades']}"),
        ("Avg B&H Return", f"{avg_bh:.2f}%"),
        ("AI Advantage", f"{ai_return - avg_bh:+.2f}%"),
    ]
    for label, val in km:
        print(f"  {label:<22} {val}")

    # Save detailed results
    enhanced = {
        "monthly": {str(m): monthly[m] for m in sorted(monthly.keys())},
        "annual": {
            "initial_capital": config["backtest"]["initial_capital"],
            "final_equity": results["final_equity"],
            "total_return_pct": results["total_return_pct"],
            "cagr_pct": results["cagr_pct"],
            "sharpe_ratio": results["sharpe_ratio"],
            "sortino_ratio": results["sortino_ratio"],
            "max_drawdown_pct": results["max_drawdown_pct"],
            "win_rate_pct": results["win_rate_pct"],
            "profit_factor": results["profit_factor"],
            "total_trades": results["total_trades"],
        },
        "buy_and_hold": bh_returns,
        "avg_buy_and_hold_return_pct": round(avg_bh, 2),
        "ai_advantage_pct": round(ai_return - avg_bh, 2),
    }
    os.makedirs("results", exist_ok=True)
    with open("results/backtest_2026_monthly.json", "w") as f:
        json.dump(enhanced, f, indent=2, default=str)
    print(f"\nDetailed results saved to results/backtest_2026_monthly.json")


if __name__ == "__main__":
    main()
