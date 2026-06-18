import os, sys, numpy as np, pandas as pd
import warnings, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from backtest.backtest_engine_v2 import BacktestEngineV2

with open("configs/train_config.yaml") as f:
    config = yaml.safe_load(f)

test_df = pd.read_parquet("data/raw/moex_2026_full.parquet")
dates = sorted(test_df["time"].unique())
symbols = test_df["symbol"].unique()

class ConfigurableEngine(BacktestEngineV2):
    def __init__(self, config, risk_pct=0.02, max_pos_pct=0.15, sl_pct=0.03):
        super().__init__(config)
        self.risk_pct = risk_pct
        self.max_pos_pct = max_pos_pct
        self.sl_pct = sl_pct

    def calculate_position_size(self, symbol, price, side):
        risk_amount = self.equity * self.risk_pct
        stop_distance = price * self.sl_pct
        risk_based_qty = max(1, int(risk_amount / max(stop_distance, 1)))
        max_qty = int(self.equity * self.max_pos_pct / price)
        return min(risk_based_qty, max_qty)

configs_to_test = {
    "safe_2_15":  {"risk": 0.02, "max_pos": 0.15},
    "safe_2_25":  {"risk": 0.02, "max_pos": 0.25},
    "safe_1_10":  {"risk": 0.01, "max_pos": 0.10},
    "safe_2_100": {"risk": 0.02, "max_pos": 1.00},
    "original":   {"risk": 0.04, "max_pos": 1.00},
}

results_summary = {}
all_monthly = {}

for cfg_name, cfg_params in configs_to_test.items():
    print(f"\n{'='*80}")
    print(f"  CONFIG: {cfg_name}  |  risk={cfg_params['risk']*100:.0f}%  |  max_pos={cfg_params['max_pos']*100:.0f}%")
    print(f"{'='*80}")

    engine = ConfigurableEngine(
        config,
        risk_pct=cfg_params["risk"],
        max_pos_pct=cfg_params["max_pos"],
        sl_pct=0.03,
    )

    for i, date in enumerate(dates):
        day_data = test_df[test_df["time"] == date]
        if i > 0:
            engine.daily_pnl = 0
        market_prices = {row["symbol"]: float(row["close"]) for _, row in day_data.iterrows()}
        engine.update_positions(market_prices)

        for symbol in symbols:
            price = market_prices.get(symbol)
            if price is None:
                continue

            hist = test_df[test_df["symbol"] == symbol].sort_values("time")
            idx = hist[hist["time"] == date].index
            if len(idx) == 0:
                continue
            pidx = hist.index.get_loc(idx[0])
            if pidx < 50:
                continue

            closes = hist["close"].values[:pidx+1].astype(float)
            ema50 = pd.Series(closes).ewm(span=50).mean().iloc[-1]

            in_pos = symbol in engine.positions
            pos_type = engine.positions[symbol].type if in_pos else None

            if price > ema50 * 1.02 and (not in_pos or pos_type != "long"):
                if in_pos:
                    engine.execute_trade(symbol, "buy", engine.positions[symbol].quantity, price, timestamp=date)
                qty = engine.calculate_position_size(symbol, price, "buy")
                if qty > 0:
                    engine.execute_trade(symbol, "buy", qty, price, timestamp=date)
                    if symbol in engine.positions:
                        engine.positions[symbol].stop_loss = price * 0.97
                        engine.positions[symbol].take_profit = price * 1.12

            elif price < ema50 * 0.98 and (not in_pos or pos_type != "short"):
                if in_pos:
                    engine.execute_trade(symbol, "sell", engine.positions[symbol].quantity, price, timestamp=date)
                qty = engine.calculate_position_size(symbol, price, "sell")
                if qty > 0:
                    engine.execute_trade(symbol, "sell", qty, price, timestamp=date)
                    if symbol in engine.positions:
                        engine.positions[symbol].stop_loss = price * 1.03
                        engine.positions[symbol].take_profit = price * 0.88

        engine.equity_curve.append({
            "time": str(date.date()),
            "equity": round(engine.equity, 2),
            "cash": round(engine.cash, 2),
        })

    res = engine._compute_metrics(engine.equity_curve)

    print(f"  Total Return:    {res['total_return_pct']:>+10.2f}%")
    print(f"  Sharpe:          {res['sharpe_ratio']:>10.3f}")
    print(f"  Max DD:          {res['max_drawdown_pct']:>10.2f}%")
    print(f"  Win Rate:        {res['win_rate_pct']:>10.1f}%")
    print(f"  Profit Factor:   {res['profit_factor']:>10.2f}")
    print(f"  Total Trades:    {res['total_trades']:>10d}")
    print(f"  Final Equity:    {res['final_equity']:>10.2f}")

    results_summary[cfg_name] = {
        "total_return_pct": res["total_return_pct"],
        "sharpe_ratio": res["sharpe_ratio"],
        "max_drawdown_pct": res["max_drawdown_pct"],
        "win_rate_pct": res["win_rate_pct"],
        "profit_factor": res["profit_factor"],
        "total_trades": res["total_trades"],
        "final_equity": res["final_equity"],
    }

    eq_curve = res.get("equity_curve", [])
    monthly_data = {}
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    for point in eq_curve:
        dt = pd.to_datetime(point["time"])
        m = dt.month
        if m not in monthly_data:
            monthly_data[m] = {
                "month": month_names[m-1],
                "first": point["equity"],
                "last": point["equity"],
                "low": point["equity"],
                "high": point["equity"],
            }
        monthly_data[m]["last"] = point["equity"]
        monthly_data[m]["low"] = min(monthly_data[m]["low"], point["equity"])
        monthly_data[m]["high"] = max(monthly_data[m]["high"], point["equity"])

    monthly_results = []
    for m in sorted(monthly_data.keys()):
        md = monthly_data[m]
        ret = (md["last"] / md["first"] - 1) * 100
        monthly_results.append({
            "month": md["month"],
            "start_equity": round(md["first"], 2),
            "end_equity": round(md["last"], 2),
            "return_pct": round(ret, 2),
            "low": round(md["low"], 2),
            "high": round(md["high"], 2),
        })
    all_monthly[cfg_name] = monthly_results

    print(f"  Monthly:")
    print(f"  {'Month':<8} {'Start':>10} {'End':>10} {'Return':>8}")
    print(f"  {'-'*38}")
    for mr in monthly_results:
        print(f"  {mr['month']:<8} {mr['start_equity']:>10.2f} {mr['end_equity']:>10.2f} {mr['return_pct']:>+7.2f}%")

print(f"\n{'='*80}")
print(f"  SUMMARY TABLE")
print(f"{'='*80}")
print(f"  {'Config':<14} {'Return%':>8} {'Sharpe':>8} {'MaxDD%':>8} {'WinRate%':>9} {'ProfitF':>8} {'Trades':>7} {'FinalEq':>10}")
print(f"  {'-'*72}")
for cfg_name in configs_to_test:
    r = results_summary[cfg_name]
    print(f"  {cfg_name:<14} {r['total_return_pct']:>+7.2f}% {r['sharpe_ratio']:>7.3f} "
          f"{r['max_drawdown_pct']:>7.2f}% {r['win_rate_pct']:>8.1f}% {r['profit_factor']:>7.2f} "
          f"{r['total_trades']:>7d} {r['final_equity']:>10.2f}")

output = {
    "results": results_summary,
    "monthly": all_monthly,
}
os.makedirs("results", exist_ok=True)
with open("results/safe_strategy_results.json", "w") as f:
    json.dump(output, f, indent=2, default=str)
print(f"\n  Results saved to results/safe_strategy_results.json")
print(f"{'='*80}")
