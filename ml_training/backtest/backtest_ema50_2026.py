import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

print("=" * 70)
print("EMA50 Strategy Backtest - SBER 2026")
print("=" * 70)

# 1. Load 10-min data and aggregate to daily OHLCV
print("\nLoading 10-min data...")
hist_10min = pd.read_parquet("ml_training/data/raw/moex_10min_2023_2025.parquet")
test_10min = pd.read_parquet("ml_training/data/raw/moex_10min_2026.parquet")

sber_hist = hist_10min[hist_10min["symbol"] == "SBER"].copy()
sber_test = test_10min[test_10min["symbol"] == "SBER"].copy()

def agg_daily(df):
    df = df.set_index("time")
    daily = df.resample("D").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
    }).dropna()
    return daily

hist_daily = agg_daily(sber_hist)
test_daily = agg_daily(sber_test)

all_data = pd.concat([hist_daily, test_daily])
all_data = all_data[~all_data.index.duplicated(keep="last")].sort_index()

print(f"Combined daily bars: {len(all_data)} ({all_data.index[0].date()} to {all_data.index[-1].date()})")

# 2. Parameters
INITIAL_CAPITAL = 10000.0
COMMISSION_RATE = 0.0005
SLIPPAGE = 0.001
LONG_BUFFER = 1.02
SHORT_BUFFER = 0.98
EMA_SPAN = 50
STOP_LOSS = 0.03
TAKE_PROFIT = 0.05

start_date = pd.Timestamp("2026-01-01")
end_date = pd.Timestamp("2026-06-17")

# 3. Run backtest
prices = all_data["close"].values
dates = all_data.index
n = len(prices)

capital = INITIAL_CAPITAL
position = None
trades = []
equity_curve = []

for i in range(n):
    date = dates[i]
    price = float(prices[i])

    if i < EMA_SPAN:
        equity_curve.append({"time": date, "equity": capital})
        continue

    closes_series = pd.Series(prices[:i + 1])
    ema50 = float(closes_series.ewm(span=EMA_SPAN).mean().iloc[-1])

    in_period = start_date <= date <= end_date

    signal = None
    if in_period and price > ema50 * LONG_BUFFER:
        signal = "BUY"
    elif in_period and price < ema50 * SHORT_BUFFER:
        signal = "SELL"

    if position is None and signal == "BUY":
        entry_price = price * (1 + SLIPPAGE)
        entry_comm = capital * COMMISSION_RATE
        shares = (capital - entry_comm) / entry_price
        position = {
            "type": "long", "entry_price": entry_price, "shares": shares,
            "stop_loss": entry_price * (1 - STOP_LOSS),
            "take_profit": entry_price * (1 + TAKE_PROFIT),
            "entry_date": date, "entry_capital": capital,
        }
        capital = 0.0

    elif position is None and signal == "SELL":
        entry_price = price * (1 - SLIPPAGE)
        entry_comm = capital * COMMISSION_RATE
        shares = (capital - entry_comm) / entry_price
        position = {
            "type": "short", "entry_price": entry_price, "shares": shares,
            "stop_loss": entry_price * (1 + STOP_LOSS),
            "take_profit": entry_price * (1 - TAKE_PROFIT),
            "entry_date": date, "entry_capital": capital,
        }
        capital = 0.0

    elif position is not None:
        exit_trade = False
        if position["type"] == "long":
            if price <= position["stop_loss"] or price >= position["take_profit"]:
                exit_trade = True
            elif signal == "SELL":
                exit_trade = True
        else:
            if price >= position["stop_loss"] or price <= position["take_profit"]:
                exit_trade = True
            elif signal == "BUY":
                exit_trade = True

        if exit_trade:
            if position["type"] == "long":
                exit_price = price * (1 - SLIPPAGE)
                gross = position["shares"] * exit_price
                exit_comm = gross * COMMISSION_RATE
                net = gross - exit_comm
                capital = net
            else:
                exit_price = price * (1 + SLIPPAGE)
                cost = position["shares"] * exit_price
                exit_comm = cost * COMMISSION_RATE
                capital = position["entry_capital"] + (position["entry_price"] - exit_price) * position["shares"] - exit_comm

            pnl_pct = (capital / position["entry_capital"] - 1) * 100
            trades.append({
                "type": position["type"],
                "entry_price": position["entry_price"],
                "exit_price": exit_price,
                "entry_date": pd.Timestamp(position["entry_date"]),
                "exit_date": pd.Timestamp(date),
                "pnl": capital - position["entry_capital"],
                "pnl_pct": pnl_pct,
            })
            position = None

    if position:
        if position["type"] == "long":
            equity = position["shares"] * price
        else:
            equity = position["entry_capital"] + (position["entry_price"] - price) * position["shares"]
    else:
        equity = capital

    equity_curve.append({"time": date, "equity": equity})

# Close any open position at end
if position is not None:
    last_price = float(prices[-1])
    if position["type"] == "long":
        exit_price = last_price * (1 - SLIPPAGE)
        gross = position["shares"] * exit_price
        exit_comm = gross * COMMISSION_RATE
        net = gross - exit_comm
        capital = net
    else:
        exit_price = last_price * (1 + SLIPPAGE)
        cost = position["shares"] * exit_price
        exit_comm = cost * COMMISSION_RATE
        capital = position["entry_capital"] + (position["entry_price"] - exit_price) * position["shares"] - exit_comm

    pnl_pct = (capital / position["entry_capital"] - 1) * 100
    trades.append({
        "type": position["type"],
        "entry_price": position["entry_price"],
        "exit_price": exit_price,
        "entry_date": pd.Timestamp(position["entry_date"]),
        "exit_date": pd.Timestamp(dates[-1]),
        "pnl": capital - position["entry_capital"],
        "pnl_pct": pnl_pct,
    })
    position = None
    final_equity = capital
else:
    final_equity = capital

# 4. Compute metrics
total_return_pct = (final_equity / INITIAL_CAPITAL - 1) * 100

eq_df = pd.DataFrame(equity_curve).set_index("time")
eq_2026 = eq_df.loc[start_date:end_date, "equity"]

if len(eq_2026) > 1:
    daily_ret = eq_2026.pct_change().dropna()
else:
    daily_ret = pd.Series(dtype=float)

winning = [t for t in trades if t["pnl"] > 0]
losing = [t for t in trades if t["pnl"] <= 0]
gross_profit = sum(t["pnl"] for t in winning)
gross_loss = abs(sum(t["pnl"] for t in losing))
profit_factor = gross_profit / gross_loss if gross_loss > 0 else (gross_profit if gross_profit > 0 else 0)

win_rate = len(winning) / len(trades) * 100 if trades else 0

eq_vals = eq_2026.values
peak = np.maximum.accumulate(eq_vals)
dd = (eq_vals - peak) / peak
max_dd_pct = float(np.min(dd)) * 100 if len(dd) > 0 else 0

monthly_ret = []
for ym, grp in eq_2026.groupby(eq_2026.index.to_period("M")):
    if len(grp) > 1:
        monthly_ret.append((grp.iloc[-1] / grp.iloc[0] - 1) * 100)
    elif len(grp) == 1:
        monthly_ret.append(0.0)

avg_monthly_return = np.mean(monthly_ret) if monthly_ret else 0

print("\n" + "=" * 70)
print("BACKTEST RESULTS - SBER EMA50 (2026)")
print("=" * 70)
print(f"Period:              {start_date.date()} to {end_date.date()}")
print(f"Initial Capital:     {INITIAL_CAPITAL:>10.2f} RUB")
print(f"Final Equity:        {final_equity:>10.2f} RUB")
print(f"Total Return:        {total_return_pct:>+10.2f}%")
print(f"Avg Monthly Return:  {avg_monthly_return:>+10.2f}%")
print(f"Total Trades:        {len(trades):>10d}")
print(f"Win Rate:            {win_rate:>10.1f}%")
print(f"Profit Factor:       {profit_factor:>10.2f}")
print(f"Max Drawdown:        {max_dd_pct:>10.2f}%")
print(f"Parameters:  EMA50 buf={LONG_BUFFER}/{SHORT_BUFFER}, SL={STOP_LOSS*100:.0f}%, TP={TAKE_PROFIT*100:.0f}%")
print(f"  Commission: {COMMISSION_RATE*100:.2f}%/leg, Slippage: {SLIPPAGE*100:.1f}%/trade")
print("=" * 70)

# Print trades
print(f"\n{'=' * 100}")
print(f"TRADE LOG")
print(f"{'=' * 100}")
print(f"{'#':<4} {'Type':<6} {'Entry Date':<14} {'Exit Date':<14} {'Entry':>8} {'Exit':>8} {'PnL':>10} {'Return':>8}")
print(f"{'-' * 70}")
for idx, t in enumerate(trades):
    print(f"{idx+1:<4} {t['type']:<6} {str(t['entry_date'].date()):<14} {str(t['exit_date'].date()):<14} "
          f"{t['entry_price']:>8.2f} {t['exit_price']:>8.2f} {t['pnl']:>+10.2f} {t['pnl_pct']:>+7.2f}%")
print(f"{'-' * 70}")

# Monthly breakdown
print(f"\n{'=' * 85}")
print(f"MONTHLY EQUITY BREAKDOWN")
print(f"{'=' * 85}")
print(f"{'Month':<8} {'Start':>10} {'End':>10} {'Return%':>8} {'Trades':>7}")
print(f"{'-' * 48}")

total_month_trades = 0
for m in sorted(set(d.month for d in eq_2026.index)):
    m_data = eq_2026[eq_2026.index.month == m]
    if len(m_data) == 0:
        continue
    start_eq = m_data.iloc[0]
    end_eq = m_data.iloc[-1]
    m_ret = (end_eq / start_eq - 1) * 100
    m_trades = len([t for t in trades if t["exit_date"].month == m])
    total_month_trades += m_trades
    month_name = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"][m - 1]
    print(f"{month_name:<8} {start_eq:>10.2f} {end_eq:>10.2f} {m_ret:>+7.2f}% {m_trades:>7d}")

print(f"{'-' * 48}")
print(f"{'Total':<8} {'':>10} {'':>10} {'':>8} {total_month_trades:>7d}")

# Buy & Hold
sber_2026 = test_daily.loc[start_date:end_date]
if len(sber_2026) > 1:
    bh = (sber_2026["close"].iloc[-1] / sber_2026["close"].iloc[0] - 1) * 100
    print(f"\nBuy & Hold SBER: {bh:+.2f}%")
    print(f"Strategy vs B&H: {total_return_pct - bh:+.2f}%")
    print(f"SBER price range: {sber_2026['close'].min():.2f} - {sber_2026['close'].max():.2f}")
    print(f"First close: {sber_2026['close'].iloc[0]:.2f}, Last close: {sber_2026['close'].iloc[-1]:.2f}")
print("=" * 85)
