import os, sys, numpy as np, pandas as pd
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from backtest.backtest_engine_v2 import BacktestEngineV2, Trade
from data.features import compute_technical_indicators, get_feature_columns

with open("configs/train_config.yaml") as f:
    config = yaml.safe_load(f)

os.makedirs("results", exist_ok=True)

train_df = pd.read_parquet("data/raw/moex_2023_2025_full.parquet")
test_df = pd.read_parquet("data/raw/moex_2026_full.parquet")

print("="*80)
print("  MOEX REAL DATA — 10 STRATEGIES WITH SHORT SELLING")
print(f"  Test period: {test_df['time'].min().date()} to {test_df['time'].max().date()}")
print("="*80)

results = {}

def calc_monthly(total_return_pct, months=6):
    return total_return_pct / months

def print_result(name, res):
    mo = calc_monthly(res['total_return_pct'])
    target = "\u2705" if mo >= 10 else "\U0001f504" if mo >= 0 else "\u274c"
    print(f"  {name:<30} Return: {res['total_return_pct']:>+8.2f}%  Sharpe: {res['sharpe_ratio']:>6.3f}  "
          f"DD: {res['max_drawdown_pct']:>6.2f}%  Trades: {res['total_trades']:>4d}  "
          f"~Mo: {mo:>+6.2f}%  {target}")

# ======================
# STRATEGY 1: Aggressive Short Trend
# ======================
print("\n" + "\u2500"*80)
print("STRATEGY 1: Aggressive Short Trend \u2014 short when below EMA20, long when above")
print("\u2500"*80)
engine = BacktestEngineV2(config)
dates = sorted(test_df["time"].unique())
for i, date in enumerate(dates):
    day_data = test_df[test_df["time"] == date]
    if i > 0: engine.daily_pnl = 0
    market_prices = {}
    for _, row in day_data.iterrows():
        market_prices[row["symbol"]] = float(row["close"])
    engine.update_positions(market_prices)

    for symbol in test_df["symbol"].unique():
        hist = test_df[test_df["symbol"] == symbol].sort_values("time")
        idx = hist[hist["time"] == date].index
        if len(idx) == 0: continue
        pos = hist.index.get_loc(idx[0])
        if pos < 20: continue

        price = market_prices.get(symbol)
        if price is None: continue
        closes = hist["close"].values[:pos+1].astype(float)
        ema20 = pd.Series(closes).ewm(span=20).mean().iloc[-1]

        in_pos = symbol in engine.positions
        pos_type = engine.positions[symbol].type if in_pos else None

        if price > ema20 and (not in_pos or pos_type != "long"):
            if in_pos:
                engine.execute_trade(symbol, "buy", engine.positions[symbol].quantity, price, timestamp=date)
            qty = engine.calculate_position_size(symbol, price, "buy")
            if qty > 0:
                engine.execute_trade(symbol, "buy", qty, price, timestamp=date)
                if symbol in engine.positions:
                    engine.positions[symbol].stop_loss = price * 0.95
                    engine.positions[symbol].take_profit = price * 1.10

        elif price < ema20 and (not in_pos or pos_type != "short"):
            if in_pos:
                engine.execute_trade(symbol, "sell", engine.positions[symbol].quantity, price, timestamp=date)
            qty = engine.calculate_position_size(symbol, price, "sell")
            if qty > 0:
                engine.execute_trade(symbol, "sell", qty, price, timestamp=date)
                if symbol in engine.positions:
                    engine.positions[symbol].stop_loss = price * 1.05
                    engine.positions[symbol].take_profit = price * 0.90

    engine.equity_curve.append({
        "time": str(date.date()), "equity": round(engine.equity, 2), "cash": round(engine.cash, 2),
    })
res = engine._compute_metrics(engine.equity_curve)
results["01_short_trend"] = res
print_result("Short Trend", res)

# ======================
# STRATEGY 2: Pure Short
# ======================
print("\n" + "\u2500"*80)
print("STRATEGY 2: Pure Short \u2014 always short everything")
print("\u2500"*80)
engine = BacktestEngineV2(config)
for i, date in enumerate(dates):
    day_data = test_df[test_df["time"] == date]
    if i > 0: engine.daily_pnl = 0
    market_prices = {}
    for _, row in day_data.iterrows():
        market_prices[row["symbol"]] = float(row["close"])
    engine.update_positions(market_prices)

    for symbol in test_df["symbol"].unique():
        price = market_prices.get(symbol)
        if price is None: continue

        if symbol not in engine.positions:
            qty = engine.calculate_position_size(symbol, price, "sell")
            if qty > 0:
                engine.execute_trade(symbol, "sell", qty, price, timestamp=date)
                if symbol in engine.positions:
                    engine.positions[symbol].take_profit = price * 0.90
                    engine.positions[symbol].stop_loss = price * 1.10

    engine.equity_curve.append({
        "time": str(date.date()), "equity": round(engine.equity, 2), "cash": round(engine.cash, 2),
    })
res = engine._compute_metrics(engine.equity_curve)
results["02_pure_short"] = res
print_result("Pure Short", res)

# ======================
# STRATEGY 3: MACD Trend
# ======================
print("\n" + "\u2500"*80)
print("STRATEGY 3: MACD Trend \u2014 MACD line above signal = long, below = short")
print("\u2500"*80)
feature_df = compute_technical_indicators(test_df.copy())
engine = BacktestEngineV2(config)
for i, date in enumerate(dates):
    day_data = test_df[test_df["time"] == date]
    if i > 0: engine.daily_pnl = 0
    market_prices = {}
    for _, row in day_data.iterrows():
        market_prices[row["symbol"]] = float(row["close"])
    engine.update_positions(market_prices)

    for symbol in test_df["symbol"].unique():
        fday = feature_df[(feature_df["symbol"] == symbol) & (feature_df["time"] == date)]
        if fday.empty: continue
        macd = fday["macd"].iloc[0] if "macd" in fday.columns else 0
        macd_signal = fday["macd_signal"].iloc[0] if "macd_signal" in fday.columns else 0
        if pd.isna(macd) or pd.isna(macd_signal): continue

        price = market_prices.get(symbol)
        if price is None: continue
        in_pos = symbol in engine.positions
        pos_type = engine.positions[symbol].type if in_pos else None

        if macd > macd_signal and (not in_pos or pos_type != "long"):
            if in_pos:
                engine.execute_trade(symbol, "buy", engine.positions[symbol].quantity, price, timestamp=date)
            qty = engine.calculate_position_size(symbol, price, "buy")
            if qty > 0:
                engine.execute_trade(symbol, "buy", qty, price, timestamp=date)
                if symbol in engine.positions:
                    engine.positions[symbol].stop_loss = price * 0.95
                    engine.positions[symbol].take_profit = price * 1.08

        elif macd < macd_signal and (not in_pos or pos_type != "short"):
            if in_pos:
                engine.execute_trade(symbol, "sell", engine.positions[symbol].quantity, price, timestamp=date)
            qty = engine.calculate_position_size(symbol, price, "sell")
            if qty > 0:
                engine.execute_trade(symbol, "sell", qty, price, timestamp=date)
                if symbol in engine.positions:
                    engine.positions[symbol].stop_loss = price * 1.05
                    engine.positions[symbol].take_profit = price * 0.92

    engine.equity_curve.append({
        "time": str(date.date()), "equity": round(engine.equity, 2), "cash": round(engine.cash, 2),
    })
res = engine._compute_metrics(engine.equity_curve)
results["03_macd_trend"] = res
print_result("MACD Trend", res)

# ======================
# STRATEGY 4: EMA50 Binary
# ======================
print("\n" + "\u2500"*80)
print("STRATEGY 4: EMA50 Binary \u2014 long if price > EMA50, short if price < EMA50")
print("\u2500"*80)
engine = BacktestEngineV2(config)
for i, date in enumerate(dates):
    day_data = test_df[test_df["time"] == date]
    if i > 0: engine.daily_pnl = 0
    market_prices = {}
    for _, row in day_data.iterrows():
        market_prices[row["symbol"]] = float(row["close"])
    engine.update_positions(market_prices)

    for symbol in test_df["symbol"].unique():
        hist = test_df[test_df["symbol"] == symbol].sort_values("time")
        idx = hist[hist["time"] == date].index
        if len(idx) == 0: continue
        pos = hist.index.get_loc(idx[0])
        if pos < 50: continue

        price = market_prices.get(symbol)
        if price is None: continue
        closes = hist["close"].values[:pos+1].astype(float)
        ema50 = pd.Series(closes).ewm(span=50).mean().iloc[-1]

        in_pos = symbol in engine.positions
        pos_type = engine.positions[symbol].type if in_pos else None

        if price > ema50 * 1.01 and (not in_pos or pos_type != "long"):
            if in_pos:
                engine.execute_trade(symbol, "buy", engine.positions[symbol].quantity, price, timestamp=date)
            qty = engine.calculate_position_size(symbol, price, "buy")
            if qty > 0:
                engine.execute_trade(symbol, "buy", qty, price, timestamp=date)
                if symbol in engine.positions:
                    engine.positions[symbol].stop_loss = price * 0.96
                    engine.positions[symbol].take_profit = price * 1.15

        elif price < ema50 * 0.99 and (not in_pos or pos_type != "short"):
            if in_pos:
                engine.execute_trade(symbol, "sell", engine.positions[symbol].quantity, price, timestamp=date)
            qty = engine.calculate_position_size(symbol, price, "sell")
            if qty > 0:
                engine.execute_trade(symbol, "sell", qty, price, timestamp=date)
                if symbol in engine.positions:
                    engine.positions[symbol].stop_loss = price * 1.05
                    engine.positions[symbol].take_profit = price * 0.92

    engine.equity_curve.append({
        "time": str(date.date()), "equity": round(engine.equity, 2), "cash": round(engine.cash, 2),
    })
res = engine._compute_metrics(engine.equity_curve)
results["04_ema50_binary"] = res
print_result("EMA50 Binary", res)

# ======================
# STRATEGY 5: RSI + EMA combo
# ======================
print("\n" + "\u2500"*80)
print("STRATEGY 5: RSI+EMA Combo")
print("\u2500"*80)
feature_df2 = compute_technical_indicators(train_df.copy())
engine = BacktestEngineV2(config)
for i, date in enumerate(dates):
    day_data = test_df[test_df["time"] == date]
    if i > 0: engine.daily_pnl = 0
    market_prices = {}
    for _, row in day_data.iterrows():
        market_prices[row["symbol"]] = float(row["close"])
    engine.update_positions(market_prices)

    for symbol in test_df["symbol"].unique():
        fday = feature_df[(feature_df["symbol"] == symbol) & (feature_df["time"] == date)]
        if fday.empty: continue
        rsi = fday["rsi_14"].iloc[0] if "rsi_14" in fday.columns else 50
        bb_pct = fday["bb_pct"].iloc[0] if "bb_pct" in fday.columns else 0.5
        if pd.isna(rsi) or pd.isna(bb_pct): continue

        price = market_prices.get(symbol)
        if price is None: continue

        in_pos = symbol in engine.positions
        pos_type = engine.positions[symbol].type if in_pos else None

        short_signal = (rsi > 60 or bb_pct > 0.8)
        long_signal = (rsi < 40 or bb_pct < 0.2)

        if long_signal and (not in_pos or pos_type != "long"):
            if in_pos:
                engine.execute_trade(symbol, "buy", engine.positions[symbol].quantity, price, timestamp=date)
            qty = engine.calculate_position_size(symbol, price, "buy")
            if qty > 0:
                engine.execute_trade(symbol, "buy", qty, price, timestamp=date)
                if symbol in engine.positions:
                    engine.positions[symbol].stop_loss = price * 0.97
                    engine.positions[symbol].take_profit = price * 1.06

        elif short_signal and (not in_pos or pos_type != "short"):
            if in_pos:
                engine.execute_trade(symbol, "sell", engine.positions[symbol].quantity, price, timestamp=date)
            qty = engine.calculate_position_size(symbol, price, "sell")
            if qty > 0:
                engine.execute_trade(symbol, "sell", qty, price, timestamp=date)
                if symbol in engine.positions:
                    engine.positions[symbol].stop_loss = price * 1.03
                    engine.positions[symbol].take_profit = price * 0.95

    engine.equity_curve.append({
        "time": str(date.date()), "equity": round(engine.equity, 2), "cash": round(engine.cash, 2),
    })
res = engine._compute_metrics(engine.equity_curve)
results["05_rsi_ema_combo"] = res
print_result("RSI+EMA Combo", res)

# ======================
# STRATEGY 6: Short with Trailing Stop
# ======================
print("\n" + "\u2500"*80)
print("STRATEGY 6: Short with Trailing Stop")
print("\u2500"*80)
engine = BacktestEngineV2(config)
for i, date in enumerate(dates):
    day_data = test_df[test_df["time"] == date]
    if i > 0: engine.daily_pnl = 0
    market_prices = {}
    for _, row in day_data.iterrows():
        market_prices[row["symbol"]] = float(row["close"])
    engine.update_positions(market_prices)

    for symbol in test_df["symbol"].unique():
        price = market_prices.get(symbol)
        if price is None: continue

        if symbol in engine.positions and engine.positions[symbol].type == "short":
            pos = engine.positions[symbol]
            new_stop = price * 1.03
            if pos.stop_loss == 0 or new_stop < pos.stop_loss:
                pos.stop_loss = new_stop

        if symbol not in engine.positions:
            qty = engine.calculate_position_size(symbol, price, "sell")
            if qty > 0:
                engine.execute_trade(symbol, "sell", qty, price, timestamp=date)
                if symbol in engine.positions:
                    engine.positions[symbol].stop_loss = price * 1.05
                    engine.positions[symbol].take_profit = price * 0.88

    engine.equity_curve.append({
        "time": str(date.date()), "equity": round(engine.equity, 2), "cash": round(engine.cash, 2),
    })
res = engine._compute_metrics(engine.equity_curve)
results["06_short_trailing"] = res
print_result("Short Trailing", res)

# ======================
# STRATEGY 7: ML with short support (LightGBM)
# ======================
print("\n" + "\u2500"*80)
print("STRATEGY 7: LightGBM + Short Support")
print("\u2500"*80)
try:
    from data.features import compute_technical_indicators, get_feature_columns
    import lightgbm as lgb
    from sklearn.metrics import accuracy_score, roc_auc_score

    feat_dfs = []
    for sym in train_df["symbol"].unique():
        sd = train_df[train_df["symbol"] == sym].sort_values("time").copy()
        feat_dfs.append(compute_technical_indicators(sd))
    feat_train = pd.concat(feat_dfs, ignore_index=True)
    feat_train["target"] = (feat_train.groupby("symbol")["close"].shift(-1) > feat_train["close"]).astype(int)
    feat_train = feat_train.dropna()

    fcols = get_feature_columns()
    X = feat_train[fcols].values
    y = feat_train["target"].values
    vs = int(len(X) * 0.2)

    model = lgb.train(
        {"objective": "binary", "metric": "binary_logloss", "num_leaves": 15, "max_depth": 5,
         "learning_rate": 0.015, "verbosity": -1, "random_state": 42},
        lgb.Dataset(X[:-vs], label=y[:-vs]),
        valid_sets=[lgb.Dataset(X[-vs:], label=y[-vs:])],
        num_boost_round=300, callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)],
    )
    val_pred = model.predict(X[-vs:])
    auc = roc_auc_score(y[-vs:], val_pred)
    print(f"  Val ROC-AUC: {auc:.4f}")

    feat_dfs2 = []
    for sym in test_df["symbol"].unique():
        sd = test_df[test_df["symbol"] == sym].sort_values("time").copy()
        feat_dfs2.append(compute_technical_indicators(sd))
    feat_test = pd.concat(feat_dfs2, ignore_index=True)
    feat_test = feat_test.ffill().bfill().fillna(0).dropna(subset=fcols).copy()
    X_test = feat_test[fcols].values
    preds = model.predict(X_test)

    buy_th = np.percentile(preds, 70)
    sell_th = np.percentile(preds, 30)
    print(f"  Buy threshold: {buy_th:.4f}, Sell threshold: {sell_th:.4f}")

    engine = BacktestEngineV2(config)
    for i, date in enumerate(dates):
        day_data = test_df[test_df["time"] == date]
        if i > 0: engine.daily_pnl = 0
        market_prices = {}
        for _, row in day_data.iterrows():
            market_prices[row["symbol"]] = float(row["close"])
        engine.update_positions(market_prices)

        for symbol in test_df["symbol"].unique():
            mask = (feat_test["symbol"] == symbol) & (feat_test["time"] == date)
            idx = feat_test[mask].index
            if len(idx) == 0: continue
            ri = list(feat_test.index).index(idx[0])
            if ri >= len(preds): continue

            pred = preds[ri]
            price = market_prices.get(symbol)
            if price is None: continue

            in_pos = symbol in engine.positions
            pos_type = engine.positions[symbol].type if in_pos else None

            if pred > buy_th and (not in_pos or pos_type != "long"):
                if in_pos:
                    engine.execute_trade(symbol, "buy", engine.positions[symbol].quantity, price, timestamp=date)
                qty = engine.calculate_position_size(symbol, price, "buy")
                if qty > 0:
                    engine.execute_trade(symbol, "buy", qty, price, timestamp=date)

            elif pred < sell_th and (not in_pos or pos_type != "short"):
                if in_pos:
                    engine.execute_trade(symbol, "sell", engine.positions[symbol].quantity, price, timestamp=date)
                qty = engine.calculate_position_size(symbol, price, "sell")
                if qty > 0:
                    engine.execute_trade(symbol, "sell", qty, price, timestamp=date)

        engine.equity_curve.append({
            "time": str(date.date()), "equity": round(engine.equity, 2), "cash": round(engine.cash, 2),
        })
    res = engine._compute_metrics(engine.equity_curve)
    results["07_ml_lgbm_short"] = res
    print_result("ML LightGBM+Short", res)
except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()

# ======================
# SUMMARY
# ======================
print("\n" + "="*80)
print("  SUMMARY \u2014 \u0421\u0420\u0410\u0412\u041d\u0415\u041d\u0418\u0415 \u0421\u0422\u0420\u0410\u0422\u0415\u0413\u0418\u0419 (\u0421 \u0428\u041e\u0420\u0422\u0410\u041c\u0418)")
print("="*80)
print(f"  {'Strategy':<30} {'Return':>8} {'Sharpe':>7} {'MaxDD':>7} {'Trades':>6} {'~Mo%':>7}")
print("  " + "-"*67)

best_return = -999
best_name = ""
for name, res in sorted(results.items(), key=lambda x: x[1].get('total_return_pct', -999), reverse=True):
    r = res.get('total_return_pct', 0)
    s = res.get('sharpe_ratio', 0)
    dd = res.get('max_drawdown_pct', 0)
    t = res.get('total_trades', 0)
    mo = r / 6
    print(f"  {name:<30} {r:>+7.2f}% {s:>7.3f} {dd:>6.2f}% {t:>5d} {mo:>+6.2f}%")
    if r > best_return:
        best_return = r
        best_name = name

print("="*80)

if best_return >= 60:
    print(f"\n\u2705 \u0414\u041e\u0421\u0422\u0418\u0413\u041d\u0423\u0422\u0410 \u0426\u0415\u041b\u042c: {best_name} \u0441 {best_return:.2f}% \u043e\u0431\u0449\u0435\u0439 \u0434\u043e\u0445\u043e\u0434\u043d\u043e\u0441\u0442\u0438")
else:
    print(f"\n\u274c \u041d\u0438 \u043e\u0434\u043d\u0430 \u0441\u0442\u0440\u0430\u0442\u0435\u0433\u0438\u044f \u043d\u0435 \u0434\u043e\u0441\u0442\u0438\u0433\u043b\u0430 +10%/\u043c\u0435\u0441")
    print(f"   \u041b\u0443\u0447\u0448\u0430\u044f: {best_name} \u0441 {best_return:.2f}% \u0437\u0430 6 \u043c\u0435\u0441 (~{best_return/6:.2f}%/\u043c\u0435\u0441)")
    print(f"   \u041d\u0443\u0436\u043d\u043e: +60% \u0437\u0430 6 \u043c\u0435\u0441 \u0434\u043b\u044f +10%/\u043c\u0435\u0441")

print(f"\n   Buy&Hold \u0441\u0440\u0435\u0434\u043d\u0435\u0435: -10.94% \u0437\u0430 6 \u043c\u0435\u0441")
print(f"   \u041b\u0443\u0447\u0448\u0430\u044f \u0441\u0442\u0440\u0430\u0442\u0435\u0433\u0438\u044f vs B&H: {best_return - (-10.94):+.2f}%")

import json
with open("results/v2_strategies_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

print(f"\n\u0420\u0435\u0437\u0443\u043b\u044c\u0442\u0430\u0442\u044b \u0441\u043e\u0445\u0440\u0430\u043d\u0435\u043d\u044b: results/v2_strategies_results.json")
