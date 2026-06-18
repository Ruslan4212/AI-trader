import os, sys, numpy as np, pandas as pd
import warnings, json, traceback
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml

with open("configs/train_config.yaml") as f:
    config = yaml.safe_load(f)

os.makedirs("results", exist_ok=True)
results = {}

print("=" * 80)
print("  AI QUANT PLATFORM — ALL STRATEGIES STRESS TEST (MOEX REAL DATA)")
print("=" * 80)

train_df = pd.read_parquet("data/raw/moex_2023_2025_full.parquet")
test_df = pd.read_parquet("data/raw/moex_2026_full.parquet")
print(f"\nTraining: {len(train_df)} rows (2023-2025) | Test: {len(test_df)} rows (2026 YTD)")

def run_and_report(name, engine, data, results_dict):
    try:
        res = engine.run(data)
        results_dict[name] = res
        r = res['total_return_pct']
        s = res['sharpe_ratio']
        dd = res['max_drawdown_pct']
        t = res['total_trades']
        mo = r / 6
        print(f"  Return: {r:+.2f}% | Sharpe: {s:.3f} | DD: {dd:.2f}% | Trades: {t} | ~Mo: {mo:+.2f}% | {'✅' if mo >= 10 else '❌'}")
    except Exception as e:
        print(f"  FAILED: {e}")
        traceback.print_exc()

# Strategy 1
print("\n" + "-"*60)
print("STRATEGY 1: Trend Following (EMA crossover)")
print("-"*60)
from backtest.strategy_trend import TrendStrategy
run_and_report("trend_following", TrendStrategy(config), test_df, results)

# Strategy 2
print("\n" + "-"*60)
print("STRATEGY 2: RSI + MACD Combo")
print("-"*60)
from backtest.strategy_rsi_macd import RSI_MACD_Strategy
run_and_report("rsi_macd", RSI_MACD_Strategy(config), test_df, results)

# Strategy 3
print("\n" + "-"*60)
print("STRATEGY 3: Short-biased (Bear market)")
print("-"*60)
from backtest.strategy_short import ShortBiasedStrategy
run_and_report("short_biased", ShortBiasedStrategy(config), test_df, results)

# Strategy 4
print("\n" + "-"*60)
print("STRATEGY 4: Momentum Rotation")
print("-"*60)
from backtest.strategy_momentum import MomentumStrategy
run_and_report("momentum", MomentumStrategy(config), test_df, results)

# Save intermediate
with open("results/all_strategies_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

# Strategy 5: LightGBM with Optuna (reduced trials)
print("\n" + "-"*60)
print("STRATEGY 5: LightGBM + Optuna (15 trials)")
print("-"*60)
try:
    # Monkey-patch to reduce trials
    import optuna
    from data.features import compute_technical_indicators, get_feature_columns
    from backtest.backtest_engine import BacktestEngine
    import lightgbm as lgb
    from sklearn.metrics import accuracy_score, roc_auc_score
    
    print("  Computing features...")
    feature_dfs = []
    feat_cols = get_feature_columns()
    for symbol in train_df["symbol"].unique():
        sym_df = train_df[train_df["symbol"] == symbol].sort_values("time").copy()
        feat_df = compute_technical_indicators(sym_df)
        feature_dfs.append(feat_df)
    features = pd.concat(feature_dfs, ignore_index=True)
    features["target"] = (features.groupby("symbol")["close"].shift(-1) > features["close"]).astype(int)
    features = features.dropna()
    X, y = features[feat_cols].values, features["target"].values
    val_size = int(len(X) * 0.2)
    X_tr, y_tr = X[:-val_size], y[:-val_size]
    X_val, y_val = X[-val_size:], y[-val_size:]
    print(f"  Train: {len(X_tr)}, Val: {len(X_val)}, Balance: up={y.mean():.1%}")
    
    def objective(trial):
        params = {
            "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
            "num_leaves": trial.suggest_int("num_leaves", 8, 64),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.003, 0.03, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 1.0),
            "verbosity": -1,
        }
        m = lgb.train(params, lgb.Dataset(X_tr, label=y_tr),
                      valid_sets=[lgb.Dataset(X_val, label=y_val)],
                      num_boost_round=100, callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)])
        return -roc_auc_score(y_val, m.predict(X_val))
    
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=15, show_progress_bar=False)
    print(f"  Best params: {study.best_params}")
    print(f"  Best ROC-AUC: {-study.best_value:.4f}")
    
    best = study.best_params
    best.update({"objective": "binary", "metric": "binary_logloss", "verbosity": -1})
    model = lgb.train(best, lgb.Dataset(X_tr, label=y_tr),
                      valid_sets=[lgb.Dataset(X_val, label=y_val)],
                      num_boost_round=300, callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)])
    tp, vp = model.predict(X_tr), model.predict(X_val)
    print(f"  Train ACC: {accuracy_score(y_tr, (tp>0.5).astype(int)):.4f}, Val ACC: {accuracy_score(y_val, (vp>0.5).astype(int)):.4f}, Val AUC: {roc_auc_score(y_val, vp):.4f}")
    
    # Predict test
    feat_dfs_test = []
    for symbol in test_df["symbol"].unique():
        sdf = test_df[test_df["symbol"] == symbol].sort_values("time").copy()
        feat_dfs_test.append(compute_technical_indicators(sdf))
    tf = pd.concat(feat_dfs_test, ignore_index=True)
    tf = tf.ffill().bfill().fillna(0).dropna(subset=feat_cols).copy()
    predictions = model.predict(tf[feat_cols].values)
    
    buy_th = np.percentile(predictions, 70)
    sell_th = np.percentile(predictions, 30)
    
    e5 = BacktestEngine(config)
    for i, date in enumerate(sorted(tf["time"].unique())):
        e5.current_date = date
        dd = test_df[test_df["time"] == date]
        if i > 0: e5.daily_pnl = 0
        mp = {r["symbol"]: float(r["close"]) for _, r in dd.iterrows()}
        e5.update_positions(mp)
        for sym in tf["symbol"].unique():
            mask = (tf["symbol"] == sym) & (tf["time"] == date)
            idx = tf[mask].index
            if len(idx) == 0: continue
            ridx = list(tf.index).index(idx[0])
            if ridx >= len(predictions): continue
            pred = predictions[ridx]
            price = mp.get(sym)
            if price is None: continue
            if pred > buy_th and sym not in e5.positions:
                qty = e5.calculate_position_size(sym, price)
                if qty > 0:
                    e5.execute_trade(sym, "buy", qty, price, timestamp=date)
            elif pred < sell_th and sym in e5.positions:
                pos = e5.positions[sym]
                e5.execute_trade(sym, "sell", pos["quantity"], price, timestamp=date)
        e5.equity_curve.append({"time": str(date.date()) if hasattr(date,'date') else str(date),
                                "equity": round(e5.equity, 2), "cash": round(e5.cash, 2)})
    res5 = e5._compute_metrics(e5.equity_curve)
    results["ml_optuna"] = res5
    r5, s5, dd5, t5 = res5['total_return_pct'], res5['sharpe_ratio'], res5['max_drawdown_pct'], res5['total_trades']
    mo5 = r5 / 6
    print(f"  Return: {r5:+.2f}% | Sharpe: {s5:.3f} | DD: {dd5:.2f}% | Trades: {t5} | ~Mo: {mo5:+.2f}% | {'✅' if mo5 >= 10 else '❌'}")
except Exception as e:
    print(f"  FAILED: {e}")
    traceback.print_exc()

with open("results/all_strategies_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

# Strategy 6: XGBoost
print("\n" + "-"*60)
print("STRATEGY 6: XGBoost + Optuna (15 trials)")
print("-"*60)
try:
    import optuna
    from data.features import compute_technical_indicators, get_feature_columns
    from backtest.backtest_engine import BacktestEngine
    import xgboost as xgb
    from sklearn.metrics import accuracy_score, roc_auc_score
    
    feat_cols = get_feature_columns()
    X, y = features[feat_cols].values, features["target"].values
    X_tr, y_tr = X[:-val_size], y[:-val_size]
    X_val, y_val = X[-val_size:], y[-val_size:]
    
    def objective_xgb(trial):
        params = {
            "objective": "binary:logistic", "verbosity": 0,
            "booster": trial.suggest_categorical("booster", ["gbtree", "dart"]),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.003, 0.03, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 1.0),
        }
        dt = xgb.DMatrix(X_tr, label=y_tr)
        dv = xgb.DMatrix(X_val, label=y_val)
        m = xgb.train(params, dt, num_boost_round=100, evals=[(dv, "val")], early_stopping_rounds=20, verbose_eval=False)
        return -roc_auc_score(y_val, m.predict(dv))
    
    study2 = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study2.optimize(objective_xgb, n_trials=15, show_progress_bar=False)
    print(f"  Best params: {study2.best_params}")
    print(f"  Best ROC-AUC: {-study2.best_value:.4f}")
    
    best2 = study2.best_params
    best2.update({"objective": "binary:logistic", "verbosity": 0})
    dt_full = xgb.DMatrix(X_tr, label=y_tr)
    dv_full = xgb.DMatrix(X_val, label=y_val)
    model2 = xgb.train(best2, dt_full, num_boost_round=300, evals=[(dv_full, "val")], early_stopping_rounds=30, verbose_eval=False)
    tp6, vp6 = model2.predict(xgb.DMatrix(X_tr)), model2.predict(xgb.DMatrix(X_val))
    print(f"  Train ACC: {accuracy_score(y_tr, (tp6>0.5).astype(int)):.4f}, Val ACC: {accuracy_score(y_val, (vp6>0.5).astype(int)):.4f}, Val AUC: {roc_auc_score(y_val, vp6):.4f}")
    
    predictions6 = model2.predict(xgb.DMatrix(tf[feat_cols].values))
    
    buy_th6 = np.percentile(predictions6, 70)
    sell_th6 = np.percentile(predictions6, 30)
    
    e6 = BacktestEngine(config)
    for i, date in enumerate(sorted(tf["time"].unique())):
        e6.current_date = date
        dd6 = test_df[test_df["time"] == date]
        if i > 0: e6.daily_pnl = 0
        mp6 = {r["symbol"]: float(r["close"]) for _, r in dd6.iterrows()}
        e6.update_positions(mp6)
        for sym in tf["symbol"].unique():
            mask = (tf["symbol"] == sym) & (tf["time"] == date)
            idx = tf[mask].index
            if len(idx) == 0: continue
            ridx = list(tf.index).index(idx[0])
            if ridx >= len(predictions6): continue
            pred = predictions6[ridx]
            price = mp6.get(sym)
            if price is None: continue
            if pred > buy_th6 and sym not in e6.positions:
                qty = e6.calculate_position_size(sym, price)
                if qty > 0:
                    e6.execute_trade(sym, "buy", qty, price, timestamp=date)
            elif pred < sell_th6 and sym in e6.positions:
                pos = e6.positions[sym]
                e6.execute_trade(sym, "sell", pos["quantity"], price, timestamp=date)
        e6.equity_curve.append({"time": str(date.date()) if hasattr(date,'date') else str(date),
                                "equity": round(e6.equity, 2), "cash": round(e6.cash, 2)})
    res6 = e6._compute_metrics(e6.equity_curve)
    results["xgb_optuna"] = res6
    r6 = res6['total_return_pct']; s6 = res6['sharpe_ratio']; dd6 = res6['max_drawdown_pct']; t6 = res6['total_trades']
    mo6 = r6 / 6
    print(f"  Return: {r6:+.2f}% | Sharpe: {s6:.3f} | DD: {dd6:.2f}% | Trades: {t6} | ~Mo: {mo6:+.2f}% | {'✅' if mo6 >= 10 else '❌'}")
except Exception as e:
    print(f"  FAILED: {e}")
    traceback.print_exc()

with open("results/all_strategies_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

# Summary
print("\n" + "="*80)
print("  SUMMARY — STRATEGY COMPARISON")
print("="*80)
print(f"  {'Strategy':<25} {'Return':>10} {'Sharpe':>8} {'MaxDD':>8} {'Trades':>7} {'~Mo.%':>8} {'Goal':>6}")
print("  " + "-"*72)
for name, res in sorted(results.items(), key=lambda x: x[1].get('total_return_pct', -999), reverse=True):
    r = res.get('total_return_pct', 0)
    s = res.get('sharpe_ratio', 0)
    dd = res.get('max_drawdown_pct', 0)
    t = res.get('total_trades', 0)
    mo = r / 6
    print(f"  {name:<25} {r:>+9.2f}% {s:>8.3f} {dd:>7.2f}% {t:>7d} {mo:>+7.2f}% {'✅' if mo >= 10 else '❌':>6}")
print("="*80)
print("\nResults saved to results/all_strategies_results.json")
