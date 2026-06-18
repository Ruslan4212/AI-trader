import os, sys, numpy as np, pandas as pd, warnings, json, traceback
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml

with open("configs/train_config.yaml") as f:
    config = yaml.safe_load(f)

os.makedirs("results", exist_ok=True)

train_df = pd.read_parquet("data/raw/moex_2023_2025_full.parquet")
test_df = pd.read_parquet("data/raw/moex_2026_full.parquet")

print("=" * 60)
print("STRATEGY 6: XGBoost + Optuna (10 trials)")
print("=" * 60)

try:
    from data.features import compute_technical_indicators, get_feature_columns
    from backtest.backtest_engine import BacktestEngine
    import xgboost as xgb
    import optuna
    from sklearn.metrics import accuracy_score, roc_auc_score
    
    feat_cols = get_feature_columns()
    
    print("  Computing features...")
    feature_dfs = []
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
            "objective": "binary:logistic", "verbosity": 0,
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.003, 0.03, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        dt = xgb.DMatrix(X_tr, label=y_tr)
        dv = xgb.DMatrix(X_val, label=y_val)
        m = xgb.train(params, dt, num_boost_round=100, evals=[(dv, "val")], early_stopping_rounds=20, verbose_eval=False)
        return -roc_auc_score(y_val, m.predict(dv))
    
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=10, show_progress_bar=False)
    print(f"  Best params: {study.best_params}")
    print(f"  Best ROC-AUC: {-study.best_value:.4f}")
    
    best = study.best_params
    best["objective"] = "binary:logistic"
    best["verbosity"] = 0
    
    dt_full = xgb.DMatrix(X_tr, label=y_tr)
    dv_full = xgb.DMatrix(X_val, label=y_val)
    model = xgb.train(best, dt_full, num_boost_round=300, evals=[(dv_full, "val")], early_stopping_rounds=30, verbose_eval=False)
    tp, vp = model.predict(xgb.DMatrix(X_tr)), model.predict(xgb.DMatrix(X_val))
    print(f"  Train ACC: {accuracy_score(y_tr, (tp>0.5).astype(int)):.4f}, Val ACC: {accuracy_score(y_val, (vp>0.5).astype(int)):.4f}, Val AUC: {roc_auc_score(y_val, vp):.4f}")
    
    # Predict test
    feat_dfs_test = []
    for symbol in test_df["symbol"].unique():
        sdf = test_df[test_df["symbol"] == symbol].sort_values("time").copy()
        feat_dfs_test.append(compute_technical_indicators(sdf))
    tf = pd.concat(feat_dfs_test, ignore_index=True)
    tf = tf.ffill().bfill().fillna(0).dropna(subset=feat_cols).copy()
    predictions = model.predict(xgb.DMatrix(tf[feat_cols].values))
    
    buy_th = np.percentile(predictions, 70)
    sell_th = np.percentile(predictions, 30)
    print(f"  Predictions: min={predictions.min():.4f}, max={predictions.max():.4f}, mean={predictions.mean():.4f}")
    print(f"  Buy threshold (70th): {buy_th:.4f}, Sell threshold (30th): {sell_th:.4f}")
    
    e6 = BacktestEngine(config)
    for i, date in enumerate(sorted(tf["time"].unique())):
        e6.current_date = date
        dd = test_df[test_df["time"] == date]
        if i > 0: e6.daily_pnl = 0
        mp = {r["symbol"]: float(r["close"]) for _, r in dd.iterrows()}
        e6.update_positions(mp)
        for sym in tf["symbol"].unique():
            mask = (tf["symbol"] == sym) & (tf["time"] == date)
            idx = tf[mask].index
            if len(idx) == 0: continue
            ridx = list(tf.index).index(idx[0])
            if ridx >= len(predictions): continue
            pred = predictions[ridx]
            price = mp.get(sym)
            if price is None: continue
            if pred > buy_th and sym not in e6.positions:
                qty = e6.calculate_position_size(sym, price)
                if qty > 0:
                    e6.execute_trade(sym, "buy", qty, price, timestamp=date)
            elif pred < sell_th and sym in e6.positions:
                pos = e6.positions[sym]
                e6.execute_trade(sym, "sell", pos["quantity"], price, timestamp=date)
        e6.equity_curve.append({"time": str(date.date()) if hasattr(date,'date') else str(date),
                                "equity": round(e6.equity, 2), "cash": round(e6.cash, 2)})
    
    res6 = e6._compute_metrics(e6.equity_curve)
    r6, s6, dd6, t6 = res6['total_return_pct'], res6['sharpe_ratio'], res6['max_drawdown_pct'], res6['total_trades']
    mo6 = r6 / 6
    print(f"\n  Return: {r6:+.2f}% | Sharpe: {s6:.3f} | DD: {dd6:.2f}% | Trades: {t6} | ~Mo: {mo6:+.2f}% | {'✅' if mo6 >= 10 else '❌'}")
    
    # Append to existing results
    try:
        with open("results/all_strategies_results.json") as f:
            results = json.load(f)
    except:
        results = {}
    results["xgb_optuna"] = res6
    with open("results/all_strategies_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("  Results saved.")
    
except Exception as e:
    print(f"  FAILED: {e}")
    traceback.print_exc()
