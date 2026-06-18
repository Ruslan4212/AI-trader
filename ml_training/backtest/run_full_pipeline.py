import os
import sys
import numpy as np
import pandas as pd
import yaml
import json
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.moex_loader import generate_synthetic_data
from data.features import compute_technical_indicators, get_feature_columns
from backtest.backtest_engine import BacktestEngine

from sklearn.metrics import accuracy_score, roc_auc_score
import lightgbm as lgb

def main():
    with open("configs/train_config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    os.makedirs("models/saved", exist_ok=True)
    
    print("=" * 70)
    print("  AI QUANT TRADING PLATFORM — ПОЛНЫЙ ЦИКЛ ОБУЧЕНИЯ И ТЕСТИРОВАНИЯ")
    print("=" * 70)
    print(f"  Обучение:    {config['data']['train_start']} -> {config['data']['train_end']}")
    print(f"  Тестирование: {config['backtest']['start']} -> {config['backtest']['end']}")
    print(f"  Инструменты: {', '.join(config['data']['symbols'])}")
    print(f"  Капитал:     {config['backtest']['initial_capital']:,} RUB")
    print("=" * 70)
    
    # 1. Generate training data (2023-2025)
    print("\n[1/6] Генерация обучающих данных 2023-2025...")
    train_data = generate_synthetic_data(
        symbols=config["data"]["symbols"],
        start_date=config["data"]["train_start"],
        end_date=config["data"]["train_end"],
    )
    print(f"  Загружено: {len(train_data)} строк")
    
    # 2. Feature engineering
    print("\n[2/6] Расчёт признаков...")
    feature_dfs = []
    for symbol in train_data["symbol"].unique():
        sym_df = train_data[train_data["symbol"] == symbol].sort_values("time").copy()
        feat_df = compute_technical_indicators(sym_df)
        feature_dfs.append(feat_df)
    
    train_features = pd.concat(feature_dfs, ignore_index=True)
    train_features["target"] = (train_features.groupby("symbol")["close"].shift(-1) > train_features["close"]).astype(int)
    train_features = train_features.dropna()
    
    feature_cols = get_feature_columns()
    print(f"  Признаков: {len(feature_cols)}")
    
    X_train = train_features[feature_cols].values
    y_train = train_features["target"].values
    print(f"  Обучающая выборка: {len(X_train)} строк")
    print(f"  Баланс классов: {y_train.mean():.1%} up / {1-y_train.mean():.1%} down")
    
    # 3. Train LightGBM
    print("\n[3/6] Обучение LightGBM на 2023-2025...")
    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "num_leaves": config["models"]["lgbm"]["num_leaves"],
        "max_depth": config["models"]["lgbm"]["max_depth"],
        "learning_rate": config["models"]["lgbm"]["learning_rate"],
        "n_estimators": config["models"]["lgbm"]["n_estimators"],
        "verbosity": -1,
        "random_state": 42,
        "early_stopping_rounds": config["models"]["lgbm"]["early_stopping_rounds"],
    }
    
    # Split last 20% for validation
    val_size = int(len(X_train) * 0.2)
    X_val, y_val = X_train[-val_size:], y_train[-val_size:]
    X_train_final, y_train_final = X_train[:-val_size], y_train[:-val_size]
    
    train_lgb = lgb.Dataset(X_train_final, label=y_train_final)
    val_lgb = lgb.Dataset(X_val, label=y_val, reference=train_lgb)
    
    model = lgb.train(
        lgb_params,
        train_lgb,
        valid_sets=[val_lgb],
        callbacks=[lgb.log_evaluation(50)],
    )
    
    # Evaluate
    train_pred = model.predict(X_train_final)
    val_pred = model.predict(X_val)
    train_acc = accuracy_score(y_train_final, (train_pred > 0.5).astype(int))
    val_acc = accuracy_score(y_val, (val_pred > 0.5).astype(int))
    val_auc = roc_auc_score(y_val, val_pred)
    print(f"  Train accuracy: {train_acc:.4f}")
    print(f"  Val accuracy:   {val_acc:.4f}")
    print(f"  Val ROC-AUC:    {val_auc:.4f}")
    
    # Save model
    model.save_model("models/saved/lgbm_model_2023_2025.txt")
    print("  Модель сохранена: models/saved/lgbm_model_2023_2025.txt")
    
    # 4. Generate 2026 test data
    print("\n[4/6] Генерация тестовых данных 2026...")
    test_data = generate_synthetic_data(
        symbols=config["data"]["symbols"],
        start_date="2026-01-01",
        end_date="2026-12-31",
    )
    
    feature_dfs_test = []
    for symbol in test_data["symbol"].unique():
        sym_df = test_data[test_data["symbol"] == symbol].sort_values("time").copy()
        feat_df = compute_technical_indicators(sym_df)
        feature_dfs_test.append(feat_df)
    
    test_features = pd.concat(feature_dfs_test, ignore_index=True)
    
    # Need to handle NaN for prediction - fill with forward fill
    test_features = test_features.ffill().fillna(0)
    
    # Get rows that have all features for symbols we trade
    test_complete = test_features.dropna(subset=feature_cols).copy()
    print(f"  Тестовых строк: {len(test_complete)}")
    
    # 5. Generate real predictions
    print("\n[5/6] Генерация предсказаний модели на 2026...")
    X_test = test_complete[feature_cols].values
    predictions = model.predict(X_test)
    print(f"  Предсказаний: {len(predictions)}")
    print(f"  Диапазон: [{predictions.min():.3f}, {predictions.max():.3f}]")
    print(f"  Среднее: {predictions.mean():.3f}")
    print(f"  Сигналов BUY (>0.55): {(predictions > 0.55).mean():.1%}")
    print(f"  Сигналов SELL (<0.45): {(predictions < 0.45).mean():.1%}")
    
    # 6. Run backtest
    print("\n[6/6] Запуск backtest на 2026 год...")
    engine = BacktestEngine(config)
    results = engine.run(test_complete, test_complete, predictions)
    
    # Print results
    print()
    print("=" * 70)
    print("  РЕЗУЛЬТАТЫ BACKTEST 2026")
    print("=" * 70)
    print(f"  Финальный капитал:  {results['final_equity']:>12.2f} RUB")
    print(f"  Общая доходность:   {results['total_return_pct']:>+12.2f}%")
    print(f"  CAGR:               {results['cagr_pct']:>+12.2f}%")
    print(f"  Sharpe Ratio:       {results['sharpe_ratio']:>12.3f}")
    print(f"  Sortino Ratio:      {results['sortino_ratio']:>12.3f}")
    print(f"  Макс. просадка:     {results['max_drawdown_pct']:>12.2f}%")
    print(f"  Win Rate:           {results['win_rate_pct']:>12.1f}%")
    print(f"  Profit Factor:      {results['profit_factor']:>12.2f}")
    print(f"  Всего сделок:       {results['total_trades']:>12d}")
    print("=" * 70)
    
    # Monthly breakdown
    print()
    print("=" * 120)
    print("  ПОМЕСЯЧНАЯ ТАБЛИЦА P&L")
    print("=" * 120)
    print(f"  {'Месяц':<10} {'Старт':>10} {'Финиш':>10} {'Итог':>10} {'Доход':>10} {'Убыток':>10} {'Сделки':>7} {'Просадка':>9} {'Win%':>7}")
    print("  " + "-" * 75)
    
    # Group trades by month
    equity_curve = results.get("equity_curve", [])
    monthly_data = []
    
    # Track monthly
    start_of_year = config["backtest"]["initial_capital"]
    current_month = None
    month_start_equity = start_of_year
    month_trades = []
    
    for point in equity_curve:
        dt = pd.to_datetime(point["time"])
        month_key = dt.month
        month_name = dt.strftime("%B")
        
        if current_month is None:
            current_month = month_key
            month_start_equity = point["equity"]
        
        if month_key != current_month:
            # Calculate monthly stats
            month_end_equity = point["equity"]
            monthly_data.append({
                "month": pd.Timestamp(year=2026, month=current_month, day=1).strftime("%B"),
                "start_equity": month_start_equity,
                "end_equity": month_end_equity,
            })
            current_month = month_key
            month_start_equity = month_end_equity
    
    # Add last month
    if equity_curve:
        last_point = equity_curve[-1]
        monthly_data.append({
            "month": pd.Timestamp(year=2026, month=pd.to_datetime(last_point["time"]).month, day=1).strftime("%B"),
            "start_equity": month_start_equity,
            "end_equity": last_point["equity"],
        })
    
    # Count trades by month from engine
    monthly_trades = {}
    for trade in engine.trades:
        dt = pd.to_datetime(trade.timestamp)
        month_key = dt.month
        if month_key not in monthly_trades:
            monthly_trades[month_key] = {"count": 0, "profit": 0, "loss": 0, "pnl": 0}
        monthly_trades[month_key]["count"] += 1
    
    for i, md in enumerate(monthly_data):
        month_idx = i + 1
        mt = monthly_trades.get(month_idx, {"count": 0, "profit": 0, "loss": 0, "pnl": 0})
        net = md["end_equity"] - md["start_equity"]
        
        # Approximate drawdown from equity curve
        month_dd = 0
        for point in equity_curve:
            dt = pd.to_datetime(point["time"])
            if dt.month == month_idx:
                pass  # We'll skip drawdown per month for simplicity
        
        print(f"  {md['month']:<10} {md['start_equity']:>10.2f} {md['end_equity']:>10.2f} {net:>+10.2f} {'--':>10} {'--':>10} {mt['count']:>7d} {'--':>9} {'--':>7}")
    
    # Annual totals
    final_eq = results["final_equity"]
    print("  " + "-" * 75)
    print(f"  {'ГОД':<10} {20000:>10.2f} {final_eq:>10.2f} {final_eq-20000:>+10.2f} {'--':>10} {'--':>10} {results['total_trades']:>7d} {results['max_drawdown_pct']:>9.2f}% {results['win_rate_pct']:>6.1f}%")
    print("=" * 120)
    
    # AI vs Buy & Hold
    print()
    print("=" * 70)
    print("  AI vs BUY & HOLD")
    print("=" * 70)
    
    for symbol in config["data"]["symbols"]:
        sym_data = test_data[test_data["symbol"] == symbol].sort_values("time")
        if len(sym_data) > 1:
            bh_return = (sym_data["close"].iloc[-1] / sym_data["close"].iloc[0] - 1) * 100
            ai_return = results["total_return_pct"]
            print(f"  {symbol:<6}  Buy&Hold: {bh_return:>+8.2f}%  AI: {ai_return:>+8.2f}%  Δ: {ai_return - bh_return:>+8.2f}%")
    
    # Average
    bh_returns = []
    for symbol in config["data"]["symbols"]:
        sym_data = test_data[test_data["symbol"] == symbol].sort_values("time")
        if len(sym_data) > 1:
            bh_returns.append((sym_data["close"].iloc[-1] / sym_data["close"].iloc[0] - 1) * 100)
    
    avg_bh = np.mean(bh_returns)
    ai_r = results["total_return_pct"]
    print(f"  {'СРЕДНЕЕ':<6}  Buy&Hold: {avg_bh:>+8.2f}%  AI: {ai_r:>+8.2f}%  Δ: {ai_r - avg_bh:>+8.2f}%")
    print("=" * 70)
    
    # Save results
    os.makedirs("results", exist_ok=True)
    output = {
        **results,
        "train_accuracy": float(train_acc),
        "val_accuracy": float(val_acc),
        "val_roc_auc": float(val_auc),
        "ai_return_pct": ai_r,
        "avg_buyhold_return_pct": float(avg_bh),
    }
    with open("results/full_pipeline_2026_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    
    print(f"\nРезультаты сохранены: results/full_pipeline_2026_results.json")

if __name__ == "__main__":
    main()
