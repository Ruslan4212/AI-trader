import os
import sys
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.features import compute_technical_indicators, get_feature_columns
from backtest.backtest_engine import BacktestEngine
import yaml
import lightgbm as lgb
from sklearn.metrics import accuracy_score, roc_auc_score

def main():
    with open("configs/train_config.yaml") as f:
        config = yaml.safe_load(f)
    
    os.makedirs("results", exist_ok=True)
    
    print("=" * 70)
    print("  MOEX REAL DATA — ПОЛНЫЙ ЦИКЛ: ОБУЧЕНИЕ + BACKTEST")
    print("=" * 70)
    
    # 1. Load real training data
    print("\n[1/6] Загрузка реальных данных MOEX 2023-2025...")
    train_df = pd.read_parquet("data/raw/moex_2023_2025_full.parquet")
    print(f"  Загружено: {len(train_df)} строк")
    print(f"  Период: {train_df['time'].min().date()} → {train_df['time'].max().date()}")
    print(f"  Инструменты: {list(train_df['symbol'].unique())}")
    
    # 2. Feature engineering
    print("\n[2/6] Расчёт признаков...")
    feature_dfs = []
    for symbol in train_df["symbol"].unique():
        sym_df = train_df[train_df["symbol"] == symbol].sort_values("time").copy()
        feat_df = compute_technical_indicators(sym_df)
        feature_dfs.append(feat_df)
    
    train_features = pd.concat(feature_dfs, ignore_index=True)
    train_features["target"] = (train_features.groupby("symbol")["close"].shift(-1) > train_features["close"]).astype(int)
    train_features = train_features.dropna()
    
    feature_cols = get_feature_columns()
    X_train = train_features[feature_cols].values
    y_train = train_features["target"].values
    print(f"  Признаков: {len(feature_cols)}")
    print(f"  Обучающих примеров: {len(X_train)}")
    print(f"  Баланс: up={y_train.mean():.1%}, down={1-y_train.mean():.1%}")
    
    # 3. Train
    print("\n[3/6] Обучение LightGBM...")
    val_size = int(len(X_train) * 0.2)
    X_val, y_val = X_train[-val_size:], y_train[-val_size:]
    X_tr, y_tr = X_train[:-val_size], y_train[:-val_size]
    
    model = lgb.train(
        {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "max_depth": 7,
            "learning_rate": 0.01,
            "n_estimators": 1000,
            "verbosity": -1,
            "random_state": 42,
        },
        lgb.Dataset(X_tr, label=y_tr),
        valid_sets=[lgb.Dataset(X_val, label=y_val)],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
    )
    
    train_pred = model.predict(X_tr)
    val_pred = model.predict(X_val)
    print(f"  Train accuracy: {accuracy_score(y_tr, (train_pred > 0.5).astype(int)):.4f}")
    print(f"  Val accuracy:   {accuracy_score(y_val, (val_pred > 0.5).astype(int)):.4f}")
    print(f"  Val ROC-AUC:    {roc_auc_score(y_val, val_pred):.4f}")
    print(f"  Pred range:     [{val_pred.min():.4f}, {val_pred.max():.4f}]")
    model.save_model("models/saved/moex_lgbm.txt")
    
    # 4. Load test data
    print("\n[4/6] Загрузка тестовых данных MOEX 2026...")
    test_df = pd.read_parquet("data/raw/moex_2026_full.parquet")
    print(f"  Загружено: {len(test_df)} строк")
    print(f"  Период: {test_df['time'].min().date()} → {test_df['time'].max().date()}")
    
    # 5. Predict
    print("\n[5/6] Предсказание на 2026...")
    feature_dfs_test = []
    for symbol in test_df["symbol"].unique():
        sym_df = test_df[test_df["symbol"] == symbol].sort_values("time").copy()
        feat_df = compute_technical_indicators(sym_df)
        feature_dfs_test.append(feat_df)
    
    test_features = pd.concat(feature_dfs_test, ignore_index=True)
    test_features = test_features.ffill().bfill().fillna(0)
    test_features = test_features.dropna(subset=feature_cols).copy()
    
    X_test = test_features[feature_cols].values
    predictions = model.predict(X_test)
    print(f"  Прогнозов: {len(predictions)}")
    print(f"  Диапазон: [{predictions.min():.4f}, {predictions.max():.4f}]")
    print(f"  Среднее: {predictions.mean():.4f}")
    print(f"  BUY сигналов (>0.55): {(predictions > 0.55).mean():.1%}")
    print(f"  SELL сигналов (<0.45): {(predictions < 0.45).mean():.1%}")
    
    # 6. Backtest
    print("\n[6/6] Backtest 2026...")
    
    class AdaptiveBacktest(BacktestEngine):
        def run(self, price_data, feature_data, predictions):
            symbols = price_data["symbol"].unique()
            dates = sorted(price_data["time"].unique())
            
            buy_threshold = np.percentile(predictions, 70)
            sell_threshold = np.percentile(predictions, 30)
            print(f"  Buy threshold (70th pctl): {buy_threshold:.4f}")
            print(f"  Sell threshold (30th pctl): {sell_threshold:.4f}")
            
            for i, date in enumerate(dates):
                self.current_date = date
                day_data = price_data[price_data["time"] == date]
                
                if i > 0:
                    self.daily_pnl = 0
                
                market_prices = {}
                for _, row in day_data.iterrows():
                    market_prices[row["symbol"]] = float(row["close"])
                
                self.update_positions(market_prices)
                
                for symbol in symbols:
                    sym_mask = (feature_data["symbol"] == symbol) & (feature_data["time"] == date)
                    sym_idx = feature_data[sym_mask].index
                    
                    if len(sym_idx) > 0 and i < len(predictions):
                        idx = list(feature_data.index).index(sym_idx[0])
                        if idx < len(predictions):
                            pred = predictions[idx]
                            price = market_prices.get(symbol)
                            if price is None:
                                continue
                            
                            if pred > buy_threshold and symbol not in self.positions:
                                qty = self.calculate_position_size(symbol, price)
                                if qty > 0:
                                    self.execute_trade(symbol, "buy", qty, price, timestamp=date)
                            
                            elif pred < sell_threshold and symbol in self.positions:
                                pos = self.positions[symbol]
                                self.execute_trade(symbol, "sell", pos["quantity"], price, timestamp=date)
                
                self.equity_curve.append({
                    "time": str(date.date()) if hasattr(date, 'date') else str(date),
                    "equity": round(self.equity, 2),
                    "cash": round(self.cash, 2),
                })
            
            return self._compute_metrics(self.equity_curve)
    
    engine = AdaptiveBacktest(config)
    results = engine.run(test_features, test_features, predictions)
    
    print(f"\n{'='*70}")
    print(f"  РЕЗУЛЬТАТЫ BACKTEST 2026 (РЕАЛЬНЫЕ ДАННЫЕ MOEX)")
    print(f"{'='*70}")
    print(f"  Стартовый капитал:  {config['backtest']['initial_capital']:>10.2f} RUB")
    print(f"  Финальный капитал:   {results['final_equity']:>10.2f} RUB")
    print(f"  Общая доходность:   {results['total_return_pct']:>+10.2f}%")
    print(f"  CAGR:               {results['cagr_pct']:>+10.2f}%")
    print(f"  Sharpe Ratio:       {results['sharpe_ratio']:>10.3f}")
    print(f"  Sortino Ratio:      {results['sortino_ratio']:>10.3f}")
    print(f"  Макс. просадка:     {results['max_drawdown_pct']:>10.2f}%")
    print(f"  Win Rate:           {results['win_rate_pct']:>10.1f}%")
    print(f"  Profit Factor:      {results['profit_factor']:>10.2f}")
    print(f"  Всего сделок:       {results['total_trades']:>10d}")
    print(f"{'='*70}")
    
    print(f"\n{'='*110}")
    print(f"  ПОМЕСЯЧНАЯ ТАБЛИЦА P&L")
    print(f"{'='*110}")
    print(f"  {'Месяц':<10} {'Старт':>10} {'Финиш':>10} {'Итог':>10} {'Сделки':>7} {'Доход':>10} {'Убыток':>10} {'Просадка':>9}")
    print(f"  {'-'*78}")
    
    equity_curve = results.get("equity_curve", [])
    
    if equity_curve:
        months_data = {}
        for point in equity_curve:
            dt = pd.to_datetime(point["time"])
            key = dt.month
            if key not in months_data:
                months_data[key] = {"first_equity": point["equity"], "last_equity": point["equity"], "name": dt.strftime("%B")}
            months_data[key]["last_equity"] = point["equity"]
        
        month_names = ["Январь","Февраль","Март","Апрель","Май","Июнь","Июль","Август","Сентябрь","Октябрь","Ноябрь","Декабрь"]
        
        for m in sorted(months_data.keys()):
            md = months_data[m]
            net = md["last_equity"] - md["first_equity"]
            name = month_names[m-1] if m <= 12 else md["name"]
            
            month_trades = [t for t in engine.trades if hasattr(t, 'timestamp') and pd.to_datetime(t.timestamp).month == m]
            n_trades = len(month_trades)
            gross_profit = sum(max(0, getattr(t, 'pnl', 0)) for t in month_trades)
            gross_loss = sum(abs(min(0, getattr(t, 'pnl', 0))) for t in month_trades)
            
            month_equities = [p["equity"] for p in equity_curve if pd.to_datetime(p["time"]).month == m]
            if len(month_equities) > 1:
                peak = np.maximum.accumulate(month_equities)
                dd = ((np.array(month_equities) - peak) / peak).min() * 100
            else:
                dd = 0
            
            print(f"  {name:<10} {md['first_equity']:>10.2f} {md['last_equity']:>10.2f} {net:>+10.2f} {n_trades:>7d} {gross_profit:>10.2f} {gross_loss:>10.2f} {dd:>8.2f}%")
        
        print(f"  {'-'*78}")
        final_eq = results["final_equity"]
        print(f"  {'ИТОГО':<10} {20000:>10.2f} {final_eq:>10.2f} {final_eq-20000:>+10.2f} {results['total_trades']:>7d} {'—':>10} {'—':>10} {results['max_drawdown_pct']:>8.2f}%")
    else:
        print("  Нет данных equity curve")
    
    print(f"{'='*110}")
    
    print(f"\n{'='*70}")
    print(f"  AI vs BUY & HOLD")
    print(f"{'='*70}")
    print(f"  {'Инструмент':<10} {'Buy&Hold':>10} {'AI Trader':>10} {'Разница':>10}")
    print(f"  {'-'*42}")
    
    bh_returns = []
    for symbol in test_df["symbol"].unique():
        sd = test_df[test_df["symbol"] == symbol].sort_values("time")
        if len(sd) > 1:
            bh = (float(sd["close"].iloc[-1]) / float(sd["close"].iloc[0]) - 1) * 100
            bh_returns.append(bh)
            ai_r = results["total_return_pct"]
            print(f"  {symbol:<10} {bh:>+10.2f}% {ai_r:>+10.2f}% {ai_r - bh:>+10.2f}%")
    
    if bh_returns:
        avg_bh = np.mean(bh_returns)
        ai_r = results["total_return_pct"]
        print(f"  {'-'*42}")
        print(f"  {'СРЕДНЕЕ':<10} {avg_bh:>+10.2f}% {ai_r:>+10.2f}% {ai_r - avg_bh:>+10.2f}%")
    
    print(f"{'='*70}")
    
    with open("results/moex_2026_backtest_results.json", "w") as f:
        import json
        json.dump(results, f, indent=2, default=str)
    print(f"\nРезультаты сохранены в results/moex_2026_backtest_results.json")

if __name__ == "__main__":
    main()
