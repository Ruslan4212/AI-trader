# SMC POI_RTO Baseline v1

## Дата
2026-06-23

## Параметры
- RISK_PCT = 0.03 (3% риска на сделку)
- MAX_LEVERAGE = 12
- Комиссия: 0.05% на вход + 0.05% на выход
- Проскальзывание: 0.1% на вход
- Компаунд-эквити (realistic PnL)
- Свинг-детекция без look-ahead (x + lb < i)

## Результаты (MOEX акции)
- Сделок: 54
- Доходность: +1404.05% (компаунд)
- Средняя в месяц: ~13.8%
- CAGR: 370%
- Win Rate: 68.5%
- Profit Factor: 7.27
- Max DD: -12.39%
- Убыточных месяцев: 2 из 21

## Файлы
- `models/smc_baseline_v1.pkl` — обученная XGBoost модель (23 features)
- `scripts/smc_strategy_baseline_v1.py` — SMCStrategy class (POI + ML)
- `scripts/train_smc_poi_baseline_v1.py` — training pipeline
- `scripts/smc_backtest_baseline_v1.py` — backtest engine
- `report_baseline_v1.json` — полный отчёт
- `trades_baseline_v1.csv` — все сделки

## Примечание
Фьючерсы/FX отключены — после вычета комиссий POI-сигналы убыточны (naive WR 2-14%).
