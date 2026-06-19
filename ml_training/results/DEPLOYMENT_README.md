# Universal Soldier Strategy — Production Deployment

## Созданные компоненты

### 1. Модель
- **Файл:** `backend/app/ml/saved_models/crypto_production_model_lr.pkl` (1.9 KB)
- **Тип:** LogisticRegression (C=0.5, balanced)
- **Признаков:** 30
- **Обучающих примеров:** 200,000 (из 1.19M доступных)
- **Пары:** 17 (все кроме TRX, LTC)
- **Data range:** 2024-01 до 2026-01
- **Accuracy на 2026:** 51.5%
- **Хранит:** model + feature_names + pair_median_atr + pairs + metadata

### 2. Тренировочный скрипт
- **Файл:** `ml_training/training/train_production_lr.py`
- Позволяет перетренировать модель на свежих данных
- Запуск: `python3 training/train_production_lr.py`

### 3. Production Strategy Module
- **Файл:** `backend/app/ml/production_strategy.py` (405 строк)
- **Классы:**
  - `FeatureEngine15min` — вычисляет 30 признаков из 15-мин свечей
  - `UniversalSoldierStrategy` — полная стратегия: predict + adaptive SL + regime detection + TOP_K=1
- **Методы:**
  - `update_kline(symbol, time, o, h, l, c, v)` — приём 5-мин свечей
  - `resample_to_15min()` — ресемпл 5→15 мин
  - `predict(symbol)` — генерация сигнала для пары
  - `get_best_signal()` — TOP_K=1 (лучший сигнал)
  - `get_all_signals()` — все сигналы
  - `detect_regime(symbol)` — bull/bear/sideways

### 4. API endpoints (`/api/v1/ml/universal/*`)
```
GET /api/v1/ml/universal/status          # статус модели
GET /api/v1/ml/universal/predict/{symbol} # сигнал для пары
GET /api/v1/ml/universal/signals         # все сигналы
GET /api/v1/ml/universal/best            # лучший сигнал
```

### 5. Интеграция с Binance
- **`main.py`:** в `handle_kline_update()` добавлена передача 5-мин закрытых свечей в стратегию
- **Фоновый цикл:** `universal_strategy_loop()` — каждые 2 часа генерирует лучший сигнал и шлёт его через WebSocket
- При каждом 3-м 5-мин баре автоматически делает ресемпл до 15-мин

## Как использовать

```bash
# Перетренировать модель (на новых данных):
cd ml_training && python3 training/train_production_lr.py

# Запустить прод (через Docker):
make up

# Запросы к API:
curl http://localhost:8000/api/v1/ml/universal/status
curl http://localhost:8000/api/v1/ml/universal/best
curl http://localhost:8000/api/v1/ml/universal/predict/BTCUSDT
```

## Финальная конфигурация стратегии

| Параметр | Значение |
|----------|----------|
| Модель | LogisticRegression, retrain 30д |
| Пары | 17 (все кроме TRX, LTC) |
| ТФ | 15-мин (ресемпл из 5-мин) |
| SL | Адаптивный, 1.3-2.5% по ATR |
| TP | Staged trail 2.5%/3%/4%/5% |
| TOP_K | 1 (лучший сигнал/2ч) |
| ADX фильтр | >20 |
| DD cap | 50% (ps×0.5) |
| Плечо | 1x |
