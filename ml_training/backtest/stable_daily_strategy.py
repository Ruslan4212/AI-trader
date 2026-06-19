#!/usr/bin/env python3
"""
STABLE DAILY STRATEGY
Цели: 5+ сделок/день, 10%+/месяц, максимум 1-2 убыточных месяца/год
Работает на бычьем, медвежьем и боковом рынке

Ключевые принципы:
1. Все 20 пар (максимум диверсификации)
2. Низкий confidence threshold (0.003) = больше сделок
3. Без ADX фильтра (торгуем на любом рынке)
4. TOP_K = 10 (10 сделок за раз)
5. Адаптивные TP/SL на основе волатильности
6. Несколько сигналов в день ( каждые 4 часа)
7. Возобновление торговли после просадки
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")
PRICE_COLS = ["open", "high", "low", "close", "volume"]

# КОНФИГУРАЦИЯ
CONFIDENCE_THRESHOLD = 0.003  # Очень низкий порог = больше сделок
HORIZON = 12  # 1 час
TOP_K = 10  # 10 сделок за раз
SIGNALS_PER_DAY = 6  # Каждые 4 часа (6 сигналов в день)
TRAIN_WINDOW_DAYS = 45
RETRAIN_FREQ_DAYS = 5
MIN_TRAIN_ROWS = 5000
COMMISSION = 0.0004
SLIPPAGE = 0.0004

# Адаптивные TP/SL на основе ATR
TP_ATR_MULT = 2.0
SL_ATR_MULT = 1.2
TRAILING_ATR_MULT = 1.0

# Риск-менеджмент
BASE_LEVERAGE = 2.0
MAX_LEVERAGE = 3.0
MAX_DRAWDOWN_LIMIT = 0.25  # 25% лимит просадки
DRAWDOWN_COOLDOWN = 3  # 3 дня отдыха после просадки

# Целевые метрики
TARGET_TRADES_PER_DAY = 5
TARGET_MONTHLY_RETURN = 10.0


def get_pairs():
    files = sorted(DATA_DIR.glob("*_5m.csv"))
    return [f.stem.replace("_5m", "") for f in files]


def load_pair(pair, start, end):
    path = DATA_DIR / f"{pair.lower()}_5m.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["time"])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values("time").reset_index(drop=True)
    df = df[(df["time"] >= start) & (df["time"] <= end)].copy()
    if len(df) < 1000:
        return None
    return df


def rsi(prices, window=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(df, period=14):
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def compute_pair_features(df):
    df = df.copy()
    df = df.set_index("time").sort_index()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Returns
    for w in [1, 3, 6, 12, 24, 48, 96]:
        df[f"ret_{w}"] = close / close.shift(w) - 1

    # RSI
    df["rsi_14"] = rsi(close, 14)
    df["rsi_28"] = rsi(close, 28)

    # MACD
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # EMA ratios
    ema_48 = close.ewm(span=48, adjust=False).mean()
    df["close_ema_12"] = close / ema_12.replace(0, np.nan)
    df["close_ema_48"] = close / ema_48.replace(0, np.nan)
    df["ema_12_48"] = ema_12 / ema_48.replace(0, np.nan)

    # Bollinger Bands
    sma_20 = close.rolling(20).mean()
    std_20 = close.rolling(20).std()
    df["bb_width"] = (sma_20 + 2 * std_20 - sma_20 + 2 * std_20) / sma_20.replace(0, np.nan)
    df["bb_pct_b"] = (close - sma_20 + 2 * std_20) / (4 * std_20).replace(0, np.nan)

    # ATR (для адаптивных TP/SL)
    df["atr_14"] = atr(df, 14)
    df["atr_pct"] = df["atr_14"] / close.replace(0, np.nan)

    # Volatility
    log_ret = np.log(close / close.shift(1))
    df["vol_12"] = log_ret.rolling(12).std()
    df["vol_48"] = log_ret.rolling(48).std()

    # Volume
    vol_sma = volume.rolling(24).mean()
    df["volume_ratio"] = volume / vol_sma.replace(0, np.nan)

    # Range
    df["range_24"] = (high.rolling(24).max() - low.rolling(24).min()) / close.replace(0, np.nan)

    # Target
    df[f"target_{HORIZON}"] = close.shift(-HORIZON) / close - 1

    return df


def get_adaptive_tp_sl(atr_pct):
    """Адаптивные TP/SL на основе ATR"""
    tp = max(TP_ATR_MULT * atr_pct, 0.012)  # Минимум 1.2%
    sl = max(SL_ATR_MULT * atr_pct, 0.008)  # Минимум 0.8%
    trailing = max(TRAILING_ATR_MULT * atr_pct, 0.007)  # Минимум 0.7%
    # Ограничиваем максимумы
    tp = min(tp, 0.035)  # Максимум 3.5%
    sl = min(sl, 0.020)  # Максимум 2.0%
    trailing = min(trailing, 0.025)  # Максимум 2.5%
    return tp, sl, trailing


def simulate_trade_adaptive(entry_price, direction, future_prices, atr_pct):
    """Симуляция сделки с адаптивными TP/SL"""
    tp, sl, trailing = get_adaptive_tp_sl(atr_pct)
    
    entry = entry_price * (1 + direction * SLIPPAGE)
    locked_profit = False
    peak_pnl = 0.0
    exit_pnl = 0.0
    exit_reason = "timeout"

    for price in future_prices:
        if direction == 1:
            current_pnl = (price / entry - 1)
        else:
            current_pnl = (entry / price - 1)

        peak_pnl = max(peak_pnl, current_pnl)

        if not locked_profit and peak_pnl >= trailing:
            locked_profit = True

        if locked_profit and current_pnl < trailing:
            exit_pnl = trailing
            exit_reason = "trailing"
            break
        if current_pnl >= tp:
            exit_pnl = tp
            exit_reason = "tp"
            break
        if not locked_profit and current_pnl <= -sl:
            exit_pnl = -sl
            exit_reason = "sl"
            break
    else:
        exit_pnl = current_pnl

    return exit_pnl - 2 * COMMISSION - 2 * SLIPPAGE, exit_reason, tp, sl, trailing


def get_adaptive_leverage(confidence, recent_win_rate, current_dd):
    """Адаптивное плечо на основе уверенности, win rate и просадки"""
    # Базовое плечо на основе confidence
    if confidence >= 0.010:
        base_lev = MAX_LEVERAGE
    elif confidence >= 0.007:
        base_lev = 2.5
    elif confidence >= 0.005:
        base_lev = 2.2
    else:
        base_lev = BASE_LEVERAGE
    
    # Корректировка на основе win rate
    if recent_win_rate > 0.60:
        lev_multiplier = 1.1
    elif recent_win_rate > 0.55:
        lev_multiplier = 1.0
    elif recent_win_rate > 0.50:
        lev_multiplier = 0.9
    else:
        lev_multiplier = 0.7  # Снижаем при плохом win rate
    
    # Корректировка на основе просадки
    if current_dd > 0.15:
        lev_multiplier *= 0.5  # Сильно снижаем при большой просадке
    elif current_dd > 0.10:
        lev_multiplier *= 0.7
    elif current_dd > 0.05:
        lev_multiplier *= 0.85
    
    return min(base_lev * lev_multiplier, MAX_LEVERAGE)


def main():
    print("="*100)
    print("  STABLE DAILY STRATEGY")
    print("  Цели: 5+ сделок/день | 10%+/месяц | 1-2 убыт.месяца/год")
    print("="*100)
    print(f"\n  Параметры:")
    print(f"    Confidence: {CONFIDENCE_THRESHOLD*100:.1f}% | TOP_K: {TOP_K} | Signals/day: {SIGNALS_PER_DAY}")
    print(f"    Leverage: {BASE_LEVERAGE}x-{MAX_LEVERAGE}x | Max DD: {MAX_DRAWDOWN_LIMIT*100:.0f}%")
    print(f"    TP/SL: адаптивные на основе ATR")
    print("="*100)

    # Загрузка ВСЕХ пар
    global_start = pd.Timestamp("2024-06-01")
    global_end = pd.Timestamp("2026-06-16 23:55")
    
    pairs = get_pairs()
    print(f"\nЗагрузка данных для {len(pairs)} пар...")
    
    all_data = {}
    for pair in pairs:
        df = load_pair(pair, global_start, global_end)
        if df is not None:
            df = compute_pair_features(df)
            all_data[pair] = df
            print(f"  ✓ {pair}: {len(df)} rows")

    # Подготовка данных
    common_times = all_data[pairs[0]].index
    for df in all_data.values():
        common_times = common_times.intersection(df.index)
    common_times = pd.DatetimeIndex(sorted(common_times))

    stacked_rows = []
    for pair, df in all_data.items():
        df = df.reindex(common_times)
        df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
        df = df.dropna(subset=PRICE_COLS)
        df["pair"] = pair
        stacked_rows.append(df)

    stacked = pd.concat(stacked_rows, ignore_index=False)
    stacked = stacked.reset_index().rename(columns={"index": "time"})
    stacked["pair"] = stacked["pair"].astype("category")

    exclude = set(PRICE_COLS + ["time", "pair", f"target_{HORIZON}"])
    feature_cols = [c for c in stacked.columns if c not in exclude and pd.api.types.is_numeric_dtype(stacked[c])]
    
    print(f"\nFeatures: {len(feature_cols)}")
    print(f"Total rows: {len(stacked)}")

    # Бэктест
    test_start = pd.Timestamp("2024-10-01")
    test_end = pd.Timestamp("2026-06-16 23:55")
    target_col = f"target_{HORIZON}"
    test_days = pd.date_range(test_start, test_end, freq="D")
    
    trades = []
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    cooldown_days = 0
    
    model = None
    last_train_day = -RETRAIN_FREQ_DAYS
    recent_trades_pnl = []  # Для расчёта win rate

    print(f"\nЗапуск бэктеста: {test_start.date()} → {test_end.date()}")
    print(f"Всего дней: {len(test_days)}")

    for i, day in enumerate(test_days):
        if i % 30 == 0:
            print(f"  День {i+1}/{len(test_days)} | Equity: ${equity:.4f} | DD: {(peak-equity)/peak*100:.1f}%")

        current_dd = (peak - equity) / peak

        # Проверка просадки
        if current_dd >= MAX_DRAWDOWN_LIMIT:
            cooldown_days = DRAWDOWN_COOLDOWN
            print(f"\n  ⚠️  Просадка {current_dd*100:.1f}% → cooldown {DRAWDOWN_COOLDOWN} дней")
        
        if cooldown_days > 0:
            cooldown_days -= 1
            continue

        # Переобучение
        if model is None or (i - last_train_day) >= RETRAIN_FREQ_DAYS:
            train_end = day - pd.Timedelta(days=1)
            train_start = train_end - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
            train_mask = (stacked["time"] >= train_start) & (stacked["time"] <= train_end)
            train_df = stacked.loc[train_mask].dropna(subset=feature_cols + [target_col])

            if len(train_df) >= MIN_TRAIN_ROWS:
                X_train = train_df[feature_cols].fillna(0).values
                y_train = train_df[target_col].astype(float).values
                model = LGBMRegressor(
                    n_estimators=80, learning_rate=0.08, max_depth=6,
                    num_leaves=48, subsample=0.85, colsample_bytree=0.85,
                    random_state=42, n_jobs=4, verbose=-1
                )
                model.fit(X_train, y_train)
                last_train_day = i

        if model is None:
            continue

        # Несколько сигналов в день (каждые 4 часа)
        day_data = stacked[stacked["time"].dt.date == day.date()]
        if day_data.empty:
            continue

        # Разбиваем день на SIGNALS_PER_DAY частей
        bars_per_signal = len(day_data) // SIGNALS_PER_DAY
        if bars_per_signal < 5:
            bars_per_signal = 5

        for signal_idx in range(SIGNALS_PER_DAY):
            signal_start = signal_idx * bars_per_signal
            signal_end = min((signal_idx + 1) * bars_per_signal, len(day_data))
            
            signal_data = day_data.iloc[signal_start:signal_end]
            if signal_data.empty:
                continue
            
            # Берём последнюю свечу каждого сигнала
            pred_df = signal_data.tail(len(pairs)).copy()
            
            if len(pred_df) == 0:
                continue

            X_pred = pred_df[feature_cols].fillna(0).values
            predictions = model.predict(X_pred)
            
            pred_df["prediction"] = predictions
            pred_df["abs_prediction"] = np.abs(predictions)
            
            # Фильтр по confidence
            pred_df = pred_df[pred_df["abs_prediction"] >= CONFIDENCE_THRESHOLD]
            
            if len(pred_df) == 0:
                continue

            # Выбираем TOP_K
            selected = pred_df.sort_values("abs_prediction", ascending=False).head(TOP_K)

            # Расчёт win rate последних 50 сделок
            recent_win_rate = sum(1 for p in recent_trades_pnl[-50:] if p > 0) / max(len(recent_trades_pnl[-50:]), 1)

            for _, row in selected.iterrows():
                direction = 1 if row["prediction"] > 0 else -1
                entry_price = row["close"]
                entry_time = row["time"]
                confidence = row["abs_prediction"]
                atr_pct = row["atr_pct"] if not np.isnan(row["atr_pct"]) else 0.015

                # Получаем будущие цены
                pair_data = stacked[stacked["pair"] == row["pair"]]
                future_mask = pair_data["time"] > entry_time
                future_prices = pair_data.loc[future_mask, "close"].head(HORIZON * 2).values

                if len(future_prices) > 0:
                    raw_pnl, exit_reason, tp, sl, trailing = simulate_trade_adaptive(
                        entry_price, direction, future_prices, atr_pct
                    )

                    # Адаптивное плечо
                    leverage = get_adaptive_leverage(confidence, recent_win_rate, current_dd)
                    position_size = 1.0 / TOP_K
                    final_pnl = raw_pnl * leverage * position_size

                    trades.append({
                        "date": day,
                        "pair": row["pair"],
                        "direction": direction,
                        "confidence": confidence,
                        "leverage": leverage,
                        "tp": tp,
                        "sl": sl,
                        "trailing": trailing,
                        "raw_pnl": raw_pnl,
                        "final_pnl": final_pnl,
                        "exit_reason": exit_reason
                    })

                    recent_trades_pnl.append(raw_pnl)
                    equity *= (1 + final_pnl)
                    peak = max(peak, equity)
                    current_dd = (peak - equity) / peak
                    max_dd = max(max_dd, current_dd)

    trades_df = pd.DataFrame(trades)
    trades_df["month"] = trades_df["date"].dt.to_period("M")

    print(f"\n✓ Собрано {len(trades_df)} сделок")

    # ПОМЕСЯЧНЫЙ ОТЧЁТ
    print("\n" + "="*100)
    print("  ПОМЕСЯЧНЫЙ ОТЧЁТ")
    print("="*100)
    print(f"{'Месяц':<10} {'Доход%':>8} {'Сделок':>8} {'Win':>6} {'Loss':>6} {'Win%':>7} {'Сдел/день':>10} {'Avg PnL':>9} {'Avg Lev':>8} {'Equity':>10}")
    print("-"*100)

    equity = 1.0
    peak = 1.0
    monthly_stats = []

    for month, group in trades_df.groupby("month"):
        month_start_equity = equity
        winning = group[group["final_pnl"] > 0]
        losing = group[group["final_pnl"] <= 0]
        num_days = group["date"].nunique()

        for _, trade in group.iterrows():
            equity *= (1 + trade["final_pnl"])
            peak = max(peak, equity)

        month_return = (equity / month_start_equity - 1) * 100
        win_rate = len(winning) / len(group) * 100
        avg_pnl = group["final_pnl"].mean() * 100
        avg_lev = group["leverage"].mean()
        trades_per_day = len(group) / num_days if num_days > 0 else 0
        
        # Exit reasons
        exit_stats = group["exit_reason"].value_counts()
        tp_pct = exit_stats.get("tp", 0) / len(group) * 100
        sl_pct = exit_stats.get("sl", 0) / len(group) * 100
        trail_pct = exit_stats.get("trailing", 0) / len(group) * 100

        monthly_stats.append({
            "month": str(month),
            "return": month_return,
            "trades": len(group),
            "wins": len(winning),
            "losses": len(losing),
            "win_rate": win_rate,
            "avg_pnl": avg_pnl,
            "avg_leverage": avg_lev,
            "trades_per_day": trades_per_day,
            "equity": equity,
            "tp_pct": tp_pct,
            "sl_pct": sl_pct,
            "trail_pct": trail_pct
        })

        sign = "+" if month_return >= 0 else ""
        print(f"{str(month):<10} {sign}{month_return:>7.2f}% {len(group):>8} {len(winning):>6} {len(losing):>6} {win_rate:>6.1f}% {trades_per_day:>9.1f} {avg_pnl:>+8.4f}% {avg_lev:>7.2f}x ${equity:>9.4f}")

    # ИТОГИ
    total_return = (equity - 1) * 100
    total_trades = len(trades_df)
    total_wins = len(trades_df[trades_df["final_pnl"] > 0])
    total_win_rate = total_wins / total_trades * 100
    num_months = len(monthly_stats)
    avg_monthly = total_return / num_months
    num_days = (test_end - test_start).days
    avg_trades_per_day = total_trades / num_days

    positive_months = sum(1 for r in monthly_stats if r["return"] > 0)
    negative_months = sum(1 for r in monthly_stats if r["return"] <= 0)
    
    # Вычисляем годы
    num_years = num_months / 12

    print("-"*100)
    print(f"{'ИТОГО':<10} {total_return:>+7.2f}% {total_trades:>8} {total_wins:>6} {total_trades-total_wins:>6} {total_win_rate:>6.1f}% {avg_trades_per_day:>9.1f}")
    
    print(f"\n{'='*100}")
    print(f"  СВОДКА")
    print(f"{'='*100}")
    print(f"  Период: {monthly_stats[0]['month']} → {monthly_rows[-1]['month'] if 'monthly_rows' in dir() else monthly_stats[-1]['month']} ({num_months} месяцев, ~{num_years:.1f} лет)")
    print(f"  Общая доходность: {total_return:+.2f}%")
    print(f"  Средняя месячная: {avg_monthly:+.2f}%")
    print(f"  Максимальная просадка: {max_dd*100:.2f}%")
    print(f"  Всего сделок: {total_trades}")
    print(f"  Сделок в день: {avg_trades_per_day:.2f}")
    print(f"  Win Rate: {total_win_rate:.1f}%")
    print(f"  Прибыльных месяцев: {positive_months}/{num_months} ({positive_months/num_months*100:.0f}%)")
    print(f"  Убыточных месяцев: {negative_months}/{num_months} ({negative_months/num_months*100:.0f}%)")
    print(f"  Убыточных месяцев в год: {negative_months/num_years:.1f}")
    print(f"  Финальный капитал: ${equity:.4f}")
    
    if monthly_stats:
        best_month = max(monthly_stats, key=lambda x: x["return"])
        worst_month = min(monthly_stats, key=lambda x: x["return"])
        print(f"  Лучший месяц: {best_month['month']} ({best_month['return']:+.2f}%)")
        print(f"  Худший месяц: {worst_month['month']} ({worst_month['return']:+.2f}%)")
    
    # ПРОВЕРКА ЦЕЛЕЙ
    print(f"\n{'='*100}")
    print(f"  ПРОВЕРКА ЦЕЛЕЙ")
    print(f"{'='*100}")
    
    goals = [
        ("5+ сделок в день", avg_trades_per_day >= 5, f"{avg_trades_per_day:.1f}"),
        ("10%+ в месяц", avg_monthly >= 10, f"{avg_monthly:.1f}%"),
        ("Max 1-2 убыт.месяца/год", negative_months/num_years <= 2, f"{negative_months/num_years:.1f}"),
        ("Win Rate > 55%", total_win_rate >= 55, f"{total_win_rate:.1f}%"),
        ("Max DD < 30%", max_dd*100 < 30, f"{max_dd*100:.1f}%"),
    ]
    
    for goal_name, achieved, value in goals:
        status = "✅ ДА" if achieved else "❌ НЕТ"
        print(f"  {status} | {goal_name}: {value}")
    
    all_goals = all(g[1] for g in goals)
    print(f"\n  {'🎉 ВСЕ ЦЕЛИ ДОСТИГНУТЫ!' if all_goals else '⚠️  Не все цели достигнуты'}")
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
