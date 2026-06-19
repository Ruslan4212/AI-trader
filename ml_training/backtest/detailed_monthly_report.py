#!/usr/bin/env python3
"""
DETAILED MONTHLY REPORT
Подробный отчёт по каждому месяцу для всех трёх версий стратегии
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")
PRICE_COLS = ["open", "high", "low", "close", "volume"]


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


def calculate_adx(df, period=14):
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    atr = tr.ewm(alpha=1.0/period, min_periods=period, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1.0/period, min_periods=period, adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1.0/period, min_periods=period, adjust=False).mean() / atr)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0/period, min_periods=period, adjust=False).mean()
    return adx


def compute_pair_features(df, adx_period=14):
    df = df.copy()
    df = df.set_index("time").sort_index()
    close, volume = df["close"], df["volume"]
    for w in [1, 3, 6, 12, 24, 48]:
        df[f"ret_{w}"] = close / close.shift(w) - 1
    df["rsi_14"] = rsi(close, 14)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_48 = close.ewm(span=48, adjust=False).mean()
    df["close_ema_12"] = close / ema_12.replace(0, np.nan)
    df["ema_12_48"] = ema_12 / ema_48.replace(0, np.nan)
    log_ret = np.log(close / close.shift(1))
    df["vol_12"] = log_ret.rolling(12).std()
    df["vol_48"] = log_ret.rolling(48).std()
    vol_sma = volume.rolling(24).mean()
    df["volume_ratio"] = volume / vol_sma.replace(0, np.nan)
    df["adx"] = calculate_adx(df, adx_period)
    df["target_12"] = close.shift(-12) / close - 1
    return df


def simulate_trade(entry_price, direction, future_prices, tp, sl, trailing, commission, slippage):
    entry = entry_price * (1 + direction * slippage)
    locked_profit = False
    peak_pnl = 0.0
    exit_pnl = 0.0
    exit_reason = "timeout"
    bars_held = 0

    for price in future_prices:
        bars_held += 1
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

    return exit_pnl - 2 * commission - 2 * slippage, exit_reason, bars_held


def run_strategy(stacked, feature_cols, test_start, test_end, params):
    """Запуск стратегии с заданными параметрами"""
    target_col = "target_12"
    test_days = pd.date_range(test_start, test_end, freq="D")
    
    trades = []
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    model = None
    last_train_day = -params["retrain_freq"]
    
    for i, day in enumerate(test_days):
        current_dd = (peak - equity) / peak
        if current_dd >= params["max_dd_limit"]:
            break
        
        if model is None or (i - last_train_day) >= params["retrain_freq"]:
            train_end = day - pd.Timedelta(days=1)
            train_start = train_end - pd.Timedelta(days=params["train_window"])
            train_mask = (stacked["time"] >= train_start) & (stacked["time"] <= train_end)
            train_df = stacked.loc[train_mask].dropna(subset=feature_cols + [target_col])
            
            if len(train_df) >= params["min_train_rows"]:
                X_train = train_df[feature_cols].fillna(0).values
                y_train = train_df[target_col].astype(float).values
                model = LGBMRegressor(
                    n_estimators=100, learning_rate=0.05, max_depth=5,
                    num_leaves=32, subsample=0.8, colsample_bytree=0.8,
                    random_state=42, n_jobs=4, verbose=-1
                )
                model.fit(X_train, y_train)
                last_train_day = i
        
        if model is None:
            continue
        
        pred_mask = stacked["time"].dt.date == day.date()
        pred_df = stacked.loc[pred_mask].copy()
        if pred_df.empty:
            continue
        
        X_pred = pred_df[feature_cols].fillna(0).values
        predictions = model.predict(X_pred)
        pred_df["prediction"] = predictions
        pred_df["abs_prediction"] = np.abs(predictions)
        pred_df = pred_df[pred_df["abs_prediction"] >= params["confidence_threshold"]]
        
        if len(pred_df) == 0:
            continue
        
        tradeable = pred_df[pred_df["adx"] > params["adx_threshold"]]
        if len(tradeable) == 0:
            continue
        
        selected = tradeable.sort_values("abs_prediction", ascending=False).head(params["top_k"])
        
        for _, row in selected.iterrows():
            direction = 1 if row["prediction"] > 0 else -1
            entry_price = row["close"]
            entry_time = row["time"]
            confidence = row["abs_prediction"]
            
            pair_data = stacked[stacked["pair"] == row["pair"]]
            future_mask = pair_data["time"] > entry_time
            future_prices = pair_data.loc[future_mask, "close"].head(36).values
            
            if len(future_prices) > 0:
                raw_pnl, exit_reason, bars_held = simulate_trade(
                    entry_price, direction, future_prices,
                    params["tp"], params["sl"], params["trailing"],
                    params["commission"], params["slippage"]
                )
                
                # Dynamic leverage
                if confidence >= 0.020:
                    leverage = params["max_leverage"]
                elif confidence >= 0.015:
                    leverage = params["max_leverage"] * 0.9
                elif confidence >= 0.010:
                    leverage = params["max_leverage"] * 0.8
                else:
                    leverage = params["max_leverage"] * 0.7
                
                position_size = 1.0 / params["top_k"]
                final_pnl = raw_pnl * leverage * position_size
                
                trades.append({
                    "date": day,
                    "pair": row["pair"],
                    "direction": direction,
                    "confidence": confidence,
                    "leverage": leverage,
                    "raw_pnl": raw_pnl,
                    "final_pnl": final_pnl,
                    "exit_reason": exit_reason,
                    "bars_held": bars_held,
                    "adx": row["adx"]
                })
                
                equity *= (1 + final_pnl)
                peak = max(peak, equity)
                max_dd = max(max_dd, (peak - equity) / peak)
    
    return pd.DataFrame(trades), equity, max_dd


def print_detailed_monthly_report(trades_df, strategy_name, test_start, test_end):
    """Печать детального помесячного отчёта"""
    if len(trades_df) == 0:
        print(f"\n{strategy_name}: Нет сделок")
        return {}
    
    trades_df["month"] = trades_df["date"].dt.to_period("M")
    
    print(f"\n{'='*100}")
    print(f"  {strategy_name}")
    print(f"{'='*100}")
    
    equity = 1.0
    peak = 1.0
    monthly_stats = []
    
    for month, group in trades_df.groupby("month"):
        month_start_equity = equity
        winning = group[group["final_pnl"] > 0]
        losing = group[group["final_pnl"] <= 0]
        
        # Подсчёт equity
        for _, trade in group.iterrows():
            equity *= (1 + trade["final_pnl"])
            peak = max(peak, equity)
        
        month_return = (equity / month_start_equity - 1) * 100
        win_rate = len(winning) / len(group) * 100
        avg_pnl = group["final_pnl"].mean() * 100
        avg_leverage = group["leverage"].mean()
        num_days = group["date"].nunique()
        trades_per_day = len(group) / num_days if num_days > 0 else 0
        
        # Статистика по exit reasons
        exit_stats = group["exit_reason"].value_counts()
        tp_count = exit_stats.get("tp", 0)
        sl_count = exit_stats.get("sl", 0)
        trailing_count = exit_stats.get("trailing", 0)
        timeout_count = exit_stats.get("timeout", 0)
        
        # Средняя длительность сделки
        avg_bars = group["bars_held"].mean()
        
        # Лучшая и худшая сделка
        best_trade = group.loc[group["final_pnl"].idxmax()]
        worst_trade = group.loc[group["final_pnl"].idxmin()]
        
        # Средняя уверенность
        avg_confidence = group["confidence"].mean() * 100
        
        # Распределение по парам
        pair_stats = group.groupby("pair").agg({
            "final_pnl": ["count", "sum"]
        })
        pair_stats.columns = ["trades", "total_pnl"]
        best_pair = pair_stats.loc[pair_stats["total_pnl"].idxmax()]
        worst_pair = pair_stats.loc[pair_stats["total_pnl"].idxmin()]
        
        monthly_stats.append({
            "month": str(month),
            "return": month_return,
            "trades": len(group),
            "wins": len(winning),
            "losses": len(losing),
            "win_rate": win_rate,
            "avg_pnl": avg_pnl,
            "avg_leverage": avg_leverage,
            "trades_per_day": trades_per_day,
            "equity": equity,
            "tp_count": tp_count,
            "sl_count": sl_count,
            "trailing_count": trailing_count,
            "timeout_count": timeout_count,
            "avg_bars": avg_bars,
            "avg_confidence": avg_confidence,
            "best_trade_pnl": best_trade["final_pnl"] * 100,
            "best_trade_pair": best_trade["pair"],
            "worst_trade_pnl": worst_trade["final_pnl"] * 100,
            "worst_trade_pair": worst_trade["pair"],
            "best_pair": best_pair.name,
            "best_pair_pnl": best_pair["total_pnl"].sum() * 100,
            "worst_pair": worst_pair.name,
            "worst_pair_pnl": worst_pair["total_pnl"].sum() * 100
        })
        
        # Печать детального отчёта по месяцу
        sign = "+" if month_return >= 0 else ""
        print(f"\n  ┌{'─'*98}┐")
        print(f"  │ {str(month):^96} │")
        print(f"  ├{'─'*98}┤")
        print(f"  │  Доходность: {sign}{month_return:.2f}%{' '*80}│")
        print(f"  │  Equity: ${equity:.4f}{' '*82}│")
        print(f"  │  Сделок: {len(group)} ({trades_per_day:.1f}/день) | Win: {len(winning)} | Loss: {len(losing)} | Win%: {win_rate:.1f}%{' '*20}│")
        print(f"  │  Avg PnL: {avg_pnl:+.4f}% | Avg Leverage: {avg_leverage:.2f}x | Avg Confidence: {avg_confidence:.2f}%{' '*26}│")
        print(f"  │  Avg Bars Held: {avg_bars:.1f}{' '*78}│")
        print(f"  ├{'─'*98}┤")
        print(f"  │  Exit Reasons: TP={tp_count} | SL={sl_count} | Trailing={trailing_count} | Timeout={timeout_count}{' '*28}│")
        print(f"  ├{'─'*98}┤")
        print(f"  │  Лучшая сделка: {best_trade['pair']} {best_trade['final_pnl']*100:+.4f}%{' '*58}│")
        print(f"  │  Худшая сделка: {worst_trade['pair']} {worst_trade['final_pnl']*100:+.4f}%{' '*58}│")
        print(f"  ├{'─'*98}┤")
        print(f"  │  Лучшая пара: {best_pair.name} ({best_pair['total_pnl'].sum()*100:+.2f}%){' '*56}│")
        print(f"  │  Худшая пара: {worst_pair.name} ({worst_pair['total_pnl'].sum()*100:+.2f}%){' '*56}│")
        print(f"  └{'─'*98}┘")
    
    # Итоги
    total_return = (equity - 1) * 100
    total_trades = len(trades_df)
    total_wins = len(trades_df[trades_df["final_pnl"] > 0])
    total_win_rate = total_wins / total_trades * 100
    num_months = len(monthly_stats)
    avg_monthly = total_return / num_months
    avg_trades_per_day = total_trades / (test_end - test_start).days
    
    positive_months = sum(1 for r in monthly_stats if r["return"] > 0)
    negative_months = sum(1 for r in monthly_stats if r["return"] <= 0)
    
    print(f"\n  {'='*100}")
    print(f"  ИТОГО: {strategy_name}")
    print(f"  {'='*100}")
    print(f"  Период: {monthly_stats[0]['month']} → {monthly_stats[-1]['month']} ({num_months} месяцев)")
    print(f"  Общая доходность: {total_return:+.2f}%")
    print(f"  Средняя месячная: {avg_monthly:+.2f}%")
    print(f"  Максимальная просадка: {max_dd*100:.2f}%")
    print(f"  Всего сделок: {total_trades}")
    print(f"  Сделок в день: {avg_trades_per_day:.2f}")
    print(f"  Win Rate: {total_win_rate:.1f}%")
    print(f"  Прибыльных месяцев: {positive_months}/{num_months} ({positive_months/num_months*100:.0f}%)")
    print(f"  Убыточных месяцев: {negative_months}/{num_months}")
    print(f"  Финальный капитал: ${equity:.4f}")
    
    if monthly_stats:
        best_month = max(monthly_stats, key=lambda x: x["return"])
        worst_month = min(monthly_stats, key=lambda x: x["return"])
        print(f"  Лучший месяц: {best_month['month']} ({best_month['return']:+.2f}%)")
        print(f"  Худший месяц: {worst_month['month']} ({worst_month['return']:+.2f}%)")
    
    print(f"  {'='*100}")
    
    return monthly_stats


def main():
    print("="*100)
    print("  ДЕТАЛЬНЫЙ ПОМЕСЯЧНЫЙ ОТЧЁТ")
    print("  Сравнение трёх версий стратегии")
    print("="*100)
    
    # Загрузка данных
    global_start = pd.Timestamp("2024-07-01")
    global_end = pd.Timestamp("2026-06-16 23:55")
    pairs = get_pairs()[:10]
    
    print(f"\nЗагрузка данных для {len(pairs)} пар...")
    all_data = {}
    for pair in pairs:
        df = load_pair(pair, global_start, global_end)
        if df is not None:
            df = compute_pair_features(df)
            all_data[pair] = df
            print(f"  ✓ {pair}: {len(df)} rows")
    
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
    
    exclude = set(PRICE_COLS + ["time", "pair", "target_12"])
    feature_cols = [c for c in stacked.columns if c not in exclude and pd.api.types.is_numeric_dtype(stacked[c])]
    
    # Параметры стратегий
    test_start = pd.Timestamp("2024-10-01")
    test_end = pd.Timestamp("2026-06-16 23:55")
    
    strategies = {
        "Original (Baseline)": {
            "confidence_threshold": 0.010,
            "tp": 0.025,
            "sl": 0.015,
            "trailing": 0.015,
            "top_k": 3,
            "max_leverage": 4.0,
            "max_dd_limit": 1.0,  # Без лимита
            "adx_threshold": 0,  # Без ADX фильтра
            "train_window": 60,
            "retrain_freq": 7,
            "min_train_rows": 5000,
            "commission": 0.0005,
            "slippage": 0.0005
        },
        "Optimized (Conservative)": {
            "confidence_threshold": 0.012,
            "tp": 0.020,
            "sl": 0.012,
            "trailing": 0.012,
            "top_k": 5,
            "max_leverage": 2.5,
            "max_dd_limit": 0.15,
            "adx_threshold": 25,
            "train_window": 60,
            "retrain_freq": 7,
            "min_train_rows": 5000,
            "commission": 0.0005,
            "slippage": 0.0005
        },
        "Aggressive (Recommended)": {
            "confidence_threshold": 0.008,
            "tp": 0.018,
            "sl": 0.010,
            "trailing": 0.010,
            "top_k": 8,
            "max_leverage": 3.0,
            "max_dd_limit": 0.20,
            "adx_threshold": 20,
            "train_window": 60,
            "retrain_freq": 7,
            "min_train_rows": 5000,
            "commission": 0.0005,
            "slippage": 0.0005
        }
    }
    
    all_results = {}
    
    for strategy_name, params in strategies.items():
        print(f"\n\n{'#'*100}")
        print(f"#  Запуск: {strategy_name}")
        print(f"{'#'*100}")
        
        trades_df, final_equity, max_dd = run_strategy(
            stacked, feature_cols, test_start, test_end, params
        )
        
        monthly_stats = print_detailed_monthly_report(
            trades_df, strategy_name, test_start, test_end
        )
        
        all_results[strategy_name] = {
            "trades": trades_df,
            "monthly_stats": monthly_stats,
            "final_equity": final_equity,
            "max_dd": max_dd
        }
    
    # Финальное сравнение
    print(f"\n\n{'='*100}")
    print(f"  ФИНАЛЬНОЕ СРАВНЕНИЕ")
    print(f"{'='*100}")
    print(f"{'Метрика':<35} {'Original':>20} {'Optimized':>20} {'Aggressive':>20}")
    print(f"{'-'*100}")
    
    for strategy_name, results in all_results.items():
        if results["monthly_stats"]:
            total_return = (results["final_equity"] - 1) * 100
            num_months = len(results["monthly_stats"])
            avg_monthly = total_return / num_months if num_months > 0 else 0
            total_trades = len(results["trades"])
            trades_per_day = total_trades / (test_end - test_start).days
            win_rate = len(results["trades"][results["trades"]["final_pnl"] > 0]) / total_trades * 100 if total_trades > 0 else 0
    
    # Печать сравнения
    metrics = {}
    for strategy_name, results in all_results.items():
        if results["monthly_stats"]:
            total_return = (results["final_equity"] - 1) * 100
            num_months = len(results["monthly_stats"])
            avg_monthly = total_return / num_months if num_months > 0 else 0
            total_trades = len(results["trades"])
            trades_per_day = total_trades / (test_end - test_start).days
            win_rate = len(results["trades"][results["trades"]["final_pnl"] > 0]) / total_trades * 100 if total_trades > 0 else 0
            
            metrics[strategy_name] = {
                "total_return": total_return,
                "avg_monthly": avg_monthly,
                "max_dd": results["max_dd"] * 100,
                "trades_per_day": trades_per_day,
                "win_rate": win_rate
            }
    
    if metrics:
        orig = metrics.get("Original (Baseline)", {})
        opt = metrics.get("Optimized (Conservative)", {})
        agg = metrics.get("Aggressive (Recommended)", {})
        
        print(f"{'Общая доходность':<35} {orig.get('total_return', 0):>+19.2f}% {opt.get('total_return', 0):>+19.2f}% {agg.get('total_return', 0):>+19.2f}%")
        print(f"{'Средняя месячная':<35} {orig.get('avg_monthly', 0):>+19.2f}% {opt.get('avg_monthly', 0):>+19.2f}% {agg.get('avg_monthly', 0):>+19.2f}%")
        print(f"{'Максимальная просадка':<35} {orig.get('max_dd', 0):>19.2f}% {opt.get('max_dd', 0):>19.2f}% {agg.get('max_dd', 0):>19.2f}%")
        print(f"{'Сделок в день':<35} {orig.get('trades_per_day', 0):>19.2f} {opt.get('trades_per_day', 0):>19.2f} {agg.get('trades_per_day', 0):>19.2f}")
        print(f"{'Win Rate':<35} {orig.get('win_rate', 0):>19.1f}% {opt.get('win_rate', 0):>19.1f}% {agg.get('win_rate', 0):>19.1f}%")
    
    print(f"{'='*100}")
    print(f"\n  ✅ Отчёт завершён!")
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
