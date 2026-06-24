#!/usr/bin/env python3
"""
SMC XGBoost Model Backtest — полный тест на MOEX + крипто.
Генерирует отчёт по месяцам, по сделкам, итоговый результат.

Использует модель: backend/data/moex/results/smc_xgb_model.pkl
"""

import os, sys, json, pickle, warnings, argparse
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# Пути: ищем в нескольких местах (хостовые и контейнерные)
SCRIPT_DIR = Path(__file__).parent

_candidates = [
    SCRIPT_DIR / 'backend' / 'data' / 'moex',
    SCRIPT_DIR / 'data' / 'moex',
    Path('/app/data/moex'),
    Path('/home/rus/AIprojectFree/backend/data/moex'),
]
MODEL_PATH = None
MOEX_DATA_DIR = None
for cand in _candidates:
    if (cand / 'results' / 'smc_xgb_model.pkl').exists():
        MODEL_PATH = cand / 'results' / 'smc_xgb_model.pkl'
        MOEX_DATA_DIR = cand
        break
if MODEL_PATH is None:
    MODEL_PATH = SCRIPT_DIR / 'backend' / 'data' / 'moex' / 'results' / 'smc_xgb_model.pkl'
    MOEX_DATA_DIR = SCRIPT_DIR / 'backend' / 'data' / 'moex'

_crypto_candidates = [
    SCRIPT_DIR / 'ml_training' / 'data' / 'crypto_5min',
    Path('/app/ml_training/data/crypto_5min'),
]
CRYPTO_DATA_DIR = None
for cand in _crypto_candidates:
    if cand.exists():
        CRYPTO_DATA_DIR = cand
        break
if CRYPTO_DATA_DIR is None:
    CRYPTO_DATA_DIR = SCRIPT_DIR / 'ml_training' / 'data' / 'crypto_5min'
OUTPUT_DIR = Path(__file__).parent / 'smc_report'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Параметры бэктеста ────────────────────────────────────────────────
RISK_PCT = 0.58           # 58% риск на сделку
LEVERAGE = 25             # плечо
SL_ATR_MULT = 1.5         # SL = ATR * mult
TP_ATR_MULT = 3.0         # TP = ATR * mult
MIN_CONFIDENCE = 0.3      # мин. уверенность модели
SCORE_THRESHOLD = 0.25    # порог скоров
MOMENTUM_FILTER = False   # трендовый фильтр
TRAIL_1_5R = False        # трейлинг-стоп после 1.5R профита
MOMENTUM_FAST = 10        # быстрая MA для фильтра
MOMENTUM_SLOW = 30        # медленная MA для фильтра

# ─── Функции фич SMC модели (23 фичи) ──────────────────────────────────

def compute_smc_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вычисляет 23 фичи для SMC XGBoost модели.
    df должен содержать колонки: open, high, low, close, volume, time
    """
    df = df.copy().sort_values('time').reset_index(drop=True)

    c = df['close'].astype(float)
    h = df['high'].astype(float)
    l = df['low'].astype(float)
    o = df['open'].astype(float)
    v = df['volume'].astype(float)

    # 1-4: Returns
    df['ret_1'] = c.pct_change(1)
    df['ret_3'] = c.pct_change(3)
    df['ret_5'] = c.pct_change(5)
    df['ret_10'] = c.pct_change(10)

    # 5-6: Volatility
    log_ret = np.log(c / c.shift(1))
    df['vol_5'] = log_ret.rolling(5).std()
    df['vol_10'] = log_ret.rolling(10).std()

    # 7-11: Candle patterns
    candle_range = (h - l).replace(0, np.nan)
    df['candle_range_ratio'] = candle_range / c
    body = (c - o).abs()
    df['body_ratio'] = body / candle_range
    df['upper_wick'] = (h - np.maximum(o, c)) / candle_range
    df['lower_wick'] = (np.minimum(o, c) - l) / candle_range
    df['is_bear'] = (c < o).astype(float)

    # 12-14: Volume ratios
    df['vol_ratio_5'] = v / v.rolling(5).mean().replace(0, np.nan)
    df['vol_ratio_20'] = v / v.rolling(20).mean().replace(0, np.nan)
    df['vol_trend'] = v.rolling(5).mean() / v.rolling(20).mean().replace(0, np.nan)

    # 15: ATR ratio
    tr = pd.concat([
        (h - l).abs(),
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs()
    ], axis=1).max(axis=1)
    atr_14 = tr.rolling(14).mean()
    df['atr_ratio'] = atr_14 / c.replace(0, np.nan)

    # 16-17: RSI
    delta = c.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))
    df['rsi_slope'] = df['rsi'].diff(3) / 3

    # 18: Price position in 20-period range
    h20 = h.rolling(20).max()
    l20 = l.rolling(20).min()
    df['price_position_20'] = (c - l20) / (h20 - l20).replace(0, np.nan)

    # 19-20: HH/LL breaks
    df['hh_break'] = (h > h.rolling(5).max().shift(1)).astype(float)
    df['ll_break'] = (l < l.rolling(5).min().shift(1)).astype(float)

    # 21-22: Swing points
    df['is_swing_high'] = ((h > h.shift(1)) & (h > h.shift(-1))).astype(float)
    df['is_swing_low'] = ((l < l.shift(1)) & (l < l.shift(-1))).astype(float)

    # 23: Час
    if 'time' in df.columns:
        df['hour'] = pd.to_datetime(df['time']).dt.hour.astype(float)
    elif hasattr(df.index, 'hour'):
        df['hour'] = df.index.hour.astype(float)

    # Заполняем NaN
    fill_cols = [c for c in df.columns if c not in ['open', 'high', 'low', 'close', 'volume', 'ticker', 'time']]
    df[fill_cols] = df[fill_cols].fillna(0)

    return df


def load_smc_model():
    """Загружает SMC XGBoost модель."""
    if not MODEL_PATH.exists():
        alt = Path('/app/data/moex/results/smc_xgb_model.pkl')
        if alt.exists():
            with open(alt, 'rb') as f:
                return pickle.load(f)
        raise FileNotFoundError(f'Model not found at {MODEL_PATH}')
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)


# ─── Загрузка данных ──────────────────────────────────────────────────

def load_moex_data(symbol: str) -> pd.DataFrame:
    """Загружает MOEX parquet данные для одного тикера."""
    path = MOEX_DATA_DIR / f'{symbol}.parquet'
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df['time'] = pd.to_datetime(df['time'])
    # Некоторые parquet содержат 'ticker'; удаляем
    for c in ['ticker']:
        if c in df.columns:
            df = df.drop(columns=[c])
    df = df.sort_values('time').reset_index(drop=True)
    return df


def load_crypto_data(symbol: str) -> pd.DataFrame:
    """Загружает крипто 5-min CSV и ресемплит до 1h."""
    sym = symbol.lower()
    path5 = CRYPTO_DATA_DIR / f'{sym}_5m.csv'
    if not path5.exists():
        return None
    df = pd.read_csv(path5, parse_dates=['time'])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values('time').reset_index(drop=True)
    # Ресемпл до 1h
    df = df.set_index('time').resample('1h').agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum'
    }).dropna().reset_index()
    return df


# ─── Бэктест ──────────────────────────────────────────────────────────

def simulate_trade(entry_idx, df, pred_dir, entry_price, atr_val, confidence_val, entry_time):
    """Симулирует одну сделку с SL/TP и трейлинг-стопом. Возвращает dict или None."""
    direction = pred_dir
    atr_pct = atr_val / entry_price if entry_price > 0 else 0.01
    atr_sl = atr_pct * SL_ATR_MULT
    atr_tp = atr_pct * TP_ATR_MULT
    
    sl = entry_price * (1 - direction * atr_sl)
    tp = entry_price * (1 + direction * atr_tp)
    risk_r = abs(entry_price - sl)  # R = initial risk in price units
    
    max_lookahead = min(entry_idx + 100, len(df))
    if entry_idx + 1 >= max_lookahead:
        return None
    
    exit_price = None
    trail_activated = False
    best_price = entry_price
    
    for j in range(entry_idx + 1, max_lookahead):
        row = df.iloc[j]
        high, low = row['high'], row['low']
        
        if direction == 1:
            # Обновляем лучшую цену
            if high > best_price:
                best_price = high
            # Активируем трейлинг после 1.5R профита
            if TRAIL_1_5R and not trail_activated and (best_price - entry_price) >= 1.5 * risk_r:
                trail_activated = True
                sl = max(sl, entry_price)  # подтягиваем SL к безубытку
            if trail_activated:
                # Трейлим SL на 1.5R от лучшей цены
                trail_sl = best_price - 1.5 * risk_r
                if trail_sl > sl:
                    sl = trail_sl
            if low <= sl:
                exit_price = sl
                break
            if not TRAIL_1_5R and high >= tp:
                exit_price = tp
                break
        else:
            if low < best_price:
                best_price = low
            if TRAIL_1_5R and not trail_activated and (entry_price - best_price) >= 1.5 * risk_r:
                trail_activated = True
                sl = min(sl, entry_price)
            if trail_activated:
                trail_sl = best_price + 1.5 * risk_r
                if trail_sl < sl:
                    sl = trail_sl
            if high >= sl:
                exit_price = sl
                break
            if not TRAIL_1_5R and low <= tp:
                exit_price = tp
                break
    
    if exit_price is None:
        exit_price = df.iloc[min(entry_idx + 1, len(df) - 1)]['close']
    
    pnl_pct = (exit_price / entry_price - 1) * direction
    return {
        'entry_time': entry_time,
        'direction': 'LONG' if direction > 0 else 'SHORT',
        'entry': entry_price,
        'exit': exit_price,
        'sl': sl,
        'tp': tp,
        'pnl_pct': round(pnl_pct * LEVERAGE, 4),
        'confidence': round(confidence_val, 3),
    }


def run_backtest(symbol: str, df: pd.DataFrame, model_data: dict) -> list:
    """Запускает бэктест для одного символа."""
    model = model_data['model']
    feature_names = model_data['feature_names']
    threshold = model_data.get('threshold', 0.3)
    score_threshold = model_data.get('score_threshold', 0.25)
    
    # Вычисляем фичи
    feat_df = compute_smc_features(df)
    
    # Проверяем наличие всех фич
    for f in feature_names:
        if f not in feat_df.columns:
            feat_df[f] = 0.0
    
    # Фильтруем только нужные фичи
    X = feat_df[feature_names].fillna(0).values
    
    # Предсказания
    proba = model.predict_proba(X)
    class_idx = 1 if model.classes_[1] > 0 else 1
    conf = np.abs(proba[:, class_idx] - 0.5) * 2
    
    # Сигнал: -1 (шорт), 0 (нет), +1 (лонг)
    preds = (proba[:, class_idx] > 0.5 + score_threshold).astype(int) * 2 - 1
    preds[conf < threshold] = 0
    
    # ATR для SL/TP (в абсолютных единицах)
    h = df['high'].values.astype(float)
    l = df['low'].values.astype(float)
    c = df['close'].values.astype(float)
    
    tr = np.maximum(np.maximum(np.abs(h - l), np.abs(h - np.roll(c, 1))), np.abs(l - np.roll(c, 1)))
    tr[:1] = np.nan
    atr_arr = pd.Series(tr).rolling(14).mean().values
    
    # Собираем всё в один DataFrame с числовым индексом
    result_df = pd.DataFrame({
        'pred': preds,
        'confidence': conf,
        'atr': atr_arr,
        'close': df['close'].values if isinstance(df, pd.DataFrame) else c,
        'high': df['high'].values if isinstance(df, pd.DataFrame) else h,
        'low': df['low'].values if isinstance(df, pd.DataFrame) else l,
    })
    if 'time' in df.columns:
        result_df['time'] = df['time'].values
    elif hasattr(df.index, 'values'):
        result_df['time'] = df.index.values
    
    WARMUP = 100
    if len(result_df) <= WARMUP:
        return []
    
    # Momentum filter: SMA crossover
    if MOMENTUM_FILTER:
        c_arr = result_df['close'].values.astype(float)
        sma_fast = pd.Series(c_arr).rolling(MOMENTUM_FAST).mean().values
        sma_slow = pd.Series(c_arr).rolling(MOMENTUM_SLOW).mean().values
        result_df['momentum_up'] = sma_fast > sma_slow
    else:
        result_df['momentum_up'] = True
    
    # Симуляция сделок
    trades = []
    for idx in range(WARMUP, len(result_df)):
        row = result_df.iloc[idx]
        if row['pred'] == 0 or pd.isna(row['atr']) or row['atr'] == 0:
            continue
        # Momentum filter: LONG only when uptrend, SHORT only when downtrend
        if MOMENTUM_FILTER:
            if row['pred'] > 0 and not row['momentum_up']:
                continue
            if row['pred'] < 0 and row['momentum_up']:
                continue
        
        trade = simulate_trade(
            entry_idx=idx,
            df=result_df,
            pred_dir=row['pred'],
            entry_price=row['close'],
            atr_val=row['atr'],
            confidence_val=row['confidence'],
            entry_time=row['time'],
        )
        if trade:
            trade['symbol'] = symbol
            trades.append(trade)
    
    return trades


# ─── Отчёты ────────────────────────────────────────────────────────────

def generate_report(all_trades: list, symbols: list):
    """Генерирует полный отчёт."""
    if not all_trades:
        print("Нет сделок для отчёта.")
        return
    
    df = pd.DataFrame(all_trades)
    df['entry_time'] = pd.to_datetime(df['entry_time'])
    df['month'] = df['entry_time'].dt.to_period('M')
    
    # Итоговая статистика
    total_trades = len(df)
    wins = df[df['pnl_pct'] > 0]
    losses = df[df['pnl_pct'] <= 0]
    win_rate = len(wins) / total_trades * 100 if total_trades else 0
    
    total_pnl_pct = df['pnl_pct'].sum()
    avg_win = wins['pnl_pct'].mean() if len(wins) else 0
    avg_loss = losses['pnl_pct'].mean() if len(losses) else 0
    profit_factor = abs(wins['pnl_pct'].sum() / losses['pnl_pct'].sum()) if len(losses) and losses['pnl_pct'].sum() != 0 else float('inf')
    
    # Просадка (equity curve)
    df_sorted = df.sort_values('entry_time')
    equity = (1 + df_sorted['pnl_pct'] / 100).cumprod()
    peak = equity.cummax()
    drawdown = (equity - peak) / peak * 100
    max_dd = drawdown.min()
    
    # Средние TP/SL (реализованные расстояния)
    tp_hits = df_sorted[df_sorted['pnl_pct'] > 0]
    sl_hits = df_sorted[df_sorted['pnl_pct'] <= 0]
    avg_tp = tp_hits['pnl_pct'].mean() if len(tp_hits) else 0
    avg_sl = sl_hits['pnl_pct'].mean() if len(sl_hits) else 0
    
    # Средние установленные TP/SL (до сделки)
    avg_tp_target = df['tp'].mean() if 'tp' in df.columns else avg_tp
    avg_sl_target = df['sl'].mean() if 'sl' in df.columns else avg_sl
    
    # По месяцам
    monthly = df.groupby('month').agg(
        trades=('pnl_pct', 'count'),
        return_pct=('pnl_pct', 'sum'),
        win_rate=('pnl_pct', lambda x: (x > 0).mean() * 100),
        avg_pnl=('pnl_pct', 'mean'),
    )
    
    # По символам
    by_symbol = df.groupby('symbol').agg(
        trades=('pnl_pct', 'count'),
        return_pct=('pnl_pct', 'sum'),
        win_rate=('pnl_pct', lambda x: (x > 0).mean() * 100),
        avg_return=('pnl_pct', 'mean'),
    ).sort_values('return_pct', ascending=False)
    
    # Вывод
    print("=" * 70)
    print(f"  SMC XGBoost MODEL BACKTEST REPORT")
    print(f"  Дата: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 70)
    print(f"\n  Символов: {len(symbols)}")
    print(f"  Всего сделок: {total_trades}")
    print(f"\n  Суммарная доходность: {total_pnl_pct:+.2f}%")
    print(f"  Win Rate: {win_rate:.1f}%")
    print(f"  Profit Factor: {profit_factor:.2f}")
    print(f"  Max Drawdown: {max_dd:.2f}%")
    print(f"  Средняя прибыльная сделка: {avg_win:+.2f}%")
    print(f"  Средняя убыточная сделка: {avg_loss:+.2f}%")
    print(f"  Средний TP (реализованный): {avg_tp:+.2f}%")
    print(f"  Средний SL (реализованный): {avg_sl:+.2f}%")
    print(f"  Коэффициент Шарпа (приближ.): {df['pnl_pct'].mean() / df['pnl_pct'].std() * np.sqrt(len(df)):.2f}" if df['pnl_pct'].std() > 0 else "")
    
    print(f"\n{'─' * 70}")
    print(f"  ДОХОДНОСТЬ ПО МЕСЯЦАМ:")
    print(f"{'─' * 70}")
    print(f"  {'Месяц':<12} {'Сделки':<8} {'Доход%':<10} {'WinRate%':<10} {'Средняя%':<10}")
    print(f"  {'─' * 50}")
    for month, row in monthly.iterrows():
        print(f"  {str(month):<12} {row['trades']:<8} {row['return_pct']:>+7.2f}%  {row['win_rate']:>6.1f}%  {row['avg_pnl']:>+7.2f}%")
    print(f"  {'─' * 50}")
    print(f"  {'ИТОГО':<12} {total_trades:<8} {total_pnl_pct:>+7.2f}%  {win_rate:>6.1f}%  {df['pnl_pct'].mean():>+7.2f}%")
    
    print(f"\n{'─' * 70}")
    print(f"  ДОХОДНОСТЬ ПО СИМВОЛАМ:")
    print(f"{'─' * 70}")
    print(f"  {'Символ':<10} {'Сделки':<8} {'Доход%':<12} {'WinRate%':<10} {'Средняя%':<10}")
    print(f"  {'─' * 50}")
    for symbol, row in by_symbol.head(20).iterrows():
        print(f"  {str(symbol):<10} {row['trades']:<8} {row['return_pct']:>+9.2f}%  {row['win_rate']:>6.1f}%  {row['avg_return']:>+7.2f}%")
    if len(by_symbol) > 20:
        print(f"  ... и ещё {len(by_symbol) - 20} символов")
    
    # Сохраняем отчёт
    report = {
        'date': datetime.now().isoformat(),
        'symbols_tested': len(symbols),
        'total_trades': total_trades,
        'total_return_pct': round(total_pnl_pct, 2),
        'win_rate': round(win_rate, 1),
        'profit_factor': round(profit_factor, 2),
        'max_drawdown_pct': round(max_dd, 2),
        'avg_win_pct': round(avg_win, 2),
        'avg_loss_pct': round(avg_loss, 2),
        'monthly': {str(k): {'trades': int(v['trades']), 'return_pct': round(v['return_pct'], 2), 'win_rate': round(v['win_rate'], 1)} 
                    for k, v in monthly.iterrows()},
        'symbols': {str(k): {'trades': int(v['trades']), 'return_pct': round(v['return_pct'], 2), 'win_rate': round(v['win_rate'], 1)}
                    for k, v in by_symbol.iterrows()},
    }
    
    report_path = OUTPUT_DIR / 'smc_backtest_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n  Отчёт сохранён: {report_path}")
    
    # Сохраняем все сделки
    trades_path = OUTPUT_DIR / 'all_trades.csv'
    df_out = df.copy()
    if 'month' in df_out.columns:
        df_out = df_out.drop(columns=['month'])
    df_out.to_csv(trades_path, index=False)
    print(f"  Сделки сохранены: {trades_path}")
    
    return report


# ─── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='SMC Model Backtest')
    parser.add_argument('--symbols', type=str, help='Символы через запятую или "all"')
    parser.add_argument('--type', type=str, choices=['moex', 'crypto', 'all'], default='all')
    parser.add_argument('--limit', type=int, default=0, help='Лимит символов')
    args = parser.parse_args()
    
    print("Загрузка SMC XGBoost модели...")
    model_data = load_smc_model()
    print(f"  Версия: {model_data.get('version', 'unknown')}")
    print(f"  Фич: {len(model_data.get('feature_names', []))}")
    print(f"  Threshold: {model_data.get('threshold', 'N/A')}")
    
    # Собираем символы
    symbols_to_test = []
    
    if args.symbols and args.symbols != 'all':
        symbols_to_test = [s.strip().upper() for s in args.symbols.split(',')]
    else:
        if args.type in ('moex', 'all'):
            # MOEX символы
            moex_files = sorted(MOEX_DATA_DIR.glob('*.parquet'))
            for f in moex_files:
                symbols_to_test.append(f.stem)
            print(f"  MOEX: {len(moex_files)} parquet files")
        
        if args.type in ('crypto', 'all'):
            # Крипто символы
            crypto_files = sorted(CRYPTO_DATA_DIR.glob('*_5m.csv'))
            for f in crypto_files:
                sym = f.stem.replace('_5m', '').upper()
                if sym not in symbols_to_test:
                    symbols_to_test.append(sym)
            print(f"  Crypto: {len(crypto_files)} CSV files")
    
    if args.limit > 0:
        symbols_to_test = symbols_to_test[:args.limit]
    
    print(f"\nВсего символов для теста: {len(symbols_to_test)}")
    
    # Запускаем бэктест
    all_trades = []
    tested = 0
    
    for i, symbol in enumerate(symbols_to_test):
        if i % 10 == 0 and i > 0:
            print(f"  Прогресс: {i}/{len(symbols_to_test)} (сделок: {len(all_trades)})")
        
        # Загружаем данные
        df = load_moex_data(symbol)
        source = 'MOEX'
        
        if df is None:
            df = load_crypto_data(symbol)
            source = 'CRYPTO'
        
        if df is None or len(df) < 200:
            continue
        
        # Запускаем бэктест
        try:
            trades = run_backtest(symbol, df, model_data)
            if trades:
                for t in trades:
                    t['source'] = source
                all_trades.extend(trades)
                tested += 1
        except Exception as e:
            print(f"  Ошибка для {symbol}: {e}")
    
    print(f"\nУспешно протестировано: {tested}/{len(symbols_to_test)} символов")
    print(f"Всего сделок: {len(all_trades)}")
    
    # Генерируем отчёт
    if all_trades:
        report = generate_report(all_trades, symbols_to_test)
    else:
        print("Нет сделок — проверьте данные и параметры.")
        return
    
    # Выводим лучшие/худшие символы
    print(f"\n{'─' * 70}")
    print(f"  ЛУЧШИЕ 5:")
    for _, row in pd.DataFrame(report['symbols']).T.sort_values('return_pct', ascending=False).head(5).iterrows():
        print(f"    {row.name}: {row['return_pct']:+.2f}% ({row['trades']} сделок, WR: {row['win_rate']:.1f}%)")
    
    print(f"\n  ХУДШИЕ 5:")
    for _, row in pd.DataFrame(report['symbols']).T.sort_values('return_pct').head(5).iterrows():
        print(f"    {row.name}: {row['return_pct']:+.2f}% ({row['trades']} сделок, WR: {row['win_rate']:.1f}%)")


if __name__ == '__main__':
    main()
