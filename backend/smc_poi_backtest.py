#!/usr/bin/env python3
"""
POI_RTO + ML Backtest — полный тест SMC стратегии на MOEX + крипто.
"""

import os, sys, json, pickle, warnings, argparse, glob
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent / 'backend'))
from app.ml.smc_strategy import SMCStrategy, POISignal

MODEL_TYPES = {'stocks': SMCStrategy('stocks'), 'futures': SMCStrategy('futures')}


def get_strategy(symbol: str) -> SMCStrategy:
    """Выбирает модель: futures только для явных фьючерсов."""
    if 'fut_' in symbol:
        return MODEL_TYPES['futures']
    return MODEL_TYPES['stocks']

OUTPUT_DIR = Path(__file__).parent / 'smc_report'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MOEX_DATA_DIR = Path('/app/data/moex')
CRYPTO_DATA_DIR = Path('/app/ml_training/data/crypto_5min')
if not MOEX_DATA_DIR.exists():
    MOEX_DATA_DIR = Path('/home/rus/AIprojectFree/backend/data/moex')
if not CRYPTO_DATA_DIR.exists():
    CRYPTO_DATA_DIR = Path('/home/rus/AIprojectFree/ml_training/data/crypto_5min')


def load_moex_data(symbol: str) -> pd.DataFrame:
    path = MOEX_DATA_DIR / f'{symbol}.parquet'
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df['time'] = pd.to_datetime(df['time'])
    for c in ['ticker']:
        if c in df.columns: df = df.drop(columns=[c])
    df = df.sort_values('time').reset_index(drop=True)
    return df


def load_crypto_data(symbol: str) -> pd.DataFrame:
    sym = symbol.lower()
    path5 = CRYPTO_DATA_DIR / f'{sym}_5m.csv'
    if not path5.exists():
        return None
    df = pd.read_csv(path5, parse_dates=['time'])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values('time').reset_index(drop=True)
    # Resample to 1h
    df = df.set_index('time').resample('1h').agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum'
    }).dropna().reset_index()
    return df


RISK_PCT = 0.025
MAX_LEVERAGE = 5
TREND_EXIT = True
MOMENTUM_FILTER = True

COMMISSION_PCT = 0.0005   # 0.05% комиссии брокера за сделку
SLIPPAGE_PCT = 0.001      # 0.1% проскальзывание на вход
SWING_LB = 3               # баров для подтверждения свинга


def simulate_trade(signal: POISignal, df: pd.DataFrame) -> dict:
    """Симулирует сделку с комиссиями, проскальзыванием и компаунд-расчётом PnL."""
    entry_idx = signal.entry_idx
    entry = signal.entry_price
    direction = signal.direction
    sl = signal.sl
    tp = signal.tp
    risk_r = abs(entry - sl)
    sl_pct = risk_r / entry if entry > 0 else 0.01
    position_mult = min(RISK_PCT / sl_pct, MAX_LEVERAGE) if sl_pct > 0 else 0
    if position_mult <= 0:
        return None

    # Проскальзывание на входе: исполняемся по entry ± slippage
    if direction == 1:
        entry_price = entry * (1 + SLIPPAGE_PCT)
    else:
        entry_price = entry * (1 - SLIPPAGE_PCT)

    max_lookahead = min(entry_idx + 100, len(df))
    if entry_idx + 1 >= max_lookahead:
        return None

    ohlc = df[['open', 'high', 'low', 'close']].values
    exit_price = None
    trail_activated = False
    best_price = entry_price
    reversal_count = 0

    for j in range(entry_idx + 1, max_lookahead):
        high, low, close = ohlc[j][1], ohlc[j][2], ohlc[j][3]

        if direction == 1:
            if high > best_price:
                best_price = high
            if not trail_activated and (best_price - entry_price) >= 1.5 * risk_r:
                trail_activated = True
                sl = max(sl, entry_price)
            if trail_activated:
                sl = max(sl, best_price - 1.5 * risk_r)
            if low <= sl:
                exit_price = sl
                break
            if high >= tp:
                exit_price = tp
                break
            if not trail_activated:
                if close < entry_price:
                    reversal_count += 1
                    if reversal_count >= 2:
                        exit_price = close
                        break
                else:
                    reversal_count = 0
        else:
            if low < best_price:
                best_price = low
            if not trail_activated and (entry_price - best_price) >= 1.5 * risk_r:
                trail_activated = True
                sl = min(sl, entry_price)
            if trail_activated:
                sl = min(sl, best_price + 1.5 * risk_r)
            if high >= sl:
                exit_price = sl
                break
            if low <= tp:
                exit_price = tp
                break
            if not trail_activated:
                if close > entry_price:
                    reversal_count += 1
                    if reversal_count >= 2:
                        exit_price = close
                        break
                else:
                    reversal_count = 0

    if exit_price is None:
        exit_price = ohlc[min(entry_idx + 1, len(df) - 1)][3]

    move = (exit_price / entry_price - 1) * direction
    # Комиссии: 0.05% на вход + 0.05% на выход от суммы сделки
    cost_pct = position_mult * (COMMISSION_PCT * 2 + SLIPPAGE_PCT)
    pnl_pct = move * position_mult - cost_pct

    return {
        'entry_time': str(df.iloc[entry_idx]['time']),
        'direction': 'LONG' if direction > 0 else 'SHORT',
        'entry': round(entry_price, 2),
        'exit': round(exit_price, 2),
        'sl': round(sl, 2),
        'tp': round(tp, 2),
        'pnl_pct': round(pnl_pct, 4),
        'confidence': round(signal.confidence, 3),
        'level_price': round(signal.level_price, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--type', choices=['moex', 'crypto', 'all'], default='moex')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--symbols', type=str, default='')
    parser.add_argument('--val-only', action='store_true', help='Only test validation (out-of-sample) symbols')
    args = parser.parse_args()

    print('Загрузка SMC стратегий...')
    stocks_strat = MODEL_TYPES['stocks']
    futures_strat = MODEL_TYPES['futures']
    print(f'  Stocks: {stocks_strat.status()["version"]}, фич: {stocks_strat.status()["features"]}')
    print(f'  Futures: {futures_strat.status()["version"]}, фич: {futures_strat.status()["features"]}')

    # Сбор символов
    symbols_to_test = []
    if args.symbols and args.symbols != 'all':
        symbols_to_test = [s.strip().upper() for s in args.symbols.split(',')]
    else:
        if args.type in ('moex', 'all'):
            moex_files = sorted(MOEX_DATA_DIR.glob('*.parquet'))
            for f in moex_files:
                if '_15m' in f.stem or '_30m' in f.stem: continue
                symbols_to_test.append(f.stem)
            print(f'MOEX: {len(moex_files)} files')
        if args.type in ('crypto', 'all'):
            crypto_files = sorted(CRYPTO_DATA_DIR.glob('*_5m.csv'))
            for f in crypto_files:
                sym = f.stem.replace('_5m', '').upper()
                if sym not in symbols_to_test:
                    symbols_to_test.append(sym)
            print(f'Crypto: {len(crypto_files)} files')

    if args.limit > 0:
        symbols_to_test = symbols_to_test[:args.limit]

    # Out-of-sample only: validation symbols
    if args.val_only:
        try:
            with open('/tmp/val_symbols.txt') as f:
                val_syms = {line.strip() for line in f if line.strip()}
            symbols_to_test = [s for s in symbols_to_test if s in val_syms]
            print(f'OOS validation: {len(symbols_to_test)} symbols')
        except FileNotFoundError:
            print('WARNING: /tmp/val_symbols.txt not found, testing all')

    print(f'Всего символов: {len(symbols_to_test)}')

    # Бэктест: собираем ВСЕ POI сигналы, ранжируем по proba, топ N в день
    TRADES_PER_DAY = 3  # макс сделок в день (цель: 1-2, используем 3 для отбора)
    all_raw_signals = []

    for i, symbol in enumerate(symbols_to_test):
        df = load_moex_data(symbol)
        source = 'MOEX'
        if df is None:
            df = load_crypto_data(symbol)
            source = 'CRYPTO'
        if df is None or len(df) < 200:
            continue

        strategy = get_strategy(symbol)
        try:
            signals = strategy.scan(df, symbol)
            for sig in signals:
                entry_time = df.iloc[sig.entry_idx]['time'] if hasattr(df, 'iloc') and sig.entry_idx < len(df) else pd.NaT
                all_raw_signals.append((sig, symbol, source, df, entry_time))
        except Exception as e:
            print(f'  Ошибка {symbol}: {e}')

        if (i + 1) % 20 == 0:
            print(f'  Прогресс: {i+1}/{len(symbols_to_test)} (raw сигналов: {len(all_raw_signals)})')

    print(f'\nВсего raw сигналов: {len(all_raw_signals)}')
    print(f'Ранжирование по proba, топ {TRADES_PER_DAY} в день...')

    # Группируем по дню, сортируем по proba внутри дня
    all_trades = []
    from collections import defaultdict
    daily_signals = defaultdict(list)
    for sig, symbol, source, df, entry_time in all_raw_signals:
        day = entry_time.date() if pd.notna(entry_time) else None
        if day is None:
            continue
        daily_signals[day].append((sig.confidence, sig, symbol, source, df))

    testable_days = 0
    for day in sorted(daily_signals.keys()):
        signals_day = daily_signals[day]
        # Сортируем по proba (confidence) убыванию
        signals_day.sort(key=lambda x: -x[0])
        top = signals_day[:TRADES_PER_DAY]
        for conf_raw, sig, symbol, source, df in top:
            trade = simulate_trade(sig, df)
            if trade:
                trade['symbol'] = symbol
                trade['source'] = source
                trade['confidence'] = round(conf_raw, 3)
                all_trades.append(trade)
        testable_days += 1

    print(f'Дней с сигналами: {testable_days}')
    print(f'Всего сделок: {len(all_trades)}')

    if not all_trades:
        print('Нет сделок.')
        return

    # Отчёт с компаунд-эквити (реалистичный PnL)
    df_trades = pd.DataFrame(all_trades)
    df_trades['entry_time'] = pd.to_datetime(df_trades['entry_time'])
    df_trades = df_trades.sort_values('entry_time').reset_index(drop=True)
    df_trades['month'] = df_trades['entry_time'].dt.to_period('M')

    total_trades = len(df_trades)
    wins = df_trades[df_trades['pnl_pct'] > 0]
    losses = df_trades[df_trades['pnl_pct'] <= 0]
    win_rate = len(wins) / total_trades * 100 if total_trades else 0
    avg_win = wins['pnl_pct'].mean() * 100 if len(wins) else 0
    avg_loss = losses['pnl_pct'].mean() * 100 if len(losses) else 0
    profit_factor = abs(wins['pnl_pct'].sum() / losses['pnl_pct'].sum()) if len(losses) and losses['pnl_pct'].sum() != 0 else float('inf')

    # Компаунд-эквити: капитал меняется после каждой сделки
    equity = 1.0
    equity_curve = []
    for _, trade in df_trades.iterrows():
        equity *= (1 + trade['pnl_pct'])
        equity_curve.append(equity)
    total_return = (equity - 1) * 100
    equity_arr = np.array(equity_curve)
    peak = np.maximum.accumulate(equity_arr)
    dd = (equity_arr - peak) / peak * 100
    max_dd = dd.min()

    # Помесячная доходность (компаунд внутри месяца)
    monthly_equity = 1.0
    monthly_data = []
    for mon, grp in df_trades.groupby('month'):
        me = 1.0
        for _, t in grp.iterrows():
            me *= (1 + t['pnl_pct'])
        monthly_data.append({
            'month': str(mon),
            'trades': len(grp),
            'return_pct': (me - 1) * 100,
            'win_rate': (grp['pnl_pct'] > 0).mean() * 100,
        })

    # По символам (компаунд внутри символа)
    by_symbol_data = {}
    for sym, grp in df_trades.groupby('symbol'):
        se = 1.0
        for _, t in grp.iterrows():
            se *= (1 + t['pnl_pct'])
        by_symbol_data[sym] = {
            'trades': len(grp),
            'return_pct': (se - 1) * 100,
            'win_rate': (grp['pnl_pct'] > 0).mean() * 100,
        }
    by_symbol = pd.DataFrame(by_symbol_data).T.sort_values('return_pct', ascending=False)

    print('\n' + '=' * 70)
    print(f'  POI_RTO + ML BACKTEST (с комиссиями/проскальзыванием)')
    print(f'  Дата: {datetime.now().strftime("%Y-%m-%d %H:%M")}')
    print('=' * 70)
    print(f'\n  Символов: {len(symbols_to_test)}')
    print(f'  Всего сделок: {total_trades}')
    print(f'  Комиссия: {COMMISSION_PCT*100:.2f}% | Проскальзывание: {SLIPPAGE_PCT*100:.1f}%')
    print(f'\n  Итоговая доходность (компаунд): {total_return:+.2f}%')
    print(f'  Win Rate: {win_rate:.1f}%')
    print(f'  Profit Factor: {profit_factor:.2f}')
    print(f'  Max Drawdown: {max_dd:.2f}%')
    print(f'  Средняя прибыль: {avg_win:+.4f}%')
    print(f'  Средний убыток: {avg_loss:+.4f}%')

    print(f'\n{"─" * 70}')
    print(f'  ДОХОДНОСТЬ ПО МЕСЯЦАМ:')
    print(f'{"─" * 70}')
    print(f'  {"Месяц":<12} {"Сделки":<8} {"Доход%":<10} {"WinRate%":<10}')
    print(f'  {"─" * 50}')
    for md in monthly_data:
        print(f'  {md["month"]:<12} {md["trades"]:<8} {md["return_pct"]:>+7.2f}%  {md["win_rate"]:>6.1f}%')
    print(f'  {"─" * 50}')
    print(f'  {"ИТОГО":<12} {total_trades:<8} {total_return:>+7.2f}%  {win_rate:>6.1f}%')

    print(f'\n{"─" * 70}')
    print(f'  ДОХОДНОСТЬ ПО СИМВОЛАМ:')
    print(f'{"─" * 70}')
    print(f'  {"Символ":<10} {"Сделки":<8} {"Доход%":<12} {"WinRate%":<10}')
    print(f'  {"─" * 50}')
    for symbol, row in by_symbol.head(20).iterrows():
        print(f'  {str(symbol):<10} {row["trades"]:<8} {row["return_pct"]:>+9.2f}%  {row["win_rate"]:>6.1f}%')
    if len(by_symbol) > 20:
        print(f'  ... и ещё {len(by_symbol) - 20} символов')

    # Сохранение
    report = {
        'date': datetime.now().isoformat(),
        'symbols_tested': len(symbols_to_test),
        'total_trades': total_trades,
        'total_return_pct': round(total_return, 2),
        'win_rate': round(win_rate, 1),
        'profit_factor': round(profit_factor, 2),
        'max_drawdown_pct': round(max_dd, 2),
        'commission_pct': COMMISSION_PCT,
        'slippage_pct': SLIPPAGE_PCT,
        'monthly': {md['month']: {'trades': md['trades'], 'return_pct': round(md['return_pct'], 2),
                                   'win_rate': round(md['win_rate'], 1)} for md in monthly_data},
        'symbols': {str(k): {'trades': int(v['trades']), 'return_pct': round(v['return_pct'], 2),
                              'win_rate': round(v['win_rate'], 1)} for k, v in by_symbol_data.items()},
    }

    report_path = OUTPUT_DIR / 'smc_poi_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    df_trades.to_csv(OUTPUT_DIR / 'poi_trades.csv', index=False)
    print(f'\n  Отчёт: {report_path}')
    print(f'  Сделки: {OUTPUT_DIR / "poi_trades.csv"}')

    # Лучшие/худшие
    print(f'\n{"─" * 70}')
    print(f'  ЛУЧШИЕ 5:')
    for _, row in by_symbol.head(5).iterrows():
        print(f'    {row.name}: {row["return_pct"]:+.2f}% ({row["trades"]} сделок, WR: {row["win_rate"]:.1f}%)')
    print(f'\n  ХУДШИЕ 5:')
    for _, row in by_symbol.tail(5).iterrows():
        print(f'    {row.name}: {row["return_pct"]:+.2f}% ({row["trades"]} сделок, WR: {row["win_rate"]:.1f}%)')


if __name__ == '__main__':
    main()
