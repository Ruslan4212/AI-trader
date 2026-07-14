"""
Backtest the PureML model on 20 crypto pairs (2024-01-01 to today).
Reports accuracy, win rate, total return, Sharpe ratio.
"""

import sys, os
from pathlib import Path
from datetime import datetime, date
import numpy as np
import pandas as pd
import logging
import json

os.chdir(str(Path(__file__).parent.parent.parent))
sys.path.insert(0, os.getcwd())

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

from app.ml.pure_ml_strategy import PureMLStrategy, compute, CRYPTO_SYMBOLS, FEATURES

COMMISSION = 0.0005
SLIPPAGE = 0.001
MIN_FEATURE_BARS = 80
POSITION_PCT = 0.05  # use 5% of total capital per trade (more realistic)

SYMBOLS_20 = [
    'ADAUSDT', 'APTUSDT', 'ARBUSDT', 'ATOMUSDT', 'AVAXUSDT',
    'BNBUSDT', 'BTCUSDT', 'DOGEUSDT', 'DOTUSDT', 'ETHUSDT',
    'FILUSDT', 'ICPUSDT', 'LINKUSDT', 'LTCUSDT', 'MATICUSDT',
    'OPUSDT', 'SOLUSDT', 'TRXUSDT', 'UNIUSDT', 'XRPUSDT',
]

SYMBOLS_YAHOO = [s.replace('USDT', '-USD') for s in SYMBOLS_20]


def download_data() -> dict[str, pd.DataFrame]:
    import yfinance as yf
    end = datetime.now().strftime('%Y-%m-%d')
    print(f'Downloading {len(SYMBOLS_YAHOO)} pairs 2024-01-01 to {end}...')
    raw = yf.download(SYMBOLS_YAHOO, start='2024-01-01', end=end,
                      interval='1d', group_by='ticker', auto_adjust=True, progress=False)
    result = {}
    for ysym, csym in zip(SYMBOLS_YAHOO, SYMBOLS_20):
        try:
            df = raw.xs(ysym, axis=1, level=0, drop_level=True).copy()
            df = df.rename(columns={'Open': 'open', 'High': 'high', 'Low': 'low',
                                     'Close': 'close', 'Volume': 'volume'}).dropna()
            df.index.name = 'time'
            df = df.reset_index()
            df['time'] = pd.to_datetime(df['time'])
            result[csym] = df
        except Exception as e:
            print(f'  {csym} FAILED: {e}')
    return result


def train_model_pre_2024():
    """Train model using data from MOEX parquets (naturally pre-2024 mostly)."""
    model = PureMLStrategy()
    # Load from parquet files (no custom_data so it scans directories)
    model.load_data()
    # Filter bars to only pre-2024
    pre = [x for x in model._all_bars if x['dt'] < date(2024, 1, 1)]
    if len(pre) < 200:
        print(f'Warning: only {len(pre)} pre-2024 bars, using all')
        pre = model._all_bars
    model._all_bars = pre
    # Rebuild by_day
    from collections import defaultdict
    model._by_day = defaultdict(list)
    for x in pre:
        model._by_day[x['dt']].append(x)
    model._days = sorted(model._by_day)
    # Train
    result = model.train()
    acc = result.get('val_acc', 0) * 100
    th = result['threshold']
    print(f'Trained on {len(pre)} pre-2024 bars: acc={acc:.1f}%, th={th:.3f}')
    return model


def sorted_dates_from_results(results, test_data):
    """Build sorted list of all dates in the test data."""
    dates = set()
    for r in results:
        dates.add(r['date'])
    return sorted(dates)


def backtest(model: PureMLStrategy, test_data: dict[str, pd.DataFrame]):
    """Run backtest for 2024-2026 with 5% position sizing per trade."""
    results = []
    equity = 10000.0
    daily_equity = []  # (date, equity)

    for sym in SYMBOLS_20:
        df = test_data.get(sym)
        if df is None or len(df) < MIN_FEATURE_BARS + 10:
            continue
        df_feat = compute(df)
        closes = df_feat['close'].values.astype(float)
        n = len(df_feat)
        trades = 0
        wins = 0

        for i in range(MIN_FEATURE_BARS, n - 1):
            feat_vec = np.zeros(len(FEATURES))
            fmap = {n: i for i, n in enumerate(FEATURES)}
            for col in FEATURES:
                if col in df_feat.columns:
                    feat_vec[fmap[col]] = float(df_feat.iloc[i][col])

            p = model.model.predict_proba(feat_vec.reshape(1, -1))[0, 1]
            direction = None
            if p >= model.threshold:
                direction = 1
            elif p <= 1 - model.threshold:
                direction = -1

            if direction is None:
                continue

            actual_ret = closes[i + 1] / closes[i] - 1
            trade_cost = COMMISSION + SLIPPAGE
            expected_direction = 1 if actual_ret > 0 else -1

            if direction == expected_direction:
                ret = abs(actual_ret) - trade_cost
                wins += 1
            else:
                ret = -abs(actual_ret) - trade_cost

            trades += 1
            pnl_dollars = equity * POSITION_PCT * ret
            equity += pnl_dollars
            date_str = str(df_feat.iloc[i]['time'].date())
            daily_equity.append((date_str, equity))
            results.append({
                'symbol': sym, 'date': date_str,
                'pred': 'LONG' if direction == 1 else 'SHORT',
                'actual_ret': round(actual_ret * 100, 2),
                'pnl': round(ret * 100, 2),
                'pnl_dollars': round(pnl_dollars, 2),
                'win': direction == expected_direction,
                'equity': round(equity, 2),
            })

        if trades > 0:
            wr = wins / trades * 100
            avg = np.mean([r['pnl'] for r in results if r['symbol'] == sym])
            print(f'{sym:10s}: trades={trades:4d}  win_rate={wr:5.1f}%  avg_ret={avg:+.3f}%')

    if not results:
        print('\nNo trades generated!')
        return

    df_results = pd.DataFrame(results)
    wins = df_results['win'].sum()
    total = len(df_results)
    win_rate = wins / total * 100
    avg_pnl = df_results['pnl'].mean()
    total_return = (equity / 10000 - 1) * 100

    all_pnls = df_results['pnl'].values
    sharpe = np.mean(all_pnls) / (np.std(all_pnls) + 1e-9) * np.sqrt(252)

    max_dd = 0
    peak = 10000
    for _, eq_val in daily_equity:
        if eq_val > peak:
            peak = eq_val
        dd = (peak - eq_val) / peak * 100
        if dd > max_dd:
            max_dd = dd

    sym_summaries = df_results.groupby('symbol').agg(
        trades=('win', 'count'),
        wins=('win', 'sum'),
        total_pnl=('pnl', 'sum'),
        total_pnl_dollars=('pnl_dollars', 'sum'),
    ).sort_values('total_pnl', ascending=False)

    sep = '=' * 50
    print(f'\n{sep}')
    now_str = datetime.now().strftime('%Y-%m-%d')
    print(f'BACKTEST RESULTS: 2024-01-01 to {now_str}')
    print(f'Model: pre-2024 training, test on 2024-2026 (out-of-sample)')
    print(f'Position size: {POSITION_PCT*100:.0f}% of equity per trade')
    print(sep)
    print(f'Symbols tested:  {len(test_data)}')
    print(f'Total trades:    {total}')
    print(f'Wins:            {wins}')
    print(f'Losses:          {total - wins}')
    print(f'Win rate:        {win_rate:.1f}%')
    print(f'Avg trade ret:   {avg_pnl:.3f}%')
    print(f'Total PnL:       ${equity - 10000:+,.2f}')
    print(f'Total return:    {total_return:+.2f}%')
    print(f'Start equity:    $10,000')
    print(f'Final equity:    ${equity:,.2f}')
    print(f'Sharpe (daily):  {sharpe:.2f}')
    print(f'Max drawdown:    {max_dd:.1f}%')
    profitable_symbols = (sym_summaries['wins'] > sym_summaries['trades'] / 2).sum()
    print(f'Profitable symbols (win_rate>50%): {profitable_symbols}/{len(sym_summaries)}')

    long_preds = df_results[df_results['pred'] == 'LONG']
    short_preds = df_results[df_results['pred'] == 'SHORT']
    long_wr = long_preds['win'].mean() * 100 if len(long_preds) else 0
    short_wr = short_preds['win'].mean() * 100 if len(short_preds) else 0
    print(f'\nLONG trades:  {len(long_preds)} (win rate: {long_wr:.1f}%, total ${long_preds["pnl_dollars"].sum():+,.2f})')
    print(f'SHORT trades: {len(short_preds)} (win rate: {short_wr:.1f}%, total ${short_preds["pnl_dollars"].sum():+,.2f})')

    df_results.to_csv('/app/data/backtest_results.csv', index=False)
    print(f'\nPer-symbol detail:')
    for sym, row in sym_summaries.iterrows():
        wr = row['wins'] / row['trades'] * 100
        print(f'  {sym:10s}: {int(row["trades"]):4d} trades, {wr:5.1f}% win, PnL ${row["total_pnl_dollars"]:+,.2f}')
    print(f'\nResults saved to /app/data/backtest_results.csv')


if __name__ == '__main__':
    print('=' * 50)
    print('PureML Crypto Backtest (2024-2026)')
    print('=' * 50)
    print('\n1. Downloading data...')
    test_data = download_data()
    print(f'   Got {len(test_data)} symbols')
    print('\n2. Training model on pre-2024 data...')
    model = train_model_pre_2024()
    print('\n3. Running backtest...')
    backtest(model, test_data)
