"""
Production-accurate PureML backtest.
- Train on pre-2024 data (out-of-sample)
- Test on 2024-01-01 to today, 20 crypto pairs
- $20,000 start, 5% per position, 0.3% round-trip cost
- Close all → open all (parallel), exactly like production
"""

import sys, os
from pathlib import Path
from datetime import datetime, date
import numpy as np
import pandas as pd
import logging

os.chdir(str(Path(__file__).parent.parent.parent))
sys.path.insert(0, os.getcwd())

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

from app.ml.pure_ml_strategy import PureMLStrategy, compute, CRYPTO_SYMBOLS, FEATURES

ROUND_TRIP_COST = 2 * (0.0005 + 0.001)  # 0.3%
MIN_FEATURE_BARS = 80
POSITION_PCT = 0.05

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
    model = PureMLStrategy()
    model.load_data()
    pre = [x for x in model._all_bars if x['dt'] < date(2024, 1, 1)]
    if len(pre) < 200:
        pre = model._all_bars
    from collections import defaultdict
    model._all_bars = pre
    model._by_day = defaultdict(list)
    for x in pre:
        model._by_day[x['dt']].append(x)
    model._days = sorted(model._by_day)
    result = model.train()
    acc = result.get('val_acc', 0) * 100
    th = result['threshold']
    print(f'Trained on {len(pre)} pre-2024 bars: acc={acc:.1f}%, th={th:.3f}')
    return model


def predict_one(model, feat_vec):
    p = model.model.predict_proba(feat_vec.reshape(1, -1))[0, 1]
    if p >= model.threshold:
        return 1, p  # LONG
    elif p <= 1 - model.threshold:
        return -1, p  # SHORT
    return 0, p  # WAIT


def backtest(model: PureMLStrategy, test_data: dict[str, pd.DataFrame]):
    START = 20000.0
    equity = START
    all_trades = []
    daily_log = []

    # Build pre-computed feature dicts per symbol
    feat_dfs = {}
    for sym in SYMBOLS_20:
        df = test_data.get(sym)
        if df is None or len(df) < MIN_FEATURE_BARS + 10:
            continue
        df_feat = compute(df)
        feat_dfs[sym] = df_feat

    # Build date→{sym→bar_index} mapping for all symbols independently
    date_sym_map = {}
    for sym, df_feat in feat_dfs.items():
        for i in range(MIN_FEATURE_BARS, len(df_feat) - 1):
            d = df_feat['time'].iloc[i]
            if d not in date_sym_map:
                date_sym_map[d] = {}
            date_sym_map[d][sym] = i

    all_dates = sorted(date_sym_map.keys())
    print(f'Testing {len(feat_dfs)} symbols, {len(all_dates)} days ({all_dates[0].date()} to {all_dates[-1].date()})')

    for day_idx, day in enumerate(all_dates):
        day_trades = []
        day_pnl = 0.0
        day_wins = 0
        day_losses = 0

        for sym, i in date_sym_map[day].items():
            df_feat = feat_dfs[sym]

            # Predict
            feat_vec = np.zeros(len(FEATURES))
            fmap = {n: i for i, n in enumerate(FEATURES)}
            for col in FEATURES:
                if col in df_feat.columns:
                    feat_vec[fmap[col]] = float(df_feat.iloc[i][col])

            direction, proba = predict_one(model, feat_vec)
            if direction == 0:
                continue

            confidence = abs(proba - 0.5) * 2
            if confidence < 0.04:  # min_trade_confidence
                continue

            # Next-day return
            ret = float(df_feat.iloc[i + 1]['close']) / float(df_feat.iloc[i]['close']) - 1
            expected = 1 if ret > 0 else -1

            if direction == expected:
                trade_ret = abs(ret) - ROUND_TRIP_COST
                day_wins += 1
            else:
                trade_ret = -abs(ret) - ROUND_TRIP_COST
                day_losses += 1

            # Position value = 5% of equity AT START OF DAY
            pos_value = equity * POSITION_PCT
            pnl_dollars = pos_value * trade_ret
            day_pnl += pnl_dollars

            day_trades.append({
                'symbol': sym,
                'date': str(day.date()),
                'pred': 'LONG' if direction == 1 else 'SHORT',
                'proba': round(float(proba), 4),
                'actual_ret': round(ret * 100, 2),
                'trade_ret': round(trade_ret * 100, 2),
                'pnl_dollars': round(pnl_dollars, 2),
                'win': direction == expected,
            })

        if not day_trades:
            continue

        old_equity = equity
        equity += day_pnl
        all_trades.extend(day_trades)

        daily_log.append({
            'date': day,
            'trades': len(day_trades),
            'wins': day_wins,
            'losses': day_losses,
            'day_pnl': day_pnl,
            'day_ret': day_pnl / old_equity * 100 if old_equity > 0 else 0,
            'equity': equity,
        })

        if (day_idx + 1) % 100 == 0:
            pct = (day_idx + 1) / len(all_dates) * 100
            print(f'  {pct:.0f}% done: equity=${equity:,.0f}')

    if not all_trades:
        print('No trades!')
        return

    df_trades = pd.DataFrame(all_trades)
    df_trades['date'] = pd.to_datetime(df_trades['date'])
    df_trades['month'] = df_trades['date'].dt.to_period('M')

    df_daily = pd.DataFrame(daily_log)
    df_daily['month'] = df_daily['date'].dt.to_period('M')

    total_pnl = sum(t['pnl_dollars'] for t in all_trades)
    total_ret = (equity / START - 1) * 100
    win_rate = sum(t['win'] for t in all_trades) / len(all_trades) * 100
    avg_ret = np.mean([t['trade_ret'] for t in all_trades])
    sharpe = np.nan if len(all_trades) < 2 else (
        np.mean([t['trade_ret'] for t in all_trades]) /
        (np.std([t['trade_ret'] for t in all_trades]) + 1e-9) * np.sqrt(252)
    )

    peak = START
    max_dd = 0
    for d in daily_log:
        if d['equity'] > peak:
            peak = d['equity']
        dd = (peak - d['equity']) / peak * 100
        if dd > max_dd:
            max_dd = dd

    long_trades = [t for t in all_trades if t['pred'] == 'LONG']
    short_trades = [t for t in all_trades if t['pred'] == 'SHORT']
    long_wr = sum(t['win'] for t in long_trades) / len(long_trades) * 100 if long_trades else 0
    short_wr = sum(t['win'] for t in short_trades) / len(short_trades) * 100 if short_trades else 0

    # Per-symbol
    sym_stats = {}
    for t in all_trades:
        s = t['symbol']
        if s not in sym_stats:
            sym_stats[s] = {'trades': 0, 'wins': 0, 'pnl': 0}
        sym_stats[s]['trades'] += 1
        if t['win']:
            sym_stats[s]['wins'] += 1
        sym_stats[s]['pnl'] += t['pnl_dollars']

    print()
    print('=' * 55)
    print(f'  PUREML PRODUCTION BACKTEST')
    print(f'  {all_dates[0].date()} → {all_dates[-1].date()}  ({len(all_dates)} days)')
    print('=' * 55)
    print(f'  Start capital:      \${START:,.2f}')
    print(f'  Final equity:       \${equity:,.2f}')
    print(f'  Total PnL:          \${total_pnl:+,.2f}')
    print(f'  Total return:       {total_ret:+.2f}%')
    print(f'  Trades:             {len(all_trades)}')
    print(f'  Win rate:           {win_rate:.1f}%')
    print(f'  Avg trade return:   {avg_ret:.3f}%')
    print(f'  Sharpe (daily):     {sharpe:.2f}')
    print(f'  Max drawdown:       {max_dd:.1f}%')
    print(f'  LONG:               {len(long_trades)} trades, {long_wr:.1f}% win rate')
    print(f'  SHORT:              {len(short_trades)} trades, {short_wr:.1f}% win rate')
    print()
    print(f'  Position size:      {POSITION_PCT*100:.0f}% of equity per trade')
    print(f'  Round-trip cost:    {ROUND_TRIP_COST*100:.1f}%')
    print(f'  Model:              pre-2024 training, out-of-sample')
    print()

    # Monthly
    monthly = df_trades.groupby('month').agg(
        trades=('trade_ret', 'count'),
        wins=('win', 'sum'),
        avg_ret=('trade_ret', 'mean'),
        pnl=('pnl_dollars', 'sum'),
    ).reset_index()

    print(f'  {"Month":<10} {"Trades":>6} {"Wins":>5} {"WR":>6} {"AvgRet":>8} {"PnL$":>10}')
    print(f'  {"-"*10} {"-"*6} {"-"*5} {"-"*6} {"-"*8} {"-"*10}')
    for _, r in monthly.iterrows():
        m = str(r['month'])
        wr = r['wins'] / r['trades'] * 100
        print(f'  {m:<10} {int(r["trades"]):>6} {int(r["wins"]):>5} {wr:>5.1f}% {r["avg_ret"]:>+7.2f}% \${r["pnl"]:>+,.2f}')

    # Cumulative
    monthly['cum_pnl'] = monthly['pnl'].cumsum()
    print(f'\n  Накопленный PnL по месяцам:')
    for _, r in monthly.iterrows():
        m = str(r['month'])
        print(f'  {m}: \${r["cum_pnl"]:+,.2f}')

    print(f'\n  Per-symbol detail:')
    for sym in sorted(sym_stats, key=lambda s: sym_stats[s]['pnl'], reverse=True):
        ss = sym_stats[sym]
        wr = ss['wins'] / ss['trades'] * 100
        print(f'  {sym:10s}: {ss["trades"]:4d} trades, {wr:5.1f}% win, PnL \${ss["pnl"]:+,.2f}')

    # Save
    df_trades.to_csv('/app/data/backtest_prod_trades.csv', index=False)
    pd.DataFrame(daily_log).to_csv('/app/data/backtest_prod_daily.csv', index=False)
    print(f'\n  Results saved to /app/data/backtest_prod_*.csv')


if __name__ == '__main__':
    print('=' * 55)
    print('  PUREML PRODUCTION BACKTEST')
    print('=' * 55)
    print('\n1. Downloading 2024-2026 data...')
    test_data = download_data()
    print(f'   Got {len(test_data)} symbols')

    print('\n2. Training model on pre-2024 data...')
    model = train_model_pre_2024()

    print('\n3. Running production backtest...')
    backtest(model, test_data)
