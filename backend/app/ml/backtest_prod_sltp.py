"""
Production-accurate PureML backtest with SL/TP simulation.
- Train on 2022-01 to 2023-12 (out-of-sample)
- Test on 2024-01 to today, 20 crypto pairs
- $20,000 start, 5% per position, 0.3% round-trip cost
- SL=4×ATR, TP varies (0, 3×ATR, 6×ATR)
"""

import sys, os
from pathlib import Path
from datetime import datetime, date, timedelta
import numpy as np
import pandas as pd
import logging

os.chdir(str(Path(__file__).parent.parent.parent))
sys.path.insert(0, os.getcwd())

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

from app.ml.pure_ml_strategy import PureMLStrategy, compute, CRYPTO_SYMBOLS, FEATURES

ROUND_TRIP_COST = 2 * (0.0005 + 0.001)
MIN_FEATURE_BARS = 80
POSITION_PCT = 0.05
SL_MULT = 4.0

SYMBOLS_20 = [
    'ADAUSDT', 'APTUSDT', 'ARBUSDT', 'ATOMUSDT', 'AVAXUSDT',
    'BNBUSDT', 'BTCUSDT', 'DOGEUSDT', 'DOTUSDT', 'ETHUSDT',
    'FILUSDT', 'ICPUSDT', 'LINKUSDT', 'LTCUSDT', 'MATICUSDT',
    'OPUSDT', 'SOLUSDT', 'TRXUSDT', 'UNIUSDT', 'XRPUSDT',
]
SYMBOLS_YAHOO = [s.replace('USDT', '-USD') for s in SYMBOLS_20]

TRAIN_END = date(2023, 12, 31)
TEST_START = date(2024, 1, 1)


def download_data(start_str: str = '2022-01-01') -> dict[str, pd.DataFrame]:
    import yfinance as yf
    end = datetime.now().strftime('%Y-%m-%d')
    print(f'Downloading {len(SYMBOLS_YAHOO)} pairs {start_str} to {end}...')
    raw = yf.download(SYMBOLS_YAHOO, start=start_str, end=end,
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


def train_model(train_data: dict[str, pd.DataFrame]) -> PureMLStrategy:
    """Train model on pre-2024 data directly, bypassing parquet loading."""
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    from collections import defaultdict

    model = PureMLStrategy()

    # Feed data and compute features
    for sym, df in train_data.items():
        model.feed_ohlcv(sym, df)

    # Build bars from _symbol_data
    all_bars = []
    for sym, df in model._symbol_data.items():
        df = df.tail(1000)
        c = df['close'].values.astype(float)
        for i in range(80, len(df) - 1):
            dt = df.iloc[i]['time']
            feat = np.zeros(len(FEATURES))
            fmap = {n: i for i, n in enumerate(FEATURES)}
            for col in FEATURES:
                if col in df.columns:
                    feat[fmap[col]] = float(df.iloc[i][col])
            ret_fwd = (c[i + 1] / c[i] - 1) * 100
            if abs(ret_fwd) < 0.01:
                continue
            target = 1 if ret_fwd > 0 else 0
            all_bars.append({
                'dt': dt.date() if hasattr(dt, 'date') else dt,
                'feat': feat, 'target': target,
                'sym': sym, 'close': float(c[i]),
                'next_close': float(c[i + 1]),
                'atr': float(df.iloc[i].get('atr', c[i] * 0.02)),
            })

    pre = [x for x in all_bars if x['dt'] < TRAIN_END]
    if len(pre) < 200:
        pre = all_bars

    X = np.array([x['feat'] for x in pre])
    y = np.array([x['target'] for x in pre])

    Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.2, shuffle=False)

    import lightgbm as lgb
    m = lgb.LGBMClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.05,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0, class_weight='balanced',
        random_state=42, verbose=-1, n_jobs=-1
    )
    m.fit(Xt, yt)

    p = m.predict_proba(Xv)[:, 1]
    best_th, best_ret, best_n = 0.5, -999, 0
    for th in np.arange(0.50, 0.98, 0.025):
        long_ = (p >= th)
        short_ = (p <= 1 - th)
        ret_val = 0.0
        n_ = 0
        for i in range(len(p)):
            if long_[i]:
                conf = min((p[i] - 0.5) * 2, 1.0)
                ret_val += conf * (1 if yv[i] == 1 else -1)
                n_ += 1
            elif short_[i]:
                conf = min((0.5 - p[i]) * 2, 1.0)
                ret_val += conf * (1 if yv[i] == 0 else -1)
                n_ += 1
        if n_ >= 5 and ret_val > best_ret:
            best_ret, best_th, best_n = ret_val, th, n_

    model.model = m
    model.threshold = best_th if best_n > 0 else 0.5
    model._last_train_date = date.today()
    model._trained = True

    acc = accuracy_score(yv, (p >= 0.5).astype(int))
    print(f'Trained on {len(pre)} bars: acc={acc*100:.1f}%, th={model.threshold:.3f}')
    return model


def predict_one(model, feat_vec):
    p = model.model.predict_proba(feat_vec.reshape(1, -1))[0, 1]
    if p >= model.threshold:
        return 1, p
    elif p <= 1 - model.threshold:
        return -1, p
    return 0, p


def backtest(model: PureMLStrategy, test_data: dict[str, pd.DataFrame], tp_mult: float = 0.0):
    START = 20000.0
    equity = START
    all_trades = []
    daily_log = []

    # Compute features for test data
    feat_dfs = {}
    for sym in SYMBOLS_20:
        df = test_data.get(sym)
        if df is None or len(df) < MIN_FEATURE_BARS + 10:
            continue
        df_feat = compute(df)
        # Filter to test period only
        df_feat = df_feat[df_feat['time'] >= pd.Timestamp(TEST_START)]
        if len(df_feat) < MIN_FEATURE_BARS + 5:
            continue
        feat_dfs[sym] = df_feat

    date_sym_map = {}
    for sym, df_feat in feat_dfs.items():
        for i in range(MIN_FEATURE_BARS, len(df_feat) - 1):
            d = df_feat['time'].iloc[i]
            if d not in date_sym_map:
                date_sym_map[d] = {}
            date_sym_map[d][sym] = i

    all_dates = sorted(date_sym_map.keys())
    tp_label = f'TP={tp_mult:.0f}xATR' if tp_mult > 0 else 'no TP'
    print(f'  Config: SL={SL_MULT:.0f}xATR, {tp_label}')
    print(f'  Testing {len(feat_dfs)} symbols, {len(all_dates)} days ({all_dates[0].date()} to {all_dates[-1].date()})')

    for day_idx, day in enumerate(all_dates):
        day_trades = []
        day_pnl = 0.0
        day_wins = 0
        day_losses = 0

        for sym, i in date_sym_map[day].items():
            df_feat = feat_dfs[sym]

            feat_vec = np.zeros(len(FEATURES))
            fmap = {n: i for i, n in enumerate(FEATURES)}
            for col in FEATURES:
                if col in df_feat.columns:
                    feat_vec[fmap[col]] = float(df_feat.iloc[i][col])

            direction, proba = predict_one(model, feat_vec)
            if direction == 0:
                continue

            confidence = abs(proba - 0.5) * 2
            if confidence < 0.04:
                continue

            entry = float(df_feat.iloc[i]['close'])
            next_high = float(df_feat.iloc[i + 1]['high'])
            next_low = float(df_feat.iloc[i + 1]['low'])
            next_close = float(df_feat.iloc[i + 1]['close'])
            atr_val = float(df_feat.iloc[i].get('atr', entry * 0.02))

            sl_dist = SL_MULT * atr_val
            tp_dist = tp_mult * atr_val if tp_mult > 0 else 0

            if direction == 1:  # LONG
                sl_price = entry - sl_dist
                tp_price = entry + tp_dist if tp_dist > 0 else None
                if sl_price >= next_low:
                    exit_price = sl_price
                    exit_reason = 'SL'
                elif tp_price is not None and tp_price <= next_high:
                    exit_price = tp_price
                    exit_reason = 'TP'
                else:
                    exit_price = next_close
                    exit_reason = 'CLOSE'
                ret = (exit_price / entry - 1) - ROUND_TRIP_COST
            else:  # SHORT
                sl_price = entry + sl_dist
                tp_price = entry - tp_dist if tp_dist > 0 else None
                if sl_price <= next_high:
                    exit_price = sl_price
                    exit_reason = 'SL'
                elif tp_price is not None and tp_price >= next_low:
                    exit_price = tp_price
                    exit_reason = 'TP'
                else:
                    exit_price = next_close
                    exit_reason = 'CLOSE'
                ret = (entry / exit_price - 1) - ROUND_TRIP_COST

            win = (ret > 0)
            pos_value = equity * POSITION_PCT
            pnl_dollars = pos_value * ret

            day_pnl += pnl_dollars
            if win:
                day_wins += 1
            else:
                day_losses += 1

            day_trades.append({
                'symbol': sym,
                'date': str(day.date()),
                'pred': 'LONG' if direction == 1 else 'SHORT',
                'proba': round(float(proba), 4),
                'entry': round(entry, 4),
                'exit': round(exit_price, 4),
                'exit_reason': exit_reason,
                'ret': round(ret * 100, 2),
                'pnl_dollars': round(pnl_dollars, 2),
                'win': win,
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

        if (day_idx + 1) % 200 == 0:
            pct = (day_idx + 1) / len(all_dates) * 100
            print(f'    {pct:.0f}% done: equity=${equity:,.0f}')

    if not all_trades:
        print('    No trades!')
        return

    df_trades = pd.DataFrame(all_trades)
    df_trades['date'] = pd.to_datetime(df_trades['date'])
    df_trades['month'] = df_trades['date'].dt.to_period('M')

    total_pnl = sum(t['pnl_dollars'] for t in all_trades)
    total_ret = (equity / START - 1) * 100
    win_rate = sum(t['win'] for t in all_trades) / len(all_trades) * 100
    avg_ret = np.mean([t['ret'] for t in all_trades])
    sharpe = np.nan if len(all_trades) < 2 else (
        np.mean([t['ret'] for t in all_trades]) /
        (np.std([t['ret'] for t in all_trades]) + 1e-9) * np.sqrt(252)
    )

    peak = START
    max_dd = 0
    for d in daily_log:
        if d['equity'] > peak:
            peak = d['equity']
        dd = (peak - d['equity']) / peak * 100
        if dd > max_dd:
            max_dd = dd

    sl_hits = sum(1 for t in all_trades if t['exit_reason'] == 'SL')
    tp_hits = sum(1 for t in all_trades if t['exit_reason'] == 'TP')
    close_hits = sum(1 for t in all_trades if t['exit_reason'] == 'CLOSE')

    long_trades = [t for t in all_trades if t['pred'] == 'LONG']
    short_trades = [t for t in all_trades if t['pred'] == 'SHORT']
    long_wr = sum(t['win'] for t in long_trades) / len(long_trades) * 100 if long_trades else 0
    short_wr = sum(t['win'] for t in short_trades) / len(short_trades) * 100 if short_trades else 0

    print(f'  Results:')
    print(f'    Final equity:       ${equity:>9,.2f}')
    print(f'    Total return:       {total_ret:>+8.2f}%')
    print(f'    Trades:             {len(all_trades):>5}')
    print(f'    Win rate:           {win_rate:>5.1f}%')
    print(f'    Avg trade return:   {avg_ret:>+7.3f}%')
    print(f'    Sharpe:             {sharpe:>6.2f}')
    print(f'    Max drawdown:       {max_dd:>5.1f}%')
    print(f'    Exit: SL={sl_hits} TP={tp_hits} CLOSE={close_hits}')
    print(f'    LONG:  {len(long_trades):>4} trades, {long_wr:.1f}% wr')
    print(f'    SHORT: {len(short_trades):>4} trades, {short_wr:.1f}% wr')

    monthly = df_trades.groupby('month').agg(
        trades=('ret', 'count'),
        wins=('win', 'sum'),
        avg_ret=('ret', 'mean'),
        pnl=('pnl_dollars', 'sum'),
    ).reset_index()

    print(f'\n    {"Month":<10} {"Trades":>6} {"Wins":>5} {"WR":>6} {"AvgRet":>8} {"PnL$":>12}')
    print(f'    {"-"*10} {"-"*6} {"-"*5} {"-"*6} {"-"*8} {"-"*12}')
    for _, r in monthly.iterrows():
        m = str(r['month'])
        wr_pct = r['wins'] / r['trades'] * 100
        print(f'    {m:<10} {int(r["trades"]):>6} {int(r["wins"]):>5} {wr_pct:>5.1f}% {r["avg_ret"]:>+7.2f}% ${r["pnl"]:>+9,.2f}')

    monthly['cum_pnl'] = monthly['pnl'].cumsum() + START
    print(f'\n    Cumulative equity by month:')
    for _, r in monthly.iterrows():
        m = str(r['month'])
        print(f'    {m}: ${r["cum_pnl"]:>10,.2f}')


if __name__ == '__main__':
    print('=' * 55)
    print('  PUREML PRODUCTION BACKTEST (SL/TP) — OUT-OF-SAMPLE')
    print('=' * 55)

    print('\n1. Downloading 2022-2026 data...')
    raw_data = download_data('2022-01-01')

    # Split: train on pre-2024, test on 2024+
    train_data = {}
    test_data = {}
    for sym, df in raw_data.items():
        train_part = df[df['time'] < pd.Timestamp(TRAIN_END)]
        test_part = df[df['time'] >= pd.Timestamp(TEST_START)]
        if len(train_part) > 100:
            train_data[sym] = train_part
        if len(test_part) > 100:
            test_data[sym] = test_part

    print(f'\n   Train symbols: {len(train_data)}, Test symbols: {len(test_data)}')

    print('\n2. Training model on 2022-2023 data (out-of-sample)...')
    model = train_model(train_data)

    for tp in [0.0, 3.0, 6.0]:
        print(f'\n3. Backtesting with SL={SL_MULT:.0f}xATR, TP={tp:.0f}xATR...')
        backtest(model, test_data, tp_mult=tp)
