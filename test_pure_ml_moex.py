#!/usr/bin/env python3
"""
Pure ML Flat Strategy — MOEX Futures + FX
Daily close-to-close prediction with LightGBM
Walk-forward with threshold tuning
"""
import sys, json, warnings, os
from pathlib import Path
from collections import Counter
from datetime import datetime, date
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
warnings.filterwarnings('ignore')

# ─── CONFIG ──────────────────────────────────────────────────────
DATA_DIR = Path('/home/rus/AIprojectFree/backend/data/moex')
REPORTS_DIR = Path('/home/rus/AIprojectFree/reports')
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

START = date(2024, 1, 1)
END = date(2026, 6, 23)
LEVERAGE = 5
RISK_PCT = 0.01
MAX_EXPOSURE = 0.50
SL_ATR = 4.0
COMMISSION = 0.0005  # 0.05%
SLIPPAGE = 0.0005    # 0.05%
INITIAL_CAPITAL = 20000

FEATURES = [
    'stoch_k','stoch_d','rsi',
    'ma_dist_20','ma_dist_50','atr_ratio',
    'vol_ratio_5','candle_body','candle_upper','candle_lower',
    'price_position_20','swing_high_dist','swing_low_dist',
    'is_swing_high','is_swing_low','hh_break','ll_break',
    'hour','ret_5','ret_10',
]

# Instruments: All MOEX (stocks + futures + FX) — auto-detected
INSTRUMENTS = [
    # Futures + FX (explicit)
    'USDRUB_fut_1h', 'CNYRUB_fut_1h', 'EURRUB_fut_1h', 'EURRUB_mini_fut_1h',
    'USDRUB_FX_1h', 'CNYRUB_FX_1h', 'TRYRUB_1h',
]

def discover_stocks(data_dir):
    """Auto-discover all MOEX stock parquet files."""
    stocks = []
    crypto_keywords = ['USDT', 'USDC', 'EURC', 'MATIC']
    non_stocks = {'TRYRUB_1h', 'EURRUB_1h', 'CNYRUB_1h', 'USDRUB_1h',
                  'GBPRUB_1h', 'CNYRUB', 'USDRUB'}
    for f in sorted(data_dir.glob('*.parquet')):
        name = f.stem
        if any(kw in name for kw in crypto_keywords): continue
        if '_fut' in name or '_FX' in name: continue
        if name in non_stocks: continue
        if name.isupper() and 2 <= len(name) <= 5:
            stocks.append(name)
    return stocks

INSTRUMENTS += discover_stocks(DATA_DIR)

# ─── FEATURE ENGINEERING ─────────────────────────────────────────
def compute_features(df):
    """Compute 20 features for a daily bar dataframe."""
    c, h, l, o, v = df['close'], df['high'], df['low'], df['open'], df['volume']
    n = len(df)
    feat = pd.DataFrame(index=df.index)

    # Stochastics
    low14 = l.rolling(14).min()
    high14 = h.rolling(14).max()
    feat['stoch_k'] = 100 * (c - low14) / (high14 - low14).clip(lower=1e-10)
    feat['stoch_d'] = feat['stoch_k'].rolling(3).mean()

    # RSI
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.clip(lower=1e-10)
    feat['rsi'] = 100 - 100 / (1 + rs)

    # MA distance
    feat['ma_dist_20'] = (c / c.rolling(20).mean() - 1) * 100
    feat['ma_dist_50'] = (c / c.rolling(50).mean() - 1) * 100

    # ATR ratio
    tr = pd.concat([
        h - l,
        (h - c.shift()).abs(),
        (l - c.shift()).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    feat['atr_ratio'] = (atr / c * 100).clip(upper=20)
    feat['atr_raw'] = atr

    # Volume ratio (handle missing/zero volume)
    vol_mean = v.rolling(5).mean()
    feat['vol_ratio_5'] = v / vol_mean.clip(lower=1)

    # Candle body
    body = (c - o).abs()
    candle_range = (h - l).clip(lower=1e-10)
    feat['candle_body'] = body / candle_range * 100
    feat['candle_upper'] = (h - o.where(o < c, c)) / candle_range * 100
    feat['candle_lower'] = (o.where(o < c, c) - l) / candle_range * 100

    # Price position in 20-day range
    low20 = l.rolling(20).min()
    high20 = h.rolling(20).max()
    feat['price_position_20'] = (c - low20) / (high20 - low20).clip(lower=1e-10) * 100

    # Swing points
    def swing_high(s, span=5):
        return s.rolling(span, center=True).max()
    def swing_low(s, span=5):
        return s.rolling(span, center=True).min()

    sh = swing_high(h, 5)
    sl = swing_low(l, 5)
    feat['swing_high_dist'] = (sh - c) / c * 100
    feat['swing_low_dist'] = (c - sl) / c * 100

    # Check if current bar is a swing point via argrelextra-like logic
    sh_series = (h == sh).astype(float) * 1
    sl_series = (l == sl).astype(float) * 1
    feat['is_swing_high'] = (sh_series == 1).astype(float)
    feat['is_swing_low'] = (sl_series == 1).astype(float)

    # HH / LL break
    roll_max = h.rolling(20).max()
    roll_min = l.rolling(20).min()
    feat['hh_break'] = (c > roll_max.shift()).astype(float)
    feat['ll_break'] = (c < roll_min.shift()).astype(float)

    # Hour (keep from original data - will be from resampled daily)
    feat['hour'] = 0  # daily bars

    # Returns
    feat['ret_5'] = c.pct_change(5) * 100
    feat['ret_10'] = c.pct_change(10) * 100

    # Fill NaN
    feat = feat.fillna(0).replace([np.inf, -np.inf], 0)
    return feat


def load_instruments():
    """Load all MOEX instruments, resample to daily."""
    symbols = {}
    for name in INSTRUMENTS:
        path = DATA_DIR / f'{name}.parquet'
        if not path.exists():
            print(f'  {name}: not found, skip')
            continue
        df = pd.read_parquet(path)
        df['time'] = pd.to_datetime(df['time'])
        df = df.sort_values('time').reset_index(drop=True)
        # Resample 1h → daily (last close of each day)
        df['date'] = df['time'].dt.date
        daily = df.groupby('date').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
        }).reset_index()
        daily['time'] = pd.to_datetime(daily['date'])
        daily = daily.dropna(subset=['open','high','low','close']).reset_index(drop=True)
        # Compute features
        feat = compute_features(daily)
        for col in FEATURES:
            daily[col] = feat[col].values
        if 'atr_raw' in feat.columns:
            daily['atr'] = feat['atr_raw'].values
        else:
            tr = pd.concat([
                daily['high'] - daily['low'],
                (daily['high'] - daily['close'].shift()).abs(),
                (daily['low'] - daily['close'].shift()).abs(),
            ], axis=1).max(axis=1)
            daily['atr'] = tr.rolling(14).mean().fillna(tr.mean())
        symbols[name] = daily
        min_d = str(daily['time'].min())[:10]
        max_d = str(daily['time'].max())[:10]
        print(f'  {name:25s} {len(daily):>4d} days  {min_d} → {max_d}')
    return symbols


def main():
    print('=' * 65)
    print('  PURE ML — MOEX Futures + FX, FLAT SIZING, 5x LEVERAGE')
    print(f'  Period: {START} to {END}')
    print('=' * 65)

    print('\n[1] Loading instruments...')
    symbols = load_instruments()
    print(f'  Instruments loaded: {len(symbols)}')

    print('\n[2] Building dataset...')
    all_bars = []
    for sym, df in symbols.items():
        c = df['close'].values.astype(float)
        o = df['open'].values.astype(float)
        h = df['high'].values.astype(float)
        l = df['low'].values.astype(float)
        atr = df['atr'].values.astype(float)
        # Need 80 bars for feature lookback
        for i in range(80, len(df)-1):
            dt = df.iloc[i]['time']
            if isinstance(dt, pd.Timestamp): dt = dt.date()
            if dt < START: continue
            feat = np.zeros(len(FEATURES))
            fmap = {n:i for i,n in enumerate(FEATURES)}
            for col in FEATURES:
                if col in df.columns:
                    val = float(df.iloc[i][col])
                    if np.isfinite(val):
                        feat[fmap[col]] = val
            ret_fwd = (c[i+1] / c[i] - 1) * 100
            if abs(ret_fwd) < 0.05: continue
            target = 1 if ret_fwd > 0 else 0
            all_bars.append({'dt': dt, 'feat': feat, 'target': target,
                            'sym': sym, 'close': float(c[i]),
                            'next_close': float(c[i+1]),
                            'next_low': float(l[i+1]), 'next_high': float(h[i+1]),
                            'atr': float(atr[i])})

    print(f'  Total bars: {len(all_bars)}')
    up = sum(1 for b in all_bars if b['target'] == 1)
    dn = sum(1 for b in all_bars if b['target'] == 0)
    print(f'  Up: {up}, Down: {dn}, Bias: {up/len(all_bars)*100:.1f}%')

    days = len(set(b['dt'] for b in all_bars))
    print(f'  Days: {days}')

    # Sort by date
    all_bars.sort(key=lambda x: x['dt'])

    # ─── WALK-FORWARD ──────────────────────────────────────────
    print('\n[3] Walk-forward...')

    model = None
    threshold = 0.50
    retrain_every = 20  # days
    bars = all_bars

    equity = float(INITIAL_CAPITAL)
    peak = equity
    positions = []
    trade_log = []
    monthly_pnl = {}
    last_retrain_date = None
    train_count = 0
    all_dates = sorted(set(b['dt'] for b in bars))

    # Pre-index bars by date for per-day processing
    date_bars = {}
    for b in bars:
        d = b['dt']
        if d not in date_bars:
            date_bars[d] = []
        date_bars[d].append(b)

    for d in sorted(date_bars.keys()):
        bars_today = date_bars[d]

        # Train on all bars up to (but not including) today
        if last_retrain_date is None or (d - last_retrain_date).days >= retrain_every:
            train_bars = [b for b in bars if b['dt'] < d]
            if len(train_bars) >= 200:
                # 80/20 split
                split = int(len(train_bars) * 0.8)
                train_data = train_bars[:split]
                val_data = train_bars[split:]

                X_train = np.array([b['feat'] for b in train_data])
                y_train = np.array([b['target'] for b in train_data])
                X_val = np.array([b['feat'] for b in val_data])
                y_val = np.array([b['target'] for b in val_data])

                model = LGBMClassifier(
                    n_estimators=200, max_depth=5, learning_rate=0.05,
                    class_weight='balanced', subsample=0.8, colsample_bytree=0.8,
                    reg_alpha=0.1, reg_lambda=1.0, verbose=-1,
                    random_state=42,
                )
                model.fit(X_train, y_train)

                # Threshold tuning
                val_proba = model.predict_proba(X_val)[:, 1]
                best_th = 0.50
                best_ret = -999
                for th in np.arange(0.50, 0.95, 0.025):
                    ret = 0
                    for j, pb in enumerate(val_proba):
                        if pb >= th:
                            ret += 1 if y_val[j] == 1 else -0
                        elif pb <= 1 - th:
                            ret += 1 if y_val[j] == 0 else -0
                    if ret > best_ret:
                        best_ret = ret
                        best_th = th
                threshold = best_th
                last_retrain_date = d
                train_count += 1

        # ─── Close prior day positions ───
        for pos in positions:
            bar = pos['bar']
            entry_px = pos['entry_px']
            atr_val = bar.get('atr', bar['close'] * 0.02)

            if pos['direction'] == 'LONG':
                sl_price = entry_px - SL_ATR * atr_val
                if bar.get('next_low', bar['close']) <= sl_price:
                    exit_px = sl_price * (1 - SLIPPAGE)
                else:
                    exit_px = bar['next_close'] * (1 - SLIPPAGE)
                ret_net = (exit_px / entry_px - 1) - COMMISSION * 2
            else:
                sl_price = entry_px + SL_ATR * atr_val
                if bar.get('next_high', bar['close']) >= sl_price:
                    exit_px = sl_price * (1 + SLIPPAGE)
                else:
                    exit_px = bar['next_close'] * (1 + SLIPPAGE)
                ret_net = (entry_px / exit_px - 1) - COMMISSION * 2

            pnl = pos['size'] * ret_net
            equity += pnl
            peak = max(peak, equity)
            outcome = 1 if pnl > 0 else 0
            trade_log.append({
                'date': d, 'sym': pos['sym'],
                'direction': pos['direction'],
                'ret_net': ret_net * 100,
                'pnl': pnl, 'outcome': outcome,
                'conf': pos['conf'],
            })
            key = f'{d.year}-{d.month:02d}'
            monthly_pnl[key] = monthly_pnl.get(key, 0) + pnl

        positions = []

        # ─── Open new positions ───
        if model is None:
            continue

        # Check exposure
        total_exposure = sum(p['size'] for p in positions)
        max_pos = INITIAL_CAPITAL * MAX_EXPOSURE * LEVERAGE

        current_capital = equity
        for b in bars_today:
            if total_exposure >= max_pos:
                break

            p = model.predict_proba(b['feat'].reshape(1, -1))[0][1]
            conf = min((p - 0.5) * 2, 1.0)

            if p >= threshold:
                direction = 'LONG'
                size = conf * RISK_PCT * LEVERAGE * current_capital
                entry_px = b['close'] * (1 + SLIPPAGE)
            elif p <= 1 - threshold:
                direction = 'SHORT'
                size = conf * RISK_PCT * LEVERAGE * current_capital
                entry_px = b['close'] * (1 - SLIPPAGE)
            else:
                continue

            if size <= 0:
                continue
            if total_exposure + size > max_pos:
                # Partial: use remaining capacity
                size = max_pos - total_exposure

            positions.append({
                'sym': b['sym'],
                'direction': direction,
                'size': size,
                'entry_px': entry_px,
                'bar': b,
                'conf': conf,
            })
            total_exposure += size

        # Print progress every ~30 trading days
        trade_count = len(trade_log)
        if trade_count % 500 == 0 and trade_count > 0:
            recent = trade_log[-500:]
            wr = sum(1 for t in recent if t['outcome'] == 1) / len(recent) * 100
            total_ret = (equity / INITIAL_CAPITAL - 1) * 100
            dd = (peak - equity) / peak * 100
            print(f'  {d}  Trades:{trade_count:>5d}  WR:{wr:>5.1f}%  Ret:{total_ret:>+7.2f}%  DD:{dd:>5.2f}%  Th:{threshold:.2f}')

    # Final stats
    total_ret = (equity / INITIAL_CAPITAL - 1) * 100
    dd = (peak - equity) / peak * 100

    print(f'\n  {"="*55}')
    print(f'  MOEX FUTURES + FX RESULTS (flat sizing)')
    print(f'  {"="*55}')
    print(f'  Period: {START} → {END} ({days} days)')
    print(f'  Leverage: {LEVERAGE}x | Risk: {RISK_PCT*100:.0f}%/trade')
    print(f'  Max Concurrent: {MAX_EXPOSURE*100:.0f}%')
    print(f'  Instruments: {len(symbols)}')
    print(f'  Model retrains: {train_count}')
    print(f'  Final threshold: {threshold:.3f}')
    print()
    print(f'  Trades: {len(trade_log)}')
    wins = sum(1 for t in trade_log if t['outcome'] == 1)
    losses = sum(1 for t in trade_log if t['outcome'] == 0)
    wr = wins / len(trade_log) * 100 if trade_log else 0
    print(f'  Win Rate: {wr:.1f}% | Wins: {wins} Losses: {losses}')
    print(f'  Return: {total_ret:+.2f}%')
    print(f'  Final Equity: {equity:,.0f}')
    print(f'  Max Drawdown: {dd:.2f}%')

    if wins and losses:
        pf = (sum(t['pnl'] for t in trade_log if t['pnl'] > 0) /
              abs(sum(t['pnl'] for t in trade_log if t['pnl'] < 0)))
        print(f'  Profit Factor: {pf:.2f}')
    avg_ret = np.mean([t['ret_net'] for t in trade_log])
    print(f'  Avg Trade Return: {avg_ret:.2f}%')

    monthly_returns = list(monthly_pnl.values())
    if monthly_returns:
        avg_monthly = np.mean(monthly_returns) / INITIAL_CAPITAL * 100
        print(f'  Avg Monthly: {avg_monthly:.2f}%')
        print(f'  Trades/Month: {len(trade_log) / len(monthly_returns):.1f}')

    prof_months = sum(1 for v in monthly_pnl.values() if v > 0)
    print(f'  Profitable Months: {prof_months}/{len(monthly_pnl)}')

    # Long vs Short
    longs = [t for t in trade_log if t['direction'] == 'LONG']
    shorts = [t for t in trade_log if t['direction'] == 'SHORT']
    if longs:
        lw = sum(1 for t in longs if t['outcome'] == 1)
        print(f'\n  Longs: {len(longs)} WR: {lw/len(longs)*100:.1f}%')
    if shorts:
        sw = sum(1 for t in shorts if t['outcome'] == 1)
        print(f'  Shorts: {len(shorts)} WR: {sw/len(shorts)*100:.1f}%')

    # Monthly breakdown
    print(f'\n  {"─"*55}')
    for mk in sorted(monthly_pnl.keys()):
        pnl = monthly_pnl[mk]
        pct = pnl / INITIAL_CAPITAL * 100
        print(f'  {mk}: {pnl:>+8,.0f} ({pct:>+6.2f}%)')

    # By symbol
    sym_stats = {}
    for t in trade_log:
        s = t['sym']
        if s not in sym_stats:
            sym_stats[s] = {'trades': 0, 'wins': 0, 'pnl': 0}
        sym_stats[s]['trades'] += 1
        sym_stats[s]['wins'] += t['outcome']
        sym_stats[s]['pnl'] += t['pnl']

    print(f'\n  {"─── SYMBOLS ───"}')
    for s in sorted(sym_stats, key=lambda x: -sym_stats[x]['pnl']):
        st = sym_stats[s]
        swr = st['wins'] / st['trades'] * 100
        print(f'  {s:25s}  trades={st["trades"]:>4d}  WR={swr:>5.1f}%  PnL={st["pnl"]:>+8,.0f}')

    # Return distribution
    returns = [t['ret_net'] for t in trade_log]
    if returns:
        ret_arr = np.array(returns)
        print(f'\n  {"─── RETURN DISTRIBUTION ───"}')
        for p in [0, 10, 25, 50, 75, 90, 100]:
            print(f'  {p:3d}th percentile: {np.percentile(ret_arr, p):>+7.2f}%')

        avg_win = np.mean([r for r in returns if r > 0]) if any(r > 0 for r in returns) else 0
        avg_loss = np.mean([r for r in returns if r < 0]) if any(r < 0 for r in returns) else 0
        print(f'\n  Avg Win:  {avg_win:>+7.2f}%')
        print(f'  Avg Loss: {avg_loss:>+7.2f}%')

    # Save trades
    trades_df = pd.DataFrame(trade_log)
    trades_path = REPORTS_DIR / 'trades_moex_futfx.csv'
    trades_df.to_csv(trades_path, index=False)
    print(f'\n  Trades saved: {trades_path}')

    # Monthly
    monthly_df = pd.DataFrame([
        {'month': mk, 'pnl': monthly_pnl[mk],
         'ret_pct': monthly_pnl[mk] / INITIAL_CAPITAL * 100}
        for mk in sorted(monthly_pnl.keys())
    ])
    monthly_path = REPORTS_DIR / 'monthly_moex_futfx.csv'
    monthly_df.to_csv(monthly_path, index=False)
    print(f'  Monthly saved: {monthly_path}')


if __name__ == '__main__':
    main()
