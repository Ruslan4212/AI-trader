#!/usr/bin/env python3
"""
Pure ML — ДНЕВНАЯ ПЕРЕБАЛАНСИРОВКА + SL (защита).
Сохраняет логику оригинала (вход→выход на след. close),
но добавляет SL как защиту от экстремальных движений.
TP: неограничен (следующий close), как в оригинале.
"""
import sys, warnings
from pathlib import Path
from datetime import date
from collections import defaultdict
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

BASE = Path(__file__).parent
DATA_DIR = BASE / 'backend' / 'data' / 'moex'
FX_DIR = Path('/home/rus/fx_data')
sys.path.insert(0, str(BASE))
from backend.app.ml.train_smc_poi import find_swing_levels

COMMISSION = 0.0005; SLIPPAGE = 0.001
INITIAL = 20_000.0
LEVERAGE = 5.0
RISK_PCT = 0.01
MAX_CONCURRENT = 0.50
START = date(2024, 1, 1)
MIN_TRAIN = 100

# SL: только защита от экстремальных движений (4x ATR)
SL_ATR = 4.0

FEATURES = ['stoch_k','stoch_d','rsi','ma_dist_20','ma_dist_50','atr_ratio','vol_ratio_5',
    'candle_body','candle_upper','candle_lower','price_position_20',
    'swing_high_dist','swing_low_dist','is_swing_high','is_swing_low',
    'hh_break','ll_break','hour','ret_5','ret_10']
SK=14; SD=3; SS=3; RS=14; EM=20; EM2=50; AP=14

def compute(df):
    c,h,lv,o,v = (df[c].values.astype(float) for c in ['close','high','low','open','volume'])
    n=len(df); df=df.copy()
    ll=pd.Series(lv).rolling(SK).min().values; hh=pd.Series(h).rolling(SK).max().values
    rng=hh-ll; sr=np.where(rng>0,(c-ll)/rng*100,50.0)
    sk = pd.Series(sr).rolling(SD).mean().values
    sd2 = pd.Series(pd.Series(sr).rolling(SD).mean().values).rolling(SS).mean().values
    df['stoch_k']=np.nan_to_num(sk,nan=50.0); df['stoch_d']=np.nan_to_num(sd2,nan=50.0)
    delta=c-np.roll(c,1); gn=np.where(delta>0,delta,0); ls=np.where(delta<0,-delta,0)
    ag=pd.Series(gn).ewm(alpha=1/RS).mean().values; al=pd.Series(ls).ewm(alpha=1/RS).mean().values
    df['rsi']=np.nan_to_num(100-100/(1+ag/np.where(al>0,al,np.nan)),nan=50.0)
    df['ema20']=pd.Series(c).ewm(span=EM).mean().values; df['ema50']=pd.Series(c).ewm(span=EM2).mean().values
    df['ma_dist_20']=c/np.where(df['ema20'].values>0,df['ema20'].values,c)-1
    df['ma_dist_50']=c/np.where(df['ema50'].values>0,df['ema50'].values,c)-1
    tr=np.maximum(np.maximum(np.abs(h-lv),np.abs(h-np.roll(c,1))),np.abs(lv-np.roll(c,1)))
    tr[0]=np.nan; df['atr']=pd.Series(tr).rolling(AP).mean().values; df['atr_ratio']=df['atr'].values/np.where(c>0,c,np.nan)
    df['vol_ma5']=pd.Series(v).rolling(5,min_periods=1).mean().values; df['vol_ratio_5']=v/np.where(df['vol_ma5'].values>0,df['vol_ma5'].values,1.0)
    cr=h-lv; crs=np.where(cr>0,cr,np.nan)
    df['candle_body']=np.abs(c-o)/crs; df['candle_upper']=(h-np.maximum(o,c))/crs; df['candle_lower']=(np.minimum(o,c)-lv)/crs
    h20=pd.Series(h).rolling(20,min_periods=1).max().values; l20=pd.Series(lv).rolling(20,min_periods=1).min().values; r20=h20-l20
    df['price_position_20']=np.where(r20>0,(c-l20)/r20,0.5)
    sh,sl=find_swing_levels(h,lv); df['is_swing_high']=sh.astype(float); df['is_swing_low']=sl.astype(float)
    sha=np.where(sh)[0]; sla=np.where(sl)[0]; shd=np.full(n,np.nan); sld=np.full(n,np.nan)
    for i in range(n):
        if len(sha):
            ix=np.searchsorted(sha,i)
            if ix==0: shd[i]=h[sha[0]]-c[i]
            elif ix>=len(sha): shd[i]=h[sha[-1]]-c[i]
            else: d1=h[sha[ix]]-c[i]; d2=h[sha[ix-1]]-c[i]; shd[i]=d1 if abs(d1)<abs(d2) else d2
        if len(sla):
            ix=np.searchsorted(sla,i)
            if ix==0: sld[i]=c[i]-lv[sla[0]]
            elif ix>=len(sla): sld[i]=c[i]-lv[sla[-1]]
            else: d1=c[i]-lv[sla[ix]]; d2=c[i]-lv[sla[ix-1]]; sld[i]=d1 if abs(d1)<abs(d2) else d2
    df['swing_high_dist']=np.nan_to_num(shd/np.where(c>0,c,1),nan=0.0)
    df['swing_low_dist']=np.nan_to_num(sld/np.where(c>0,c,1),nan=0.0)
    df['hh_break']=np.r_[0,(c[1:]>h20[:-1]).astype(float)]; df['ll_break']=np.r_[0,(c[1:]<l20[:-1]).astype(float)]
    if 'time' in df.columns: df['hour']=pd.to_datetime(df['time']).dt.hour.astype(float)
    df['ret_5']=np.r_[np.zeros(min(5,n)),c[5:]/c[:-5]-1] if n>5 else 0
    df['ret_10']=np.r_[np.zeros(min(10,n)),c[10:]/c[:-10]-1] if n>10 else 0
    return df.fillna(0.0)

def load_all():
    symbols = {}
    for d in [DATA_DIR, FX_DIR]:
        if not d.exists(): continue
        for f in sorted(d.glob('*.parquet')):
            try:
                df = pd.read_parquet(f)
                if 'time' in df.columns: df['time'] = pd.to_datetime(df['time'])
                elif 'timestamp' in df.columns: df['time'] = pd.to_datetime(df['timestamp'])
                else: continue
                df = df.sort_values('time').reset_index(drop=True)
                cols = {c:c for c in ['open','high','low','close','volume'] if c in df.columns}
                if any(k not in cols for k in ['open','high','low','close']): continue
                df = df[['time']+list(cols.keys())]
                df = df.set_index('time').resample('D').agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'}).dropna().reset_index()
                if len(df) < 100: continue
                symbols[f.stem] = compute(df)
            except: pass
    return symbols

def mt(x, y):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    Xt, Xv, yt, yv = train_test_split(x, y, test_size=0.2, shuffle=False)
    try:
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0, class_weight='balanced',
            random_state=42, verbose=-1, n_jobs=-1)
        m.fit(Xt, yt)
    except:
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
            eval_metric='logloss', random_state=42, n_jobs=-1)
        m.fit(Xt, yt)
    p = m.predict_proba(Xv)[:, 1]
    best_th, best_ret, best_n = 0.5, -999, 0
    for th in np.arange(0.50, 0.98, 0.025):
        long = (p >= th); short = (p <= 1 - th)
        ret_val = 0.0; n_ = 0
        for i in range(len(p)):
            if long[i]:
                conf = min((p[i] - 0.5) * 2, 1.0)
                ret_val += conf * (1 if yv[i] == 1 else -1); n_ += 1
            elif short[i]:
                conf = min((0.5 - p[i]) * 2, 1.0)
                ret_val += conf * (1 if yv[i] == 0 else -1); n_ += 1
        if n_ >= 5 and ret_val > best_ret:
            best_ret, best_th, best_n = ret_val, th, n_
    if best_n == 0: best_th = 0.5
    return m, best_th, {'val_ret': best_ret, 'val_trades': best_n, 'val_acc': accuracy_score(yv, (p >= 0.5).astype(int))}

def run():
    print('='*66)
    print('  PURE ML — DAILY REBALANCE + SL (safety, 4x ATR)')
    print(f'  TP: next close (original logic, unlimited)')
    print(f'  Period: {START} to {date.today()}')
    print('='*66)

    print('\n[1] Loading...')
    symbols = load_all()
    symbols = {k: v for k, v in symbols.items() if 'USDT' in k}
    print(f'  Symbols: {len(symbols)}')

    print('\n[2] Building dataset...')
    all_bars = []
    for sym, df in symbols.items():
        c = df['close'].values.astype(float)
        o = df['open'].values.astype(float)
        h = df['high'].values.astype(float)
        l = df['low'].values.astype(float)
        atr = df['atr'].values.astype(float)
        for i in range(80, len(df)-1):
            dt = df.iloc[i]['time']
            if dt.date() < START: continue
            feat = np.zeros(len(FEATURES))
            fmap = {n:i for i,n in enumerate(FEATURES)}
            for col in FEATURES:
                if col in df.columns: feat[fmap[col]] = float(df.iloc[i][col])
            ret_fwd = (c[i+1] / c[i] - 1) * 100
            if abs(ret_fwd) < 0.05: continue
            all_bars.append({
                'dt': dt.date(), 'sym': sym, 'feat': feat,
                'target': 1 if ret_fwd > 0 else 0,
                'close': float(c[i]), 'next_close': float(c[i+1]),
                'next_low': float(l[i+1]) if i+1 < len(l) else float(l[i]),
                'next_high': float(h[i+1]) if i+1 < len(h) else float(h[i]),
                'atr': float(atr[i]),
            })
    print(f'  Bars: {len(all_bars)}')

    by_day = defaultdict(list)
    for x in all_bars: by_day[x['dt']].append(x)
    days = sorted(by_day)
    print(f'  Days: {len(days)}')

    print('\n[3] Walk-forward...')
    model = None; threshold = 0.5; trained_days = 0
    trades = []; equity = INITIAL; peak_eq = INITIAL
    positions = []; monthly_pnl = defaultdict(float)

    for di, d in enumerate(days):
        today_bars = by_day[d]

        # Train
        if di % 20 == 0:
            prior = [x for k in days[:di] for x in by_day[k]]
            if len(prior) >= MIN_TRAIN:
                X = np.array([x['feat'] for x in prior])
                y = np.array([x['target'] for x in prior])
                model, threshold, stats = mt(X, y)
                trained_days += 1
                if trained_days % 10 == 0:
                    print(f'  [train] {d} n={len(X)} th={threshold:.3f} '
                          f'val_ret={stats["val_ret"]:.1f}% acc={stats["val_acc"]*100:.1f}%', flush=True)

        # Close prior day positions (with protection check)
        for pos in positions:
            bar = pos['bar']
            entry_px = pos['entry_px']
            direction = pos['direction']

            # SL check on next bar (intraday protection)
            atr_val = bar.get('atr', bar['close'] * 0.02)
            if direction == 'LONG':
                sl_price = entry_px - SL_ATR * atr_val
                next_low = bar.get('next_low', bar['close'])
                if next_low <= sl_price:
                    exit_px = sl_price * (1 - SLIPPAGE)
                    exit_reason = 'SL'
                else:
                    exit_px = bar['next_close'] * (1 - SLIPPAGE)
                    exit_reason = 'CLOSE'
            else:
                sl_price = entry_px + SL_ATR * atr_val
                next_high = bar.get('next_high', bar['close'])
                if next_high >= sl_price:
                    exit_px = sl_price * (1 + SLIPPAGE)
                    exit_reason = 'SL'
                else:
                    exit_px = bar['next_close'] * (1 + SLIPPAGE)
                    exit_reason = 'CLOSE'

            ret_net = (exit_px / entry_px - 1) - COMMISSION * 2 if direction == 'LONG' else (entry_px / exit_px - 1) - COMMISSION * 2
            pnl = pos['size'] * ret_net
            equity += pnl; peak_eq = max(peak_eq, equity)
            trades.append({
                'date': d, 'sym': pos['sym'], 'direction': direction,
                'ret_net': ret_net * 100, 'pnl': pnl,
                'outcome': 1 if pnl > 0 else 0,
                'conf': pos['conf'], 'exit_reason': exit_reason,
            })
            monthly_pnl[f'{d.year}-{d.month:02d}'] += pnl

        positions = []
        total_exposure = 0.0

        # Open new positions
        for bar in today_bars:
            if model is None: continue
            p = model.predict_proba(bar['feat'].reshape(1, -1))[0, 1]

            is_long = p >= threshold; is_short = p <= 1 - threshold
            if not is_long and not is_short: continue

            if is_long:
                conf = min((p - 0.5) * 2, 1.0)
                pos_size = conf * RISK_PCT * LEVERAGE * INITIAL
                entry_px = bar['close'] * (1 + SLIPPAGE)
            else:
                conf = min((0.5 - p) * 2, 1.0)
                pos_size = conf * RISK_PCT * LEVERAGE * INITIAL
                entry_px = bar['close'] * (1 - SLIPPAGE)

            if total_exposure + pos_size / INITIAL > MAX_CONCURRENT: continue
            total_exposure += pos_size / INITIAL

            positions.append({
                'sym': bar['sym'], 'direction': 'LONG' if is_long else 'SHORT',
                'bar': bar, 'entry_px': entry_px, 'size': pos_size,
                'conf': conf,
            })

        if (di + 1) % 30 == 0 or di == 0:
            nt = len(trades); w = sum(1 for t in trades if t['outcome'] == 1)
            wr = w / nt * 100 if nt else 0; rp = (equity - INITIAL) / INITIAL * 100
            dd = (equity - peak_eq) / peak_eq * 100
            sl_count = sum(1 for t in trades if t.get('exit_reason') == 'SL')
            print(f'  {d}  T:{nt:>4d}  WR:{wr:>5.1f}%  Ret:{rp:>+7.2f}%  '
                  f'DD:{dd:>5.2f}%  SL:{sl_count}  Th:{threshold:.2f}', flush=True)

    n = len(trades)
    if n == 0: print('\n  No trades!'); return
    wins = sum(1 for t in trades if t['outcome'] == 1)
    wr = wins / n * 100; ret_pct = (equity - INITIAL) / INITIAL * 100

    pk2 = INITIAL; eq2 = INITIAL; mdd = 0.0
    for t in trades: eq2 += t['pnl']; pk2 = max(pk2, eq2); mdd = min(mdd, (eq2 - pk2) / pk2)
    gw = sum(t['pnl'] for t in trades if t['outcome'] == 1) or 0
    gl = abs(sum(t['pnl'] for t in trades if t['outcome'] == 0)) or 1
    pf = gw / gl
    months_active = max(sum(1 for v in monthly_pnl.values() if v != 0), 1)
    avg_mo = sum(monthly_pnl.values()) / max(len(monthly_pnl), 1) / INITIAL * 100

    longs = sum(1 for t in trades if t['direction'] == 'LONG')
    shorts = sum(1 for t in trades if t['direction'] == 'SHORT')
    lw = sum(1 for t in trades if t['direction'] == 'LONG' and t['outcome'] == 1)
    sw = sum(1 for t in trades if t['direction'] == 'SHORT' and t['outcome'] == 1)
    lwr = lw / max(longs, 1) * 100; swr = sw / max(shorts, 1) * 100

    sl_t = sum(1 for t in trades if t.get('exit_reason') == 'SL')
    cl_t = sum(1 for t in trades if t.get('exit_reason') == 'CLOSE')

    win_r = [t['ret_net'] for t in trades if t['outcome'] == 1]
    los_r = [t['ret_net'] for t in trades if t['outcome'] == 0]
    avg_win = np.mean(win_r) if win_r else 0
    avg_loss = abs(np.mean(los_r)) if los_r else 1
    rr_ratio = avg_win / avg_loss if avg_loss > 0 else 0

    print(f'\n  {"="*54}')
    print(f'  RESULTS: DAILY REBALANCE + SL(4x ATR)')
    print(f'  {"="*54}')
    print(f'  Total Return: {ret_pct:+.2f}%')
    print(f'  Final Equity: {equity:,.0f}')
    print(f'  Max Drawdown: {mdd*100:.2f}%')
    print(f'  Trades: {n} | Win Rate: {wr:.1f}%')
    print(f'  Profit Factor: {pf:.2f}')
    print(f'  Avg Win: {avg_win:.2f}% | Avg Loss: {avg_loss:.2f}%')
    print(f'  Win/Loss Ratio: {rr_ratio:.2f} (target: >=3.0)')
    print(f'  Avg Monthly: {avg_mo:.2f}%')
    print(f'  Profitable Months: {sum(1 for v in monthly_pnl.values() if v > 0)}/{months_active}')
    print(f'  ')
    print(f'  Exit Reasons:')
    print(f'    SL ({SL_ATR}x ATR): {sl_t} ({sl_t/max(n,1)*100:.1f}%) — защита сработала')
    print(f'    Close (next day): {cl_t} ({cl_t/max(n,1)*100:.1f}%) — плановый выход')
    print(f'  ')
    print(f'  Longs: {longs} WR: {lwr:.1f}% | Shorts: {shorts} WR: {swr:.1f}%')
    print()
    for mo in sorted(monthly_pnl):
        pct = monthly_pnl[mo] / INITIAL * 100
        print(f'  {mo}: {monthly_pnl[mo]:+,.0f} ({pct:+.2f}%)')

    print(f'\n  {"="*54}')
    print(f'  R:R = {rr_ratio:.2f}:1  {"MET (>=3.0)" if rr_ratio >= 3.0 else "NEED 3:1"}:1')
    print(f'  {"="*54}')

    out_dir = BASE / 'reports'
    out_dir.mkdir(exist_ok=True)
    import csv
    csv_path = out_dir / 'trades_sl_tp.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['date','sym','direction','ret_net','pnl','outcome','conf','exit_reason'])
        w.writeheader()
        for t in trades: w.writerow({k: t.get(k,'') for k in ['date','sym','direction','ret_net','pnl','outcome','conf','exit_reason']})
    print(f'  Trades saved: {csv_path}')
    mo_path = out_dir / 'monthly_sl_tp.csv'
    with open(mo_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['month','pnl','pct'])
        for mo in sorted(monthly_pnl): w.writerow([mo, round(monthly_pnl[mo],2), round(monthly_pnl[mo]/INITIAL*100,4)])
    print(f'  Monthly saved: {mo_path}')

if __name__ == '__main__':
    run()
