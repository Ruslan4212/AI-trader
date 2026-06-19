#!/usr/bin/env python3
"""
STABLE DAILY STRATEGY v2
5+ сделок/день | 10%+/месяц | 1-2 убыт.месяца/год | любой рынок
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

DATA_DIR = Path("/home/rus/AIprojectFree/ml_training/data/crypto_5min")
PRICE_COLS = ["open", "high", "low", "close", "volume"]
HORIZON = 12
CONFIDENCE_THRESHOLD = 0.003
TOP_K = 10
SIGNAL_HOURS = [0, 4, 8, 12, 16, 20]  # 6 сигналов в день
TRAIN_WINDOW_DAYS = 45
RETRAIN_FREQ_DAYS = 5
MIN_TRAIN_ROWS = 3000
COMMISSION = 0.0004
SLIPPAGE = 0.0004
BASE_LEVERAGE = 2.0
MAX_LEVERAGE = 3.0
MAX_DD_LIMIT = 0.25
COOLDOWN_DAYS = 3


def get_pairs():
    return [f.stem.replace("_5m", "") for f in sorted(DATA_DIR.glob("*_5m.csv"))]


def load_pair(pair, start, end):
    path = DATA_DIR / f"{pair.lower()}_5m.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["time"])
    df.columns = [c.lower() for c in df.columns]
    df = df.sort_values("time").reset_index(drop=True)
    df = df[(df["time"] >= start) & (df["time"] <= end)].copy()
    return df if len(df) >= 1000 else None


def rsi(prices, w=14):
    d = prices.diff()
    g = d.where(d > 0, 0.0).ewm(alpha=1/w, min_periods=w, adjust=False).mean()
    l = (-d.where(d < 0, 0.0)).ewm(alpha=1/w, min_periods=w, adjust=False).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))


def atr(df, p=14):
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/p, min_periods=p, adjust=False).mean()


def compute_features(df):
    df = df.copy().set_index("time").sort_index()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    for w in [1,3,6,12,24,48,96]:
        df[f"ret_{w}"] = c / c.shift(w) - 1
    df["rsi_14"] = rsi(c, 14)
    df["rsi_28"] = rsi(c, 28)
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    e48 = c.ewm(span=48, adjust=False).mean()
    df["macd"] = e12 - e26
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["close_ema12"] = c / e12.replace(0, np.nan)
    df["close_ema48"] = c / e48.replace(0, np.nan)
    df["ema_12_48"] = e12 / e48.replace(0, np.nan)
    s20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std()
    df["bb_width"] = (4*sd20) / s20.replace(0, np.nan)
    df["bb_pctb"] = (c - s20 + 2*sd20) / (4*sd20).replace(0, np.nan)
    df["atr_14"] = atr(df, 14)
    df["atr_pct"] = df["atr_14"] / c.replace(0, np.nan)
    lr = np.log(c / c.shift(1))
    df["vol_12"] = lr.rolling(12).std()
    df["vol_48"] = lr.rolling(48).std()
    vs = v.rolling(24).mean()
    df["vol_ratio"] = v / vs.replace(0, np.nan)
    df["range_24"] = (h.rolling(24).max() - l.rolling(24).min()) / c.replace(0, np.nan)
    df[f"target_{HORIZON}"] = c.shift(-HORIZON) / c - 1
    return df


def simulate(entry, direction, future, atr_pct):
    tp = min(max(2.0 * atr_pct, 0.012), 0.035)
    sl = min(max(1.2 * atr_pct, 0.008), 0.020)
    trail = min(max(1.0 * atr_pct, 0.007), 0.025)
    
    entry = entry * (1 + direction * SLIPPAGE)
    locked = False
    peak = 0.0
    exit_pnl = 0.0
    reason = "timeout"
    
    for price in future:
        pnl = (price/entry - 1) if direction == 1 else (entry/price - 1)
        peak = max(peak, pnl)
        if not locked and peak >= trail:
            locked = True
        if locked and pnl < trail:
            return trail - 2*COMMISSION - 2*SLIPPAGE, "trailing", tp, sl, trail
        if pnl >= tp:
            return tp - 2*COMMISSION - 2*SLIPPAGE, "tp", tp, sl, trail
        if not locked and pnl <= -sl:
            return -sl - 2*COMMISSION - 2*SLIPPAGE, "sl", tp, sl, trail
        exit_pnl = pnl
    
    return exit_pnl - 2*COMMISSION - 2*SLIPPAGE, reason, tp, sl, trail


def get_leverage(conf, win_rate, dd):
    if conf >= 0.010: base = MAX_LEVERAGE
    elif conf >= 0.007: base = 2.5
    elif conf >= 0.005: base = 2.2
    else: base = BASE_LEVERAGE
    
    mult = 1.0
    if win_rate > 0.60: mult = 1.1
    elif win_rate > 0.55: mult = 1.0
    elif win_rate > 0.50: mult = 0.9
    else: mult = 0.7
    
    if dd > 0.15: mult *= 0.5
    elif dd > 0.10: mult *= 0.7
    elif dd > 0.05: mult *= 0.85
    
    return min(base * mult, MAX_LEVERAGE)


def main():
    print("="*100)
    print("  STABLE DAILY STRATEGY v2")
    print("  5+ сделок/день | 10%+/месяц | 1-2 убыт.месяца/год | любой рынок")
    print("="*100)

    gs = pd.Timestamp("2024-06-01")
    ge = pd.Timestamp("2026-06-16 23:55")
    pairs = get_pairs()
    print(f"\nЗагрузка {len(pairs)} пар...")

    all_data = {}
    for p in pairs:
        df = load_pair(p, gs, ge)
        if df is not None:
            df = compute_features(df)
            all_data[p] = df
            print(f"  ✓ {p}: {len(df)}")

    # Общая сетка времени
    ct = all_data[pairs[0]].index
    for df in all_data.values():
        ct = ct.intersection(df.index)
    ct = pd.DatetimeIndex(sorted(ct))

    # Стекинг
    rows = []
    for p, df in all_data.items():
        df = df.reindex(ct)
        df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
        df = df.dropna(subset=PRICE_COLS)
        df["pair"] = p
        rows.append(df)

    stacked = pd.concat(rows, ignore_index=False).reset_index().rename(columns={"index": "time"})
    stacked["pair"] = stacked["pair"].astype("category")

    excl = set(PRICE_COLS + ["time", "pair", f"target_{HORIZON}"])
    fcols = [c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]
    print(f"\nFeatures: {len(fcols)} | Rows: {len(stacked)}")

    # Бэктест
    ts = pd.Timestamp("2024-10-01")
    te = pd.Timestamp("2026-06-16 23:55")
    tc = f"target_{HORIZON}"
    days = pd.date_range(ts, te, freq="D")

    trades = []
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    cooldown = 0
    model = None
    last_train = -RETRAIN_FREQ_DAYS
    recent_pnl = []

    print(f"\nБэктест: {ts.date()} → {te.date()} ({len(days)} дней)")

    for i, day in enumerate(days):
        if i % 30 == 0:
            print(f"  День {i+1}/{len(days)} | EQ: ${equity:.4f} | DD: {(peak-equity)/peak*100:.1f}% | Сделок: {len(trades)}")

        dd = (peak - equity) / peak
        if dd >= MAX_DD_LIMIT:
            cooldown = COOLDOWN_DAYS
            print(f"  ⚠️  DD {dd*100:.1f}% → cooldown {COOLDOWN_DAYS}д")
        if cooldown > 0:
            cooldown -= 1
            continue

        # Обучение
        if model is None or (i - last_train) >= RETRAIN_FREQ_DAYS:
            tr_end = day - pd.Timedelta(days=1)
            tr_start = tr_end - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
            mask = (stacked["time"] >= tr_start) & (stacked["time"] <= tr_end)
            tdf = stacked.loc[mask].dropna(subset=fcols + [tc])
            if len(tdf) >= MIN_TRAIN_ROWS:
                model = LGBMRegressor(
                    n_estimators=80, learning_rate=0.08, max_depth=6,
                    num_leaves=48, subsample=0.85, colsample_bytree=0.85,
                    random_state=42, n_jobs=4, verbose=-1
                )
                model.fit(tdf[fcols].fillna(0).values, tdf[tc].astype(float).values)
                last_train = i

        if model is None:
            continue

        # 6 сигналов в день (каждые 4 часа)
        for hour in SIGNAL_HOURS:
            signal_time = pd.Timestamp(day.date()) + pd.Timedelta(hours=hour)
            
            # Берём ближайшие свечи к этому времени для каждой пары
            day_mask = stacked["time"].dt.date == day.date()
            hour_mask = (stacked["time"] >= signal_time) & (stacked["time"] < signal_time + pd.Timedelta(hours=4))
            combined = day_mask & hour_mask
            
            if combined.sum() == 0:
                continue
            
            # Берём последнюю свечу каждой пары в этом окне
            window = stacked.loc[combined].sort_values("time")
            # Группируем по pair и берём последнюю
            pred_df = window.groupby("pair", observed=True).last().reset_index()
            
            if len(pred_df) == 0:
                continue
            
            X = pred_df[fcols].fillna(0).values
            preds = model.predict(X)
            pred_df["prediction"] = preds
            pred_df["abs_prediction"] = np.abs(preds)
            # Без фильтра — берём TOP_K лучших по abs_prediction
            selected = pred_df.sort_values("abs_prediction", ascending=False).head(TOP_K)
            wr = sum(1 for p in recent_pnl[-50:] if p > 0) / max(len(recent_pnl[-50:]), 1)

            for _, row in selected.iterrows():
                direction = 1 if row["prediction"] > 0 else -1
                entry_price = row["close"]
                entry_time = pd.Timestamp(row["time"])
                conf = row["abs_prediction"]
                ap = row["atr_pct"] if not np.isnan(row.get("atr_pct", np.nan)) else 0.015

                # Будущие цены
                pdata = stacked[stacked["pair"] == row["pair"]]
                fmask = pdata["time"] > entry_time
                fprices = pdata.loc[fmask, "close"].head(HORIZON * 2).values

                if len(fprices) > 0:
                    raw, reason, tp, sl, trail = simulate(entry_price, direction, fprices, ap)
                    lev = get_leverage(conf, wr, dd)
                    ps = 1.0 / TOP_K
                    fpnl = raw * lev * ps

                    trades.append({
                        "date": day,
                        "time": entry_time,
                        "pair": row["pair"],
                        "direction": direction,
                        "confidence": conf,
                        "leverage": lev,
                        "tp": tp, "sl": sl, "trailing": trail,
                        "raw_pnl": raw, "final_pnl": fpnl,
                        "exit_reason": reason
                    })

                    recent_pnl.append(raw)
                    equity *= (1 + fpnl)
                    peak = max(peak, equity)
                    dd = (peak - equity) / peak
                    max_dd = max(max_dd, dd)

    trades_df = pd.DataFrame(trades)
    print(f"\n✓ Всего сделок: {len(trades_df)}")

    if len(trades_df) == 0:
        print("❌ Нет сделок!")
        return

    trades_df["month"] = trades_df["date"].dt.to_period("M")

    # Помесячный отчёт
    print(f"\n{'='*110}")
    print(f"  ПОМЕСЯЧНЫЙ ОТЧЁТ")
    print(f"{'='*110}")
    print(f"{'Месяц':<10} {'Доход%':>8} {'Сделок':>7} {'Win':>5} {'Loss':>5} {'Win%':>7} {'Сдел/д':>7} {'Avg PnL':>9} {'Avg Lev':>8} {'TP%':>5} {'SL%':>5} {'Trail%':>6} {'Equity':>10}")
    print("-"*110)

    eq = 1.0
    pk = 1.0
    mstats = []

    for month, group in trades_df.groupby("month"):
        ms_eq = eq
        win = group[group["final_pnl"] > 0]
        lose = group[group["final_pnl"] <= 0]
        nd = group["date"].nunique()

        for _, t in group.iterrows():
            eq *= (1 + t["final_pnl"])
            pk = max(pk, eq)

        ret = (eq / ms_eq - 1) * 100
        wr = len(win) / len(group) * 100
        apnl = group["final_pnl"].mean() * 100
        alev = group["leverage"].mean()
        tpd = len(group[group["exit_reason"] == "tp"]) / len(group) * 100
        sld = len(group[group["exit_reason"] == "sl"]) / len(group) * 100
        trd = len(group[group["exit_reason"] == "trailing"]) / len(group) * 100
        tpd_val = group["date"].nunique()
        tpd_ratio = len(group) / tpd_val if tpd_val > 0 else 0

        mstats.append({
            "month": str(month), "return": ret, "trades": len(group),
            "wins": len(win), "losses": len(lose), "win_rate": wr,
            "avg_pnl": apnl, "avg_lev": alev, "tpd": tpd_ratio, "eq": eq,
            "tp_pct": tpd, "sl_pct": sld, "trail_pct": trd
        })

        s = "+" if ret >= 0 else ""
        print(f"{str(month):<10} {s}{ret:>7.2f}% {len(group):>7} {len(win):>5} {len(lose):>5} {wr:>6.1f}% {tpd_ratio:>6.1f} {apnl:>+8.4f}% {alev:>7.2f}x {tpd:>4.0f}% {sld:>4.0f}% {trd:>5.0f}% ${eq:>9.4f}")

    # ИТОГИ
    tr = (eq - 1) * 100
    tt = len(trades_df)
    tw = len(trades_df[trades_df["final_pnl"] > 0])
    twr = tw / tt * 100
    nm = len(mstats)
    am = tr / nm
    nd = (te - ts).days
    atpd = tt / nd
    pm = sum(1 for r in mstats if r["return"] > 0)
    nm_neg = sum(1 for r in mstats if r["return"] <= 0)
    ny = nm / 12

    print("-"*110)
    print(f"{'ИТОГО':<10} {tr:>+7.2f}% {tt:>7} {tw:>5} {tt-tw:>5} {twr:>6.1f}% {atpd:>6.1f}")
    
    print(f"\n{'='*100}")
    print(f"  СВОДКА")
    print(f"{'='*100}")
    print(f"  Период: {mstats[0]['month']} → {mstats[-1]['month']} ({nm} мес, ~{ny:.1f} лет)")
    print(f"  Общая доходность: {tr:+.2f}%")
    print(f"  Средняя месячная: {am:+.2f}%")
    print(f"  Макс. просадка: {max_dd*100:.2f}%")
    print(f"  Всего сделок: {tt}")
    print(f"  Сделок/день: {atpd:.2f}")
    print(f"  Win Rate: {twr:.1f}%")
    print(f"  Прибыльных: {pm}/{nm} ({pm/nm*100:.0f}%)")
    print(f"  Убыточных: {nm_neg}/{nm} ({nm_neg/nm*100:.0f}%)")
    print(f"  Убыт.мес/год: {nm_neg/ny:.1f}")
    print(f"  Финал: ${eq:.4f}")
    
    if mstats:
        bm = max(mstats, key=lambda x: x["return"])
        wm = min(mstats, key=lambda x: x["return"])
        print(f"  Лучший: {bm['month']} ({bm['return']:+.2f}%)")
        print(f"  Худший: {wm['month']} ({wm['return']:+.2f}%)")
    
    # Проверка целей
    print(f"\n{'='*100}")
    print(f"  ЦЕЛИ")
    print(f"{'='*100}")
    goals = [
        ("5+ сделок/день", atpd >= 5, f"{atpd:.1f}"),
        ("10%+/месяц", am >= 10, f"{am:.1f}%"),
        ("Max 1-2 убыт.мес/год", nm_neg/ny <= 2, f"{nm_neg/ny:.1f}"),
        ("Win Rate > 55%", twr >= 55, f"{twr:.1f}%"),
        ("Max DD < 30%", max_dd*100 < 30, f"{max_dd*100:.1f}%"),
    ]
    for name, ok, val in goals:
        print(f"  {'✅' if ok else '❌'} | {name}: {val}")
    
    ok_count = sum(1 for g in goals if g[1])
    print(f"\n  {ok_count}/{len(goals)} целей достигнуто")
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
