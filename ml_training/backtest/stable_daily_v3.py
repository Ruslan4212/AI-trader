#!/usr/bin/env python3
"""
STABLE DAILY STRATEGY v7 — best overall
- CONF_PERCENTILE = 75 (оптимальный баланс)
- DD-based position sizing + monthly risk halving
- ADX-адаптивные TP/SL (сильный тренд: шире, слабый: уже)
- DD-based position sizing (полный размер → редукция → стоп)
- Monthly risk halving: после убыточного месяца ps × 0.5
- ADX-адаптивные TP/SL (сильный тренд: шире, слабый: уже)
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
TOP_K = 3
SIGNAL_FREQ_HOURS = 2
TRAIN_WINDOW_DAYS = 60
RETRAIN_FREQ_DAYS = 7
MIN_TRAIN_ROWS = 5000
COMMISSION = 0.0004
SLIPPAGE = 0.0004
MAX_DD_LIMIT = 0.20
CONF_PERCENTILE = 75
ADX_THRESHOLD = 20
ADX_PERIOD = 14


def get_pairs():
    return [f.stem.replace("_5m", "") for f in sorted(DATA_DIR.glob("*_5m.csv"))
            if f.stem.replace("_5m", "") != "maticusdt"]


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


def adx(df, p=14):
    h, l, c = df["high"], df["low"], df["close"]
    plus_dm = h.diff().where((h.diff() > l.diff()) & (h.diff() > 0), 0.0)
    minus_dm = l.diff().abs().where((l.diff() > h.diff()) & (l.diff() < 0), 0.0)
    tr = pd.concat([h-l, (h-c.shift(1)).abs(), (l-c.shift(1)).abs()], axis=1).max(axis=1)
    atr_val = tr.ewm(alpha=1/p, min_periods=p, adjust=False).mean()
    pdi = 100 * plus_dm.ewm(alpha=1/p, min_periods=p, adjust=False).mean() / atr_val.replace(0, np.nan)
    ndi = 100 * minus_dm.ewm(alpha=1/p, min_periods=p, adjust=False).mean() / atr_val.replace(0, np.nan)
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1/p, min_periods=p, adjust=False).mean()


def compute_features(df):
    df = df.copy().set_index("time").sort_index()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    for w in [1, 3, 6, 12, 24, 48, 96]:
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
    df["bb_width"] = (4 * sd20) / s20.replace(0, np.nan)
    df["bb_pctb"] = (c - s20 + 2 * sd20) / (4 * sd20).replace(0, np.nan)
    df["atr_14"] = atr(df, 14)
    df["atr_pct"] = df["atr_14"] / c.replace(0, np.nan)
    df["adx"] = adx(df, ADX_PERIOD)
    lr = np.log(c / c.shift(1))
    df["vol_12"] = lr.rolling(12).std()
    df["vol_48"] = lr.rolling(48).std()
    vs = v.rolling(24).mean()
    df["vol_ratio"] = v / vs.replace(0, np.nan)
    df["range_24"] = (h.rolling(24).max() - l.rolling(24).min()) / c.replace(0, np.nan)
    df[f"target_{HORIZON}"] = c.shift(-HORIZON) / c - 1
    return df


def simulate(entry, direction, future, adx_val):
    if adx_val > 30:
        tp, sl, trail = 0.025, 0.015, 0.015
    else:
        tp, sl, trail = 0.020, 0.012, 0.012

    entry = entry * (1 + direction * SLIPPAGE)
    locked = False
    peak = 0.0
    exit_pnl = 0.0

    for price in future:
        pnl = (price / entry - 1) if direction == 1 else (entry / price - 1)
        peak = max(peak, pnl)
        if not locked and peak >= trail:
            locked = True
        if locked and pnl < trail:
            return trail - 2 * COMMISSION - 2 * SLIPPAGE, "trailing"
        if pnl >= tp:
            return tp - 2 * COMMISSION - 2 * SLIPPAGE, "tp"
        if not locked and pnl <= -sl:
            return -sl - 2 * COMMISSION - 2 * SLIPPAGE, "sl"
        exit_pnl = pnl
    return exit_pnl - 2 * COMMISSION - 2 * SLIPPAGE, "timeout"


def get_ps(dd, risk_mult):
    base = 1.0 / TOP_K
    if dd < 0.10:
        return base * risk_mult
    elif dd < 0.15:
        return 0.2 * risk_mult
    elif dd < MAX_DD_LIMIT:
        return 0.1 * risk_mult
    return 0.0


def get_leverage(conf, wr, dd):
    if conf >= 0.008:
        lev = 2.0
    elif conf >= 0.003:
        lev = 1.5
    else:
        lev = 1.2
    if wr > 0.55:
        lev *= 1.1
    elif wr < 0.45:
        lev *= 0.8
    if dd > 0.10:
        lev *= 0.6
    return min(max(lev, 1.0), 2.0)


def main():
    print("=" * 100)
    print("  STABLE DAILY STRATEGY v7 — best overall")
    print("  5+ сделок/день | 10%+/месяц | 1-2 убыт.мес/год | любой рынок")
    print("  CONF_PCT: {} | ADX-adaptive TP/SL | DD-based ps | Monthly risk halving".format(CONF_PERCENTILE))
    print("=" * 100)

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

    ct = all_data[pairs[0]].index
    for df in all_data.values():
        ct = ct.intersection(df.index)
    ct = pd.DatetimeIndex(sorted(ct))
    print(f"Common timeline: {len(ct)} rows, {ct.min()} → {ct.max()}")

    rows = []
    for p, df in all_data.items():
        df = df.reindex(ct)
        df[PRICE_COLS] = df[PRICE_COLS].ffill(limit=3)
        df = df.dropna(subset=PRICE_COLS)
        df["pair"] = p
        rows.append(df)

    stacked = pd.concat(rows, ignore_index=False).reset_index().rename(columns={"index": "time"})

    excl = set(PRICE_COLS + ["time", "pair", f"target_{HORIZON}"])
    fcols = [c for c in stacked.columns if c not in excl and pd.api.types.is_numeric_dtype(stacked[c])]
    print(f"Features: {len(fcols)} | Rows: {len(stacked)} | Pairs: {stacked['pair'].nunique()}")

    ts = pd.Timestamp("2024-10-01")
    te = pd.Timestamp("2026-06-16 23:55")
    tc = f"target_{HORIZON}"
    days = pd.date_range(ts, te, freq="D")

    trades = []
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    halted = False
    model = None
    last_train = -RETRAIN_FREQ_DAYS
    recent_preds = []
    risk_mult = 1.0
    prev_month = None
    prev_month_return = 0.0

    print(f"\nБэктест: {ts.date()} → {te.date()} ({len(days)} дней)")

    pair_dfs = {p: stacked[stacked["pair"] == p].sort_values("time").reset_index(drop=True) for p in pairs}
    pair_times = {p: pair_dfs[p]["time"].values for p in pairs}
    pair_closes = {p: pair_dfs[p]["close"].values for p in pairs}

    for i, day in enumerate(days):
        if i % 30 == 0:
            dd_pct = (peak - equity) / peak * 100
            print(f"  День {i+1}/{len(days)} | EQ: ${equity:.4f} | DD: {dd_pct:.1f}% | Сделок: {len(trades)}")

        if halted:
            continue

        current_month = day.to_period("M")
        if prev_month is not None and current_month != prev_month:
            if prev_month_return < 0:
                risk_mult = max(risk_mult * 0.5, 0.25)
                print(f"    📉 Месяц {prev_month} был убыточным ({prev_month_return:+.2f}%) → risk_mult = {risk_mult:.2f}")
            elif prev_month_return > 5:
                risk_mult = min(risk_mult * 1.5, 1.0)
            prev_month_return = 0.0
        prev_month = current_month

        dd = (peak - equity) / peak
        if dd >= MAX_DD_LIMIT:
            print(f"  ⛔ Достигнут лимит просадки {dd*100:.1f}% — торговля остановлена")
            halted = True
            continue

        if model is None or (i - last_train) >= RETRAIN_FREQ_DAYS:
            tr_end = day - pd.Timedelta(days=1)
            tr_start = tr_end - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
            mask = (stacked["time"] >= tr_start) & (stacked["time"] <= tr_end)
            tdf = stacked.loc[mask].dropna(subset=fcols + [tc])
            if len(tdf) >= MIN_TRAIN_ROWS:
                model = LGBMRegressor(
                    n_estimators=100, learning_rate=0.05, max_depth=5,
                    num_leaves=32, subsample=0.8, colsample_bytree=0.8,
                    random_state=42, n_jobs=4, verbose=-1
                )
                model.fit(tdf[fcols].fillna(0).values, tdf[tc].astype(float).values)
                last_train = i
                if i == 0 or i <= RETRAIN_FREQ_DAYS * 2:
                    print(f"  🤖 Модель обучена: {len(tdf)} строк")

        if model is None:
            continue

        day_start_equity = equity

        for hour in range(0, 24, SIGNAL_FREQ_HOURS):
            if halted:
                break

            signal_time = day + pd.Timedelta(hours=hour)
            signal_end = signal_time + pd.Timedelta(hours=SIGNAL_FREQ_HOURS)

            mask = (stacked["time"] >= signal_time) & (stacked["time"] < signal_end)
            window = stacked.loc[mask]

            if len(window) < len(pairs):
                continue

            X = window[fcols].fillna(0).values
            preds = model.predict(X)
            window = window.copy()
            window["prediction"] = preds
            window["abs_prediction"] = np.abs(preds)

            if "adx" in window.columns:
                window = window[window["adx"] > ADX_THRESHOLD]

            if len(window) < TOP_K:
                continue

            recent_preds.extend(preds.tolist())
            if len(recent_preds) > 1000:
                recent_preds = recent_preds[-1000:]
            if len(recent_preds) >= 100:
                conf_threshold = np.percentile(np.abs(recent_preds), CONF_PERCENTILE)
            else:
                conf_threshold = 0.0

            candidates = window[window["abs_prediction"] > conf_threshold]
            if len(candidates) < TOP_K:
                candidates = window

            selected = candidates.sort_values("abs_prediction", ascending=False).head(TOP_K)

            signal_equity = equity
            batch_pnl = 0.0

            ps = get_ps(dd, risk_mult)
            if ps == 0.0:
                continue

            wr = sum(1 for t in trades[-100:] if t["final_pnl"] > 0) / max(len(trades[-100:]), 1)

            for _, row in selected.iterrows():
                direction = 1 if row["prediction"] > 0 else -1
                entry_price = row["close"]
                entry_time = pd.Timestamp(row["time"])
                conf = row["abs_prediction"]
                adx_val = row.get("adx", 20)

                p = row["pair"]
                ptimes = pair_times[p]
                pcloses = pair_closes[p]
                pos = np.searchsorted(ptimes, np.datetime64(entry_time))
                future_prices = pcloses[pos + 1:pos + 1 + HORIZON * 2]

                if len(future_prices) == 0:
                    continue

                lev = get_leverage(conf, wr, dd)
                raw, reason = simulate(entry_price, direction, future_prices, adx_val)
                fpnl = raw * lev * ps
                batch_pnl += fpnl

                trades.append({
                    "date": day,
                    "time": entry_time,
                    "pair": p,
                    "direction": direction,
                    "confidence": conf,
                    "leverage": lev,
                    "raw_pnl": raw,
                    "ps": ps,
                    "final_pnl": fpnl,
                    "exit_reason": reason,
                })

            if batch_pnl != 0.0:
                equity = signal_equity * (1 + batch_pnl)
                peak = max(peak, equity)
                max_dd = max(max_dd, (peak - equity) / peak)
                if (peak - equity) / peak >= MAX_DD_LIMIT:
                    halted = True
                    break

        daily_ret = (equity - day_start_equity) / day_start_equity
        prev_month_return += daily_ret * 100

    trades_df = pd.DataFrame(trades)
    print(f"\n✓ Всего сделок: {len(trades_df)}")

    if len(trades_df) == 0:
        print("❌ Нет сделок!")
        return

    trades_df["month"] = trades_df["date"].dt.to_period("M")

    print(f"\n{'=' * 110}")
    print(f"  ПОМЕСЯЧНЫЙ ОТЧЁТ")
    print(f"{'=' * 110}")
    print(f"{'Месяц':<10} {'Доход%':>8} {'Сделок':>7} {'Win':>5} {'Loss':>5} {'Win%':>7} {'Сдел/д':>7} {'Avg PnL':>9} {'Avg Lev':>8} {'TP%':>5} {'SL%':>5} {'Tr%':>5} {'Equity':>10}")
    print("-" * 110)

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
        tpd = len(group) / nd if nd > 0 else 0
        tp_pct = len(group[group["exit_reason"] == "tp"]) / len(group) * 100
        sl_pct = len(group[group["exit_reason"] == "sl"]) / len(group) * 100
        tr_pct = len(group[group["exit_reason"] == "trailing"]) / len(group) * 100

        mstats.append({
            "month": str(month), "return": ret, "trades": len(group),
            "wins": len(win), "losses": len(lose), "win_rate": wr,
            "avg_pnl": apnl, "avg_lev": alev, "tpd": tpd, "eq": eq,
        })

        s = "+" if ret >= 0 else ""
        print(f"{str(month):<10} {s}{ret:>7.2f}% {len(group):>7} {len(win):>5} {len(lose):>5} {wr:>6.1f}% {tpd:>6.1f} {apnl:>+8.4f}% {alev:>7.2f}x {tp_pct:>4.0f}% {sl_pct:>4.0f}% {tr_pct:>4.0f}% ${eq:>9.4f}")

    tr = (eq - 1) * 100
    tt = len(trades_df)
    tw = len(trades_df[trades_df["final_pnl"] > 0])
    twr = tw / tt * 100
    nm = len(mstats)
    am = tr / nm if nm > 0 else 0.0
    nd_total = (te - ts).days
    atpd = tt / nd_total
    pm = sum(1 for r in mstats if r["return"] > 0)
    nm_neg = sum(1 for r in mstats if r["return"] <= 0)
    ny = nm / 12 if nm > 0 else 1

    print("-" * 110)
    print(f"{'ИТОГО':<10} {tr:>+7.2f}% {tt:>7} {tw:>5} {tt - tw:>5} {twr:>6.1f}% {atpd:>6.1f}")

    print(f"\n{'=' * 100}")
    print(f"  СВОДКА")
    print(f"{'=' * 100}")
    print(f"  Период: {mstats[0]['month']} → {mstats[-1]['month']} ({nm} мес, ~{ny:.1f} лет)")
    print(f"  Общая доходность: {tr:+.2f}%")
    print(f"  Средняя месячная: {am:+.2f}%")
    print(f"  Макс. просадка: {max_dd * 100:.2f}%")
    print(f"  Всего сделок: {tt}")
    print(f"  Сделок/день: {atpd:.2f}")
    print(f"  Win Rate: {twr:.1f}%")
    print(f"  Прибыльных: {pm}/{nm} ({pm / nm * 100:.0f}%)")
    print(f"  Убыточных: {nm_neg}/{nm} ({nm_neg / nm * 100:.0f}%)")
    print(f"  Убыт.мес/год: {nm_neg / ny:.1f}")
    print(f"  Финал: ${eq:.4f}")

    if mstats:
        bm = max(mstats, key=lambda x: x["return"])
        wm = min(mstats, key=lambda x: x["return"])
        print(f"  Лучший: {bm['month']} ({bm['return']:+.2f}%)")
        print(f"  Худший: {wm['month']} ({wm['return']:+.2f}%)")

    print(f"\n{'=' * 100}")
    print(f"  ЦЕЛИ")
    print(f"{'=' * 100}")
    goals = [
        ("5+ сделок/день", atpd >= 5, f"{atpd:.1f}"),
        ("10%+/месяц", am >= 10, f"{am:.1f}%"),
        ("Max 1-2 убыт.мес/год", nm_neg / ny <= 2, f"{nm_neg / ny:.1f}"),
        ("Win Rate > 55%", twr >= 55, f"{twr:.1f}%"),
        ("Max DD < 30%", max_dd * 100 < 30, f"{max_dd * 100:.1f}%"),
    ]
    for name, ok, val in goals:
        print(f"  {'✅' if ok else '❌'} | {name}: {val}")

    ok_count = sum(1 for g in goals if g[1])
    print(f"\n  {ok_count}/{len(goals)} целей достигнуто")
    print(f"{'=' * 100}")


if __name__ == "__main__":
    main()
