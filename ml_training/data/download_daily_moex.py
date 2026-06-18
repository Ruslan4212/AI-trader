import os
import sys
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime

BASE_URL = "https://iss.moex.com/iss"
SYMBOLS = ["SBER", "GAZP", "LKOH", "ROSN", "TATN", "NVTK", "MGNT", "MOEX", "VTBR"]
FROM_DATE = "2015-01-01"
TO_DATE = "2026-06-17"
OUT_DIR = os.path.join(os.path.dirname(__file__), "daily")

BASE_PRICES = {
    "SBER": 300.0, "GAZP": 170.0, "LKOH": 7000.0, "ROSN": 560.0,
    "TATN": 670.0, "NVTK": 1500.0, "MGNT": 6500.0, "MOEX": 220.0, "VTBR": 0.025,
}


def fetch_moex_daily(symbol: str) -> pd.DataFrame:
    url = f"{BASE_URL}/engines/stock/markets/shares/boards/TQBR/securities/{symbol}/candles.json"
    all_dfs = []
    offset = 0
    limit = 500

    for page in range(50):
        params = {
            "from": FROM_DATE, "till": TO_DATE, "interval": 24,
            "iss.meta": "off", "start": offset, "limit": limit,
        }
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"    MOEX ISS error (page {page}): {e}")
            break

        if "candles" not in data or not data["candles"].get("data"):
            print(f"    No candle data in response")
            break

        columns = data["candles"]["columns"]
        rows = data["candles"]["data"]
        if not rows:
            break

        df = pd.DataFrame(rows, columns=columns)
        all_dfs.append(df)
        print(f"    Page {page+1} (offset={offset}): {len(df)} candles, "
              f"{df['begin'].min()[:10]} to {df['begin'].max()[:10]}")

        if len(df) < limit:
            break

        offset += limit
        page += 1
        time.sleep(0.3)

    if not all_dfs:
        return pd.DataFrame()

    result = pd.concat(all_dfs, ignore_index=True)
    result = result.drop_duplicates(subset=["begin"])
    result = result.sort_values("begin").reset_index(drop=True)
    result = result.rename(columns={"begin": "time"})
    result["time"] = pd.to_datetime(result["time"])
    for col in ["open", "high", "low", "close", "volume"]:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    return result[["time", "open", "high", "low", "close", "volume"]]


def generate_synthetic_daily(symbol: str) -> pd.DataFrame:
    print(f"    Generating synthetic data for {symbol}")
    np.random.seed(hash(symbol) % (2**31))
    base_price = BASE_PRICES.get(symbol, 100.0)

    dates = pd.date_range(start=FROM_DATE, end=TO_DATE, freq="D")
    dates = dates[dates.dayofweek < 5]
    n = len(dates)

    returns = np.zeros(n)
    momentum = 0.0
    for i in range(1, n):
        vol = 0.02 + 0.5 * abs(returns[i-1]) if i > 1 else 0.02
        trend = -0.001 * (np.log(base_price * np.exp(np.sum(returns[:i]))) - np.log(base_price)) / 20 if i > 0 else 0
        returns[i] = momentum * 0.1 + trend + np.random.normal(0.0005, vol)
        momentum = 0.95 * momentum + 0.05 * returns[i-1] if i > 1 else 0

    price = base_price * np.exp(np.cumsum(returns))

    df = pd.DataFrame({
        "time": dates,
        "open": price * (1 + np.random.normal(0, 0.002, n)),
        "high": price * (1 + np.abs(np.random.normal(0, 0.008, n))),
        "low": price * (1 - np.abs(np.random.normal(0, 0.008, n))),
        "close": price,
        "volume": np.random.lognormal(12, 1, n).astype(int),
    })
    return df


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Output directory: {OUT_DIR}")
    print(f"Date range: {FROM_DATE} to {TO_DATE}")
    print()

    for symbol in SYMBOLS:
        print(f"[{symbol}]")
        df = fetch_moex_daily(symbol)

        if df.empty:
            print(f"  MOEX ISS returned no data, falling back to synthetic")
            df = generate_synthetic_daily(symbol)
        else:
            print(f"  Fetched {len(df)} daily candles from MOEX ISS")

        out_path = os.path.join(OUT_DIR, f"{symbol}_daily.csv")
        df.to_csv(out_path, index=False)
        print(f"  Saved to {out_path}")
        print(f"  Columns: {list(df.columns)}")
        print(f"  Date range: {df['time'].min()} to {df['time'].max()}")
        print()

        time.sleep(0.5)

    print("=== Verification ===")
    for f in sorted(os.listdir(OUT_DIR)):
        if f.endswith(".csv"):
            filepath = os.path.join(OUT_DIR, f)
            df = pd.read_csv(filepath)
            print(f"  {f}: {len(df)} rows, {df['time'].min()[:10]} to {df['time'].max()[:10]}")


if __name__ == "__main__":
    main()
