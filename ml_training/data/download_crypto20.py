#!/usr/bin/env python3
"""Download 20 major crypto pairs from Binance."""

import os, time, requests, pandas as pd
from datetime import datetime

OUT_DIR = os.path.join(os.path.dirname(__file__), "crypto20")
os.makedirs(OUT_DIR, exist_ok=True)

BINANCE_URL = "https://api.binance.com/api/v3/klines"

PAIRS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "DOTUSDT", "LINKUSDT",
    "MATICUSDT", "UNIUSDT", "LTCUSDT", "ATOMUSDT", "TRXUSDT",
    "APTUSDT", "ARBUSDT", "OPUSDT", "FILUSDT", "ICPUSDT",
]

def fetch_binance(symbol, interval, start_str="2020-01-01", end_str="2026-06-17"):
    start_ts = int(pd.Timestamp(start_str).timestamp() * 1000)
    end_ts = int(pd.Timestamp(end_str).timestamp() * 1000)
    
    all_data = []
    limit = 1000
    current_ts = start_ts
    
    while current_ts < end_ts:
        params = {"symbol": symbol, "interval": interval, "startTime": current_ts, "limit": limit}
        try:
            resp = requests.get(BINANCE_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if not data: break
            all_data.extend(data)
            last_ts = data[-1][0]
            current_ts = last_ts + 1
            if len(data) < limit: break
            time.sleep(0.05)
        except Exception as e:
            print(f"    Error: {e}")
            time.sleep(1)
    
    if not all_data: return pd.DataFrame()
    
    df = pd.DataFrame(all_data, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_buy_vol", "taker_buy_quote", "ignore"
    ])
    df["time"] = pd.to_datetime(df["open_time"], unit="ms")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    return df[["time", "open", "high", "low", "close", "volume"]]

def main():
    print("=" * 70)
    print(f"  DOWNLOADING {len(PAIRS)} PAIRS FROM BINANCE")
    print("=" * 70)
    
    for symbol in PAIRS:
        print(f"\n  [{symbol}] daily")
        df = fetch_binance(symbol, "1d")
        if df.empty:
            print(f"    No data")
            continue
        out_path = os.path.join(OUT_DIR, f"{symbol.lower()}_1d.csv")
        df.to_csv(out_path, index=False)
        print(f"    => {len(df)} rows: {df['time'].min().date()} to {df['time'].max().date()}, "
              f"close [{df['close'].min():.4f}, {df['close'].max():.4f}]")
        time.sleep(0.3)

if __name__ == "__main__":
    main()
