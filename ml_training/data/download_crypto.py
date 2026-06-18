#!/usr/bin/env python3
"""Download crypto OHLCV data from Binance public API."""

import os, time, json, requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

OUT_DIR = os.path.join(os.path.dirname(__file__), "crypto")
os.makedirs(OUT_DIR, exist_ok=True)

# Binance public API - no key needed for klines
BINANCE_URL = "https://api.binance.com/api/v3/klines"

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
INTERVALS = {
    "1d": "1d",
    "1h": "1h",
}

def fetch_binance(symbol, interval, start_str="2018-01-01", end_str="2026-06-17"):
    """Fetch OHLCV data from Binance. Returns DataFrame with time, open, high, low, close, volume."""
    start_ts = int(pd.Timestamp(start_str).timestamp() * 1000)
    end_ts = int(pd.Timestamp(end_str).timestamp() * 1000)
    
    all_data = []
    limit = 1000
    current_ts = start_ts
    
    while current_ts < end_ts:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_ts,
            "limit": limit,
        }
        
        try:
            resp = requests.get(BINANCE_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            
            if not data:
                break
            
            all_data.extend(data)
            
            # Update to next batch
            last_ts = data[-1][0]
            current_ts = last_ts + 1
            
            # Progress
            last_date = datetime.fromtimestamp(last_ts / 1000).strftime("%Y-%m-%d")
            print(f"    {symbol} {interval}: {len(data)} candles, up to {last_date}")
            
            time.sleep(0.1)  # rate limit
            
            if len(data) < limit:
                break
                
        except Exception as e:
            print(f"    Error: {e}")
            time.sleep(1)
            continue
    
    if not all_data:
        return pd.DataFrame()
    
    # Convert to DataFrame
    # Binance klines format: [open_time, open, high, low, close, volume, ...]
    df = pd.DataFrame(all_data, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_buy_vol", "taker_buy_quote", "ignore"
    ])
    
    df["time"] = pd.to_datetime(df["open_time"], unit="ms")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    
    df = df.drop_duplicates(subset=["time"])
    df = df.sort_values("time").reset_index(drop=True)
    
    return df[["time", "open", "high", "low", "close", "volume"]]


def main():
    print("=" * 70)
    print("  DOWNLOADING CRYPTO DATA FROM BINANCE")
    print("=" * 70)
    
    for symbol in SYMBOLS:
        for interval_name, interval_code in INTERVALS.items():
            print(f"\n  [{symbol}] ({interval_name})")
            df = fetch_binance(symbol, interval_code)
            
            if df.empty:
                print(f"    No data returned")
                continue
            
            out_path = os.path.join(OUT_DIR, f"{symbol.lower()}_{interval_name}.csv")
            df.to_csv(out_path, index=False)
            print(f"    => Saved {len(df)} rows to {out_path}")
            print(f"    Range: {df['time'].min()} to {df['time'].max()}")
            print(f"    Close: {df['close'].min():.2f} - {df['close'].max():.2f}")
            
            time.sleep(0.5)

if __name__ == "__main__":
    main()
