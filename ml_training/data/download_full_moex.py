import requests
import pandas as pd
import numpy as np
import time
import os

BASE_URL = "https://iss.moex.com/iss"
SYMBOLS = ["SBER", "GAZP", "LKOH", "YNDX", "ROSN", "TATN", "NVTK", "MGNT", "MOEX"]

def fetch_all_candles(symbol: str, from_date: str, to_date: str, interval: int = 24) -> pd.DataFrame:
    """Fetch ALL candles using offset-based pagination."""
    url = f"{BASE_URL}/engines/stock/markets/shares/boards/TQBR/securities/{symbol}/candles.json"
    all_data = []
    offset = 0
    limit = 500
    
    for page in range(20):
        params = {
            "from": from_date,
            "till": to_date,
            "interval": interval,
            "iss.meta": "off",
            "start": offset,
            "limit": limit,
        }
        
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            
            if "candles" not in data or not data["candles"].get("data"):
                break
            
            columns = data["candles"]["columns"]
            df = pd.DataFrame(data["candles"]["data"], columns=columns)
            
            if df.empty:
                break
                
            all_data.append(df)
            print(f"  Page {page+1} (offset={offset}): {len(df)} rows, {df['begin'].min()} to {df['begin'].max()}")
            
            if len(df) < limit:
                break
            
            offset += limit
            time.sleep(0.3)
            
        except Exception as e:
            print(f"  Error: {e}")
            break
    
    if not all_data:
        return pd.DataFrame()
    
    result = pd.concat(all_data, ignore_index=True)
    result = result.drop_duplicates(subset=["begin"])
    result = result.sort_values("begin").reset_index(drop=True)
    
    result = result.rename(columns={"begin": "time"})
    result["time"] = pd.to_datetime(result["time"])
    result["symbol"] = symbol
    
    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    
    return result[["time", "symbol", "open", "high", "low", "close", "volume"]]

def main():
    os.makedirs("data/raw", exist_ok=True)
    
    print("=" * 60)
    print("MOEX ISS: 2023-01-01 to 2025-12-31 (TRAINING)")
    print("=" * 60)
    
    all_train = []
    for symbol in SYMBOLS:
        print(f"\n{symbol}:")
        df = fetch_all_candles(symbol, "2023-01-01", "2025-12-31", interval=24)
        if not df.empty:
            print(f"  TOTAL: {len(df)} rows, {df['time'].min().date()} to {df['time'].max().date()}")
            all_train.append(df)
        else:
            print(f"  NO DATA for {symbol}")
        time.sleep(0.5)
    
    if all_train:
        train_df = pd.concat(all_train, ignore_index=True)
        train_df.to_parquet("data/raw/moex_2023_2025_full.parquet", index=False)
        print(f"\nSaved: {len(train_df)} rows to data/raw/moex_2023_2025_full.parquet")
    
    print("\n" + "=" * 60)
    print("MOEX ISS: 2026-01-01 to 2026-12-31 (TEST)")
    print("=" * 60)
    
    all_test = []
    for symbol in SYMBOLS:
        print(f"\n{symbol}:")
        df = fetch_all_candles(symbol, "2026-01-01", "2026-12-31", interval=24)
        if not df.empty:
            print(f"  TOTAL: {len(df)} rows, {df['time'].min().date()} to {df['time'].max().date()}")
            all_test.append(df)
        else:
            print(f"  NO DATA for {symbol}")
        time.sleep(0.5)
    
    if all_test:
        test_df = pd.concat(all_test, ignore_index=True)
        test_df.to_parquet("data/raw/moex_2026_full.parquet", index=False)
        print(f"\nSaved: {len(test_df)} rows to data/raw/moex_2026_full.parquet")

if __name__ == "__main__":
    main()
