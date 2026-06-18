import requests
import pandas as pd
import time
import os

BASE_URL = "https://iss.moex.com/iss"
SYMBOLS = ["SBER", "GAZP", "LKOH", "YNDX", "ROSN", "TATN", "NVTK", "MGNT", "MOEX"]

def fetch_moex_candles(symbol, from_date, to_date, interval=24):
    url = f"{BASE_URL}/engines/stock/markets/shares/boards/TQBR/securities/{symbol}/candles.json"
    all_data = []
    start = from_date
    max_pages = 10

    for page in range(max_pages):
        params = {
            "from": start, "till": to_date, "interval": interval,
            "iss.meta": "off", "limit": 500,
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
            if len(df) < 500:
                break
            earliest = df["begin"].min()
            start = earliest[:10]
            time.sleep(0.15)
        except Exception as e:
            print(f"[{symbol}] page {page}: {e}")
            break

    if not all_data:
        return pd.DataFrame()
    result = pd.concat(all_data, ignore_index=True)
    result = result.drop_duplicates(subset=["begin"])
    result = result.sort_values("begin")
    result = result.rename(columns={"begin": "time"})
    result["time"] = pd.to_datetime(result["time"])
    result["symbol"] = symbol
    return result[["time", "symbol", "open", "high", "low", "close", "volume"]]

for symbol in SYMBOLS:
    print(f"Downloading {symbol} 2023-2025...", end=" ", flush=True)
    df = fetch_moex_candles(symbol, "2023-01-01", "2025-12-31")
    if not df.empty:
        print(f"{len(df)} rows, close [{df['close'].min():.2f}, {df['close'].max():.2f}]")
        os.makedirs("data/raw", exist_ok=True)
        df.to_parquet(f"data/raw/train_{symbol}.parquet", index=False)
    else:
        print("NO DATA")
    time.sleep(0.3)

for symbol in SYMBOLS:
    print(f"Downloading {symbol} 2026...", end=" ", flush=True)
    df = fetch_moex_candles(symbol, "2026-01-01", "2026-12-31")
    if not df.empty:
        print(f"{len(df)} rows, close [{df['close'].min():.2f}, {df['close'].max():.2f}]")
        os.makedirs("data/raw", exist_ok=True)
        df.to_parquet(f"data/raw/test_{symbol}.parquet", index=False)
    else:
        print("NO DATA")
    time.sleep(0.3)

print("Done!")
