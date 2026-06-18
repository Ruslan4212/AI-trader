import os, time, requests, pandas as pd
from datetime import datetime

BASE_URL = "https://iss.moex.com/iss"
FROM_DATE = "2015-01-01"
TO_DATE = "2026-06-17"
OUT_DIR = os.path.join(os.path.dirname(__file__), "fx")

def fetch_moex_fx(secid, symbol_name, interval=24):
    url = f"{BASE_URL}/engines/currency/markets/selt/boards/CETS/securities/{secid}/candles.json"
    all_dfs = []
    offset = 0
    limit = 500
    
    for page in range(50):
        params = {
            "from": FROM_DATE, "till": TO_DATE, "interval": interval,
            "iss.meta": "off", "start": offset, "limit": limit,
        }
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"    Error (page {page}): {e}")
            break
        
        if "candles" not in data or not data["candles"].get("data"):
            print(f"    No candle data")
            break
        
        columns = data["candles"]["columns"]
        rows = data["candles"]["data"]
        if not rows:
            break
        
        df = pd.DataFrame(rows, columns=columns)
        all_dfs.append(df)
        print(f"    Page {page+1}: {len(df)} candles, "
              f"{df['begin'].min()[:10]} to {df['begin'].max()[:10]}")
        
        if len(df) < limit:
            break
        offset += limit
        time.sleep(0.3)
    
    if not all_dfs:
        return pd.DataFrame()
    
    result = pd.concat(all_dfs, ignore_index=True)
    result = result.drop_duplicates(subset=["begin"])
    result = result.sort_values("begin").reset_index(drop=True)
    result = result.rename(columns={"begin": "time"})
    result["time"] = pd.to_datetime(result["time"])
    for col in ["open", "high", "low", "close"]:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    # volume may be null for FX, fill with 0
    result["volume"] = pd.to_numeric(result.get("volume", 0), errors="coerce").fillna(0)
    return result[["time", "open", "high", "low", "close", "volume"]]

# Test hourly candles (interval=60 for 1 hour)
def fetch_moex_fx_hourly(secid, symbol_name):
    """Fetch hourly candles. MOEX ISS returns candles 60 min each."""
    url = f"{BASE_URL}/engines/currency/markets/selt/boards/CETS/securities/{secid}/candles.json"
    all_dfs = []
    offset = 0
    limit = 500
    
    for page in range(200):
        params = {
            "from": "2023-01-01", "till": TO_DATE, "interval": 60,
            "iss.meta": "off", "start": offset, "limit": limit,
        }
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"    Error (page {page}): {e}")
            break
        
        if "candles" not in data or not data["candles"].get("data"):
            break
        
        columns = data["candles"]["columns"]
        rows = data["candles"]["data"]
        if not rows:
            break
        
        df = pd.DataFrame(rows, columns=columns)
        all_dfs.append(df)
        print(f"    Page {page+1}: {len(df)} candles, "
              f"{df['begin'].min()[:16]} to {df['begin'].max()[:16]}")
        
        if len(df) < limit:
            break
        offset += limit
        time.sleep(0.3)
    
    if not all_dfs:
        return pd.DataFrame()
    
    result = pd.concat(all_dfs, ignore_index=True)
    result = result.drop_duplicates(subset=["begin"])
    result = result.sort_values("begin").reset_index(drop=True)
    result = result.rename(columns={"begin": "time"})
    result["time"] = pd.to_datetime(result["time"])
    for col in ["open", "high", "low", "close"]:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    result["volume"] = pd.to_numeric(result.get("volume", 0), errors="coerce").fillna(0)
    return result[["time", "open", "high", "low", "close", "volume"]]

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    
    # Pairs to fetch: (SECID, display_name)
    pairs = [
        ("USD000UTSTOM", "USDRUB"),
        ("CNYRUB_TOM", "CNYRUB"),
        ("TRYRUB_TOM", "TRYRUB"),
        ("EUR_RUB__TOM", "EURRUB"),
        ("EURUSD000TOM", "EURUSD"),
        ("GBPRUB_TOM", "GBPRUB"),
    ]
    
    print("=" * 70)
    print(f"Downloading MOEX FX daily data ({FROM_DATE} to {TO_DATE})")
    print("=" * 70)
    
    for secid, name in pairs:
        print(f"\n[{name}] secid={secid}")
        df = fetch_moex_fx(secid, name)
        if df.empty:
            print(f"  NO DATA for {name}")
            continue
        out_path = os.path.join(OUT_DIR, f"{name}_daily.csv")
        df.to_csv(out_path, index=False)
        print(f"  ==> Saved {len(df)} rows to {out_path}")
        print(f"  Range: {df['time'].min()} to {df['time'].max()}")
        print(f"  Close: {df['close'].min():.4f} - {df['close'].max():.4f}")
    
    # Hourly data only for USDRUB (most important)
    print(f"\n{'=' * 70}")
    print(f"Downloading USDRUB hourly data (2023-01-01 to {TO_DATE})")
    print(f"{'=' * 70}")
    df_hr = fetch_moex_fx_hourly("USD000UTSTOM", "USDRUB")
    if not df_hr.empty:
        out_path = os.path.join(OUT_DIR, "USDRUB_hourly.csv")
        df_hr.to_csv(out_path, index=False)
        print(f"  ==> Saved {len(df_hr)} rows to {out_path}")
        print(f"  Range: {df_hr['time'].min()} to {df_hr['time'].max()}")
    
    # Also hourly for CNYRUB
    print(f"\n{'=' * 70}")
    print(f"Downloading CNYRUB hourly data (2023-01-01 to {TO_DATE})")
    print(f"{'=' * 70}")
    df_hr = fetch_moex_fx_hourly("CNYRUB_TOM", "CNYRUB")
    if not df_hr.empty:
        out_path = os.path.join(OUT_DIR, "CNYRUB_hourly.csv")
        df_hr.to_csv(out_path, index=False)
        print(f"  ==> Saved {len(df_hr)} rows to {out_path}")
        print(f"  Range: {df_hr['time'].min()} to {df_hr['time'].max()}")

if __name__ == "__main__":
    main()
