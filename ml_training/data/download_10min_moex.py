import time
import requests
import pandas as pd

SYMBOLS = ["SBER", "GAZP", "LKOH", "YNDX", "ROSN", "TATN", "NVTK", "MGNT", "MOEX"]
INTERVAL = 10
BASE_URL = "https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/{symbol}/candles.json"

PERIODS = {
    "training": {
        "from": "2023-01-03",
        "till": "2025-12-30",
        "out": "data/raw/moex_10min_2023_2025.parquet",
    },
    "test": {
        "from": "2026-01-05",
        "till": "2026-06-16",
        "out": "data/raw/moex_10min_2026.parquet",
    },
}


def fetch_all_candles(symbol, from_date, till_date):
    all_data = []
    start = 0
    page = 1
    while True:
        url = BASE_URL.format(symbol=symbol) + f"?from={from_date}&till={till_date}&interval={INTERVAL}&start={start}"
        resp = requests.get(url)
        resp.raise_for_status()
        payload = resp.json()

        candles = payload.get("candles", {})
        columns = candles.get("columns", [])
        rows = candles.get("data", [])
        if not rows:
            break

        col_map = {col: idx for idx, col in enumerate(columns)}

        for row in rows:
            record = {
                "time": row[col_map["begin"]],
                "open": row[col_map["open"]],
                "high": row[col_map["high"]],
                "low": row[col_map["low"]],
                "close": row[col_map["close"]],
                "volume": row[col_map["volume"]],
                "value": row[col_map["value"]],
                "symbol": symbol,
            }
            all_data.append(record)

        print(f"  Downloading {symbol}: page {page}, got {len(rows)} candles... total so far: {len(all_data)}")

        start += 500
        page += 1
        time.sleep(0.3)

    return all_data


def main():
    for period_name, cfg in PERIODS.items():
        print(f"\n=== {period_name.upper()} period ({cfg['from']} to {cfg['till']}) ===")
        all_rows = []
        for symbol in SYMBOLS:
            print(f"  [{symbol}]")
            rows = fetch_all_candles(symbol, cfg["from"], cfg["till"])
            all_rows.extend(rows)
            print(f"  [{symbol}] total: {len(rows)} candles")
            time.sleep(0.3)

        df = pd.DataFrame(all_rows)
        df["time"] = pd.to_datetime(df["time"])
        df = df.sort_values(["symbol", "time"]).reset_index(drop=True)
        before = len(df)
        df = df.drop_duplicates(subset=["time", "symbol"])
        after = len(df)
        print(f"  Total rows: {before}, after dedup: {after}")

        out_path = cfg["out"]
        df.to_parquet(out_path, index=False)
        print(f"  Saved {len(df)} rows to {out_path}")

        for symbol in SYMBOLS:
            cnt = (df["symbol"] == symbol).sum()
            print(f"    {symbol}: {cnt} candles")


if __name__ == "__main__":
    main()
