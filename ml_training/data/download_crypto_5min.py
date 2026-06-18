#!/usr/bin/env python3
"""Download 5-minute OHLCV data for 20 major crypto pairs from Binance."""

import os
import time
import logging
import requests
import pandas as pd
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

OUT_DIR = os.path.join(os.path.dirname(__file__), "crypto_5min")
os.makedirs(OUT_DIR, exist_ok=True)

BINANCE_URL = "https://api.binance.com/api/v3/klines"

PAIRS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "DOTUSDT", "LINKUSDT",
    "MATICUSDT", "UNIUSDT", "LTCUSDT", "ATOMUSDT", "TRXUSDT",
    "APTUSDT", "ARBUSDT", "OPUSDT", "FILUSDT", "ICPUSDT",
]

START_STR = "2023-01-01"
END_STR = "2026-06-17"
INTERVAL = "5m"
MAX_WORKERS = 5
MAX_RETRIES = 5
BASE_TIMEOUT = 30
COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_vol", "trades", "taker_buy_vol", "taker_buy_quote", "ignore"
]
OUTPUT_COLUMNS = ["time", "open", "high", "low", "close", "volume"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


def _interval_ms(interval: str) -> int:
    """Return milliseconds for a Binance interval string."""
    unit = interval[-1]
    value = int(interval[:-1])
    multipliers = {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}
    if unit not in multipliers:
        raise ValueError(f"Unsupported interval unit: {unit}")
    return value * multipliers[unit]


def _load_existing_start(out_path: str) -> int | None:
    """If a CSV exists, return the timestamp after the last candle to resume from."""
    if not os.path.exists(out_path):
        return None
    try:
        df = pd.read_csv(out_path, usecols=["time"])
        if df.empty:
            return None
        df["time"] = pd.to_datetime(df["time"])
        last_ts = int(df["time"].max().timestamp() * 1000)
        # Resume from the next interval to avoid duplicate candles.
        return last_ts + _interval_ms(INTERVAL)
    except Exception as exc:
        log.warning("Could not read existing file %s: %s. Will re-download.", out_path, exc)
        return None


def _request_with_retry(params: dict, max_retries: int = MAX_RETRIES) -> list:
    """Make a GET request to Binance klines with exponential backoff retries."""
    for attempt in range(max_retries):
        try:
            resp = requests.get(BINANCE_URL, params=params, timeout=BASE_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as exc:
            wait = (2 ** attempt) * 0.5 + (os.getpid() % 10) / 100
            log.warning("Request failed (attempt %d/%d): %s. Retrying in %.2fs...",
                        attempt + 1, max_retries, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch klines after {max_retries} attempts: {params}")


def fetch_binance(symbol: str, interval: str, start_ts: int, end_ts: int) -> pd.DataFrame:
    """Fetch paginated OHLCV klines for a single symbol and return a DataFrame."""
    all_data = []
    limit = 1000
    current_ts = start_ts
    step_ms = _interval_ms(interval)

    while current_ts < end_ts:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_ts,
            "limit": limit,
        }
        data = _request_with_retry(params)
        if not data:
            break

        all_data.extend(data)
        last_ts = data[-1][0]
        current_ts = last_ts + step_ms

        if len(data) < limit:
            break

        # Small polite delay inside the pagination loop.
        time.sleep(0.05)

    if not all_data:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    df = pd.DataFrame(all_data, columns=COLUMNS)
    df["time"] = pd.to_datetime(df["open_time"], unit="ms")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    return df[OUTPUT_COLUMNS]


def download_pair(symbol: str) -> dict:
    """Download (or append) 5m data for one pair and persist it to CSV."""
    log.info("[%s] Starting download", symbol)
    out_path = os.path.join(OUT_DIR, f"{symbol.lower()}_{INTERVAL}.csv")

    start_ts = int(pd.Timestamp(START_STR).timestamp() * 1000)
    end_ts = int(pd.Timestamp(END_STR).timestamp() * 1000)

    existing_start = _load_existing_start(out_path)
    if existing_start is not None:
        if existing_start >= end_ts:
            log.info("[%s] File is already up-to-date. Skipping.", symbol)
            return {"symbol": symbol, "rows": 0, "status": "up_to_date", "path": out_path}
        start_ts = existing_start
        log.info("[%s] Resuming from %s", symbol, pd.to_datetime(start_ts, unit="ms"))

    try:
        df = fetch_binance(symbol, INTERVAL, start_ts, end_ts)
    except Exception as exc:
        log.error("[%s] Download failed: %s", symbol, exc)
        return {"symbol": symbol, "rows": 0, "status": "failed", "error": str(exc)}

    if df.empty:
        log.info("[%s] No new data available", symbol)
        return {"symbol": symbol, "rows": 0, "status": "no_data", "path": out_path}

    # Filter to requested end date (Binance can return candles past end_ts).
    df = df[df["time"] < pd.to_datetime(END_STR)].copy()
    if df.empty:
        log.info("[%s] No new data within requested date range", symbol)
        return {"symbol": symbol, "rows": 0, "status": "no_data", "path": out_path}

    if existing_start is not None and os.path.exists(out_path):
        existing_df = pd.read_csv(out_path)
        combined = pd.concat([existing_df, df], ignore_index=True)
        combined["time"] = pd.to_datetime(combined["time"])
        combined = combined.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
        combined.to_csv(out_path, index=False)
        appended_rows = len(combined) - len(existing_df)
    else:
        df.to_csv(out_path, index=False)
        appended_rows = len(df)

    log.info(
        "[%s] Saved %d rows (%d new) to %s | range: %s to %s | close [%.4f, %.4f]",
        symbol,
        len(df),
        appended_rows,
        out_path,
        df["time"].min().date(),
        df["time"].max().date(),
        df["close"].min(),
        df["close"].max(),
    )
    return {
        "symbol": symbol,
        "rows": len(df),
        "new_rows": appended_rows,
        "status": "ok",
        "path": out_path,
    }


def main():
    log.info("=" * 70)
    log.info("DOWNLOADING %d PAIRS FROM BINANCE (%s, %s to %s)",
             len(PAIRS), INTERVAL, START_STR, END_STR)
    log.info("=" * 70)

    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_symbol = {executor.submit(download_pair, sym): sym for sym in PAIRS}
        for future in as_completed(future_to_symbol):
            results.append(future.result())

    total_rows = sum(r.get("rows", 0) for r in results)
    total_new = sum(r.get("new_rows", 0) for r in results)
    failures = [r for r in results if r.get("status") == "failed"]

    log.info("=" * 70)
    log.info("DONE. Total rows downloaded: %d, new rows appended: %d", total_rows, total_new)
    if failures:
        log.warning("Failed symbols: %s", ", ".join(r["symbol"] for r in failures))
    log.info("=" * 70)


if __name__ == "__main__":
    main()
