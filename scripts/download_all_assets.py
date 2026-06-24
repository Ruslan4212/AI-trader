#!/usr/bin/env python3
"""
Download MOEX futures + currency data from ISS API.
Saves as 1h parquet files matching existing format in backend/data/moex/.
"""
import sys, json, time, warnings
from pathlib import Path
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

ISS_BASE = 'https://iss.moex.com/iss'
DATA_DIR = Path('/home/rus/AIprojectFree/backend/data/moex')
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Futures: engine=futures, market=forts, board=RCMS
# FX: engine=currency, market=selt, board=CETS
INSTRUMENTS = {
    # --- Futures ---
    'SiU6':   {'engine': 'futures', 'market': 'forts', 'board': 'RCMS', 'name': 'USDRUB_fut_1h'},
    'UDU6':   {'engine': 'futures', 'market': 'forts', 'board': 'RCMS', 'name': 'USDRUB_mini_fut_1h'},
    'CRU6':   {'engine': 'futures', 'market': 'forts', 'board': 'RCMS', 'name': 'CNYRUB_fut_1h'},
    'EuU6':   {'engine': 'futures', 'market': 'forts', 'board': 'RCMS', 'name': 'EURRUB_fut_1h'},
    'EDU6':   {'engine': 'futures', 'market': 'forts', 'board': 'RCMS', 'name': 'EURRUB_mini_fut_1h'},
    # --- Currency ---
    'USD000UTSTOM': {'engine': 'currency', 'market': 'selt', 'board': 'CETS', 'name': 'USDRUB_1h'},
    'EUR_RUB__TOM': {'engine': 'currency', 'market': 'selt', 'board': 'CETS', 'name': 'EURRUB_1h'},
    'CNYRUB_TOM':   {'engine': 'currency', 'market': 'selt', 'board': 'CETS', 'name': 'CNYRUB_1h'},
    'TRYRUB_TOM':   {'engine': 'currency', 'market': 'selt', 'board': 'CETS', 'name': 'TRYRUB_1h'},
    'GBPRUB_TOM':   {'engine': 'currency', 'market': 'selt', 'board': 'CETS', 'name': 'GBPRUB_1h'},
}

START = '2023-01-01'
END = '2026-06-23'


def fetch_candles(engine, market, board, secid, interval=60, delay=0.3):
    """Fetch candles from MOEX ISS with pagination."""
    url = f'{ISS_BASE}/engines/{engine}/markets/{market}/boards/{board}/securities/{secid}/candles.json'
    all_bars = []
    start = START

    while True:
        params = {
            'from': start,
            'till': END,
            'interval': interval,
            'limit': 500,
        }
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            print(f'  Error: {e}')
            break

        candles = data.get('candles', {})
        cols = candles.get('columns', [])
        rows = candles.get('data', [])

        if not rows:
            break

        df_page = pd.DataFrame(rows, columns=cols)
        all_bars.append(df_page)

        if len(rows) < 500:
            break

        last_date = df_page['end'].max()
        start = (pd.to_datetime(last_date) + timedelta(hours=1)).strftime('%Y-%m-%d')
        time.sleep(delay)

    if not all_bars:
        return pd.DataFrame()

    df = pd.concat(all_bars, ignore_index=True)
    df = df.drop_duplicates(subset=['end']).sort_values('end').reset_index(drop=True)

    df['time'] = pd.to_datetime(df['end'])
    df = df.rename(columns={'open': 'open', 'high': 'high', 'low': 'low', 'close': 'close', 'volume': 'volume'})
    df = df[['time', 'open', 'high', 'low', 'close', 'volume']]
    for c in ['open', 'high', 'low', 'close', 'volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['open', 'high', 'low', 'close'])
    df = df.reset_index(drop=True)
    return df


def find_futures_ticker():
    """Find the active futures ticker for each base instrument."""
    url = f'{ISS_BASE}/engines/futures/markets/forts/boards/RCMS/securities.json'
    r = requests.get(url, timeout=30)
    data = r.json()
    securities = data.get('securities', {})
    cols = securities.get('columns', [])
    rows = securities.get('data', [])

    # Find Si, UD, CR, Eu, ED futures
    futures_map = {}
    for row in rows:
        info = dict(zip(cols, row))
        secid = info.get('SECID', '')
        shortname = info.get('SHORTNAME', '')
        asset_code = info.get('ASSETCODE', '')
        if asset_code in ['USD', 'EUR', 'CNY', 'GBP', 'TRY']:
            if secid not in futures_map:
                futures_map[secid] = {
                    'secid': secid,
                    'shortname': shortname,
                    'asset_code': asset_code,
                }
    return futures_map


def main():
    print('=' * 60)
    print('Download MOEX Futures + Currency Data')
    print('=' * 60)

    # Try to find active futures tickers dynamically
    print('\n[Step 1] Find active futures tickers...')
    futures = find_futures_ticker()
    for secid, info in list(futures.items())[:15]:
        print(f'  {secid}: {info["shortname"]} ({info["asset_code"]})')

    # Download each instrument
    print('\n[Step 2] Downloading candles...')
    downloaded = 0
    for secid, cfg in INSTRUMENTS.items():
        out_name = cfg['name']
        out_path = DATA_DIR / f'{out_name}.parquet'
        if out_path.exists():
            print(f'  {cfg["name"]}: already exists, skip')
            continue

        print(f'  {cfg["name"]} ({secid})...', end=' ', flush=True)
        df = fetch_candles(cfg['engine'], cfg['market'], cfg['board'], secid)
        if len(df) < 100:
            print(f'too few rows ({len(df)}), skip')
            continue

        df.to_parquet(out_path, index=False)
        print(f'{len(df)} rows → {out_path.name}')
        downloaded += 1
        time.sleep(0.3)

    print(f'\nDownloaded: {downloaded} new instruments')

    print('\n[Step 3] Summary of all assets:')
    parquet_files = sorted(DATA_DIR.glob('*.parquet'))
    for f in parquet_files:
        try:
            df = pd.read_parquet(f)
            print(f'  {f.stem:25s} {len(df):>6d} rows  {df["time"].min()[:10]} → {df["time"].max()[:10]}')
        except:
            pass
    print(f'\nTotal: {len(parquet_files)} instruments')


if __name__ == '__main__':
    main()
