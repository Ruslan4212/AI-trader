"""
MOEX ISS API client for production SMC feed.
Loads historical 1h parquet data and polls ISS for new candles.
"""

import logging
import urllib.request
import urllib.parse
import json
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# MOEX stocks actively traded by baseline v1 SMC model.
# FX/futures excluded per baseline v1 README (unprofitable after costs).
MOEX_SYMBOLS = [
    'APTK', 'DZRD', 'GTRK', 'JNOS', 'JNOSP',
    'MFGS', 'MFGSP', 'MGTS', 'MISBP', 'PRFN',
    'RBCM', 'RNFT', 'ROLO', 'RTSB', 'RTSBP',
    'RUAL', 'SARE', 'SAREP', 'SOFL', 'SVETP',
    'TASB', 'TASBP', 'TGKB', 'TGKBP', 'TGKN',
    'TORS', 'VGSB', 'VGSBP', 'VJGZP',
]

DATA_DIR = Path('/app/data/moex')
ISS_BASE = 'https://iss.moex.com/iss'


def _parse_iss_time(s: str) -> datetime:
    # ISS format: '2026-06-24 10:00:00'
    return pd.to_datetime(s)


def fetch_iss_candles(symbol: str, from_dt: datetime, till_dt: datetime, interval: int = 60) -> pd.DataFrame:
    """Fetch candles from MOEX ISS API. interval: 1, 10, 60, etc."""
    from_str = from_dt.strftime('%Y-%m-%d')
    till_str = till_dt.strftime('%Y-%m-%d')
    url = (
        f'{ISS_BASE}/engines/stock/markets/shares/securities/{symbol}/candles.json'
        f'?from={from_str}&till={till_str}&interval={interval}&iss.meta=off'
    )
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.loads(response.read().decode())
    except Exception as e:
        logger.error(f'Failed to fetch ISS candles for {symbol}: {e}')
        return pd.DataFrame()

    if not data or 'candles' not in data or not data['candles']['data']:
        return pd.DataFrame()

    columns = data['candles']['columns']
    rows = data['candles']['data']
    df = pd.DataFrame(rows, columns=columns)
    df['begin'] = pd.to_datetime(df['begin'])
    df = df.rename(columns={
        'begin': 'time',
        'open': 'open',
        'high': 'high',
        'low': 'low',
        'close': 'close',
        'volume': 'volume',
    })
    numeric_cols = ['open', 'high', 'low', 'close', 'volume']
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.sort_values('time').reset_index(drop=True)
    return df


class MOEXFeed:
    """Feed MOEX 1h candles to SMC service."""

    def __init__(self, smc_service, quotes_dict: Optional[Dict[str, dict]] = None):
        self.smc_service = smc_service
        self.quotes_dict = quotes_dict
        self.last_bar_time: Dict[str, datetime] = {}

    def load_historical(self, symbol: str, max_bars: int = 500) -> Optional[pd.DataFrame]:
        """Load existing 1h parquet for symbol, feed to SMC for warmup."""
        path = DATA_DIR / f'{symbol}.parquet'
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
            df['time'] = pd.to_datetime(df['time'])
            df = df.sort_values('time').reset_index(drop=True)
            if len(df) > max_bars:
                df = df.iloc[-max_bars:].reset_index(drop=True)
            return df
        except Exception as e:
            logger.error(f'Failed to load historical {symbol}: {e}')
            return None

    def feed_df_to_smc(self, symbol: str, df: pd.DataFrame):
        """Feed all rows of a DataFrame to SMC service and update quote."""
        if df.empty:
            return
        count = 0
        last_close = None
        for _, row in df.iterrows():
            t = row['time']
            if pd.isna(t):
                continue
            last_close = float(row['close'])
            # Make timezone-aware UTC
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            else:
                t = t.astimezone(timezone.utc)
            self.smc_service.update_1h_bar(
                symbol=symbol,
                time=t,
                open_=float(row['open']),
                high=float(row['high']),
                low=float(row['low']),
                close=last_close,
                volume=float(row['volume']) if not pd.isna(row.get('volume')) else 0.0,
            )
            count += 1
            self.last_bar_time[symbol] = t
        if count > 0:
            logger.info(f'Fed {count} historical bars for {symbol} to SMC')
        if last_close is not None and self.quotes_dict is not None:
            self.quotes_dict[symbol] = {
                'symbol': symbol,
                'last': round(last_close, 4),
                'bid': round(last_close * 0.999, 4),
                'ask': round(last_close * 1.001, 4),
                'spread': round(last_close * 0.002, 4),
                'change': 0.0,
                'volume': 0,
            }

    def warmup_all(self):
        """Load historical parquet for all MOEX symbols and feed to SMC."""
        logger.info(f'Starting MOEX warmup for {len(MOEX_SYMBOLS)} symbols')
        for sym in MOEX_SYMBOLS:
            df = self.load_historical(sym)
            if df is not None and not df.empty:
                self.feed_df_to_smc(sym, df)
            else:
                logger.warning(f'No historical data for {sym}')
        logger.info('MOEX warmup complete')

    def poll_symbol(self, symbol: str):
        """Poll ISS for new 1h candles since last known bar."""
        last = self.last_bar_time.get(symbol)
        if last is None:
            # No warmup — fetch last 5 days
            from_dt = datetime.now(timezone.utc) - timedelta(days=5)
        else:
            from_dt = last - timedelta(hours=1)
        till_dt = datetime.now(timezone.utc) + timedelta(days=1)

        df = fetch_iss_candles(symbol, from_dt, till_dt, interval=60)
        if df.empty:
            return

        # Filter only bars newer than last known
        if last is not None:
            df = df[df['time'] > last]
        if df.empty:
            return

        self.feed_df_to_smc(symbol, df)
        logger.info(f'MOEX update for {symbol}: {len(df)} new bars')

    def poll_all(self):
        """Poll all MOEX symbols."""
        for sym in MOEX_SYMBOLS:
            try:
                self.poll_symbol(sym)
            except Exception as e:
                logger.error(f'Error polling {sym}: {e}')


def fetch_iss_last_prices(symbols: List[str]) -> Dict[str, float]:
    """Fetch current last prices for a list of MOEX symbols from main TQBR board."""
    if not symbols:
        return {}
    sym_str = ','.join(symbols)
    url = f'{ISS_BASE}/engines/stock/markets/shares/boards/TQBR/securities.json?securities={sym_str}&iss.meta=off'
    prices = {}
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.loads(response.read().decode())
    except Exception as e:
        logger.error(f'Failed to fetch ISS last prices: {e}')
        return prices

    if not data or 'marketdata' not in data or not data['marketdata']['data']:
        return prices

    columns = data['marketdata']['columns']
    rows = data['marketdata']['data']
    if 'LAST' not in columns:
        return prices
    last_idx = columns.index('LAST')
    sec_idx = columns.index('SECID') if 'SECID' in columns else None
    for row in rows:
        if sec_idx is None:
            continue
        symbol = row[sec_idx]
        last = row[last_idx]
        if last is not None and pd.notna(last) and float(last) > 0:
            prices[symbol] = float(last)
    return prices


def build_moex_feed(smc_service, quotes_dict: Optional[Dict[str, dict]] = None) -> MOEXFeed:
    feed = MOEXFeed(smc_service, quotes_dict=quotes_dict)
    feed.warmup_all()
    return feed
