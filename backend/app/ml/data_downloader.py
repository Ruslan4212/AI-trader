"""
Universal data downloader: collects OHLCV data from Yahoo Finance
(stocks, ETFs, forex, crypto) and saves to parquet for model training.
"""

import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / 'data'

STOCKS = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA',
    'JPM', 'BAC', 'WFC', 'GS', 'V', 'MA',
    'JNJ', 'PFE', 'MRK', 'ABBV', 'UNH',
    'XOM', 'CVX', 'COP', 'SHEL',
    'WMT', 'HD', 'COST', 'MCD', 'SBUX', 'NKE',
    'DIS', 'NFLX', 'CMCSA', 'VZ', 'T',
    'IBM', 'ORCL', 'CSCO', 'ADBE', 'CRM', 'INTC', 'AMD',
    'BA', 'CAT', 'GE', 'MMM', 'HON',
    'PG', 'KO', 'PEP', 'PM', 'MO',
    'AXP', 'C', 'USB', 'PNC',
    'TMO', 'DHR', 'ISRG', 'SYK', 'MDT',
    'LOW', 'TGT', 'TJX', 'ROST',
    'UPS', 'FDX', 'D', 'SO', 'NEE',
    'PLD', 'AMT', 'EQIX', 'SPG',
    'BKNG', 'ABNB', 'UBER', 'LYFT',
    'SNAP', 'PINS', 'SQM', 'ALB',
    'MRNA', 'BIIB', 'GILD', 'REGN', 'VRTX',
    'MU', 'QCOM', 'TXN', 'AVGO', 'NXPI',
]

ETFS = [
    'SPY', 'QQQ', 'DIA', 'IWM', 'VTI', 'VOO',
    'TLT', 'IEF', 'SHY', 'AGG', 'BND',
    'GLD', 'SLV', 'USO', 'UNG', 'XLF', 'XLK', 'XLE',
    'XLV', 'XLI', 'XLU', 'XLB', 'XLRE',
    'EEM', 'VWO', 'EFA', 'VXUS',
    'ARKK', 'ARKW', 'ARKG',
    'IBIT', 'FBTC', 'BITO',
    'HYG', 'JNK', 'LQD',
    'VNQ', 'ICF', 'REET',
    'TQQQ', 'SQQQ', 'SOXL', 'LABU',
]

FOREX = [
    'EURUSD=X', 'GBPUSD=X', 'USDJPY=X', 'USDCAD=X', 'USDCHF=X',
    'AUDUSD=X', 'NZDUSD=X', 'EURJPY=X', 'GBPJPY=X',
    'EURGBP=X', 'EURAUD=X', 'GBPAUD=X',
    'USDMXN=X', 'USDZAR=X', 'USDBRL=X', 'USDSGD=X',
    'USDTRY=X', 'USDRUB=X', 'USDINR=X', 'USDCNY=X',
    'EURCHF=X', 'GBPCHF=X', 'AUDJPY=X',
]

CRYPTO_YAHOO = [
    'BTC-USD', 'ETH-USD', 'BNB-USD', 'SOL-USD', 'XRP-USD',
    'ADA-USD', 'DOGE-USD', 'AVAX-USD', 'DOT-USD', 'MATIC-USD',
    'LINK-USD', 'UNI-USD', 'ATOM-USD', 'LTC-USD', 'BCH-USD',
    'APT-USD', 'ARB-USD', 'OP-USD', 'FIL-USD', 'TRX-USD',
    'ICP-USD', 'NEAR-USD', 'AAVE-USD', 'ALGO-USD', 'AXS-USD',
]

ALL_YAHOO = STOCKS + ETFS + FOREX + CRYPTO_YAHOO


def download_yahoo(tickers: list[str], period='10y') -> dict[str, pd.DataFrame]:
    """Download daily OHLCV from Yahoo Finance. Returns {ticker: df}."""
    import yfinance as yf

    result = {}
    for i in range(0, len(tickers), 30):
        batch = tickers[i:i + 30]
        logger.info(f'Yahoo batch {i//30+1}/{(len(tickers)-1)//30+1}: {batch[0]}..{batch[-1]}')
        try:
            data = yf.download(batch, period=period, interval='1d',
                               group_by='ticker', auto_adjust=True,
                               progress=False, timeout=20)
            for ticker in batch:
                try:
                    df = data.xs(ticker, axis=1, level=0, drop_level=True)
                    df = df.rename(columns={
                        'Open': 'open', 'High': 'high', 'Low': 'low',
                        'Close': 'close', 'Volume': 'volume'
                    }).dropna(subset=['open', 'high', 'low', 'close'])
                    df.index.name = 'time'
                    df = df.reset_index()
                    df['time'] = pd.to_datetime(df['time'])
                    if len(df) >= 50:
                        result[ticker] = df
                except Exception:
                    pass
        except Exception as e:
            logger.warning(f'Batch error: {e}')
    logger.info(f'Yahoo done: {len(result)}/{len(tickers)}')
    return result


def save_parquets(data: dict[str, pd.DataFrame], directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    count = 0
    for name, df in data.items():
        safe = name.replace('-', '_').replace('=', '_').replace('/', '_')
        df.to_parquet(directory / f'{safe}.parquet', index=False)
        count += 1
    logger.info(f'Saved {count} files to {directory}')


def collect_all():
    """Download all Yahoo data and save to parquet."""
    logger.info('=' * 60)
    logger.info(f'Collecting {len(ALL_YAHOO)} Yahoo tickers (max 10y daily)...')
    logger.info('=' * 60)
    data = download_yahoo(ALL_YAHOO, period='10y')
    save_parquets(data, DATA_DIR / 'yahoo')
    logger.info(f'Done. Total: {len(data)} symbols')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    collect_all()
