import asyncio
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy import text
from app.core.database import async_session_factory
from app.market_data.iss_client import MOEXISSClient
import httpx

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"]

BASE_PRICES = {
    "BTCUSDT": 67000.0,
    "ETHUSDT": 3500.0,
    "SOLUSDT": 170.0,
    "BNBUSDT": 600.0,
    "XRPUSDT": 0.55,
    "DOGEUSDT": 0.15,
}

BINANCE_API = "https://api.binance.com/api/v3"

def interval_to_binance(interval: str) -> str:
    """Convert our interval format to Binance kline interval."""
    mapping = {
        "1d": "1d",
        "1h": "1h",
        "1min": "1m",
        "5m": "5m",
        "15m": "15m",
        "4h": "4h",
    }
    return mapping.get(interval, "1d")

async def fetch_binance_ohlcv(symbol: str, interval: str = "1d", limit: int = 500) -> pd.DataFrame:
    """Fetch real OHLCV data from Binance API."""
    binance_interval = interval_to_binance(interval)
    url = f"{BINANCE_API}/klines"
    params = {
        "symbol": symbol.upper(),
        "interval": binance_interval,
        "limit": limit,
    }
    
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
        
        if not data:
            return pd.DataFrame()
        
        df = pd.DataFrame(data, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore"
        ])
        
        df["time"] = pd.to_datetime(df["open_time"], unit="ms")
        df["symbol"] = symbol
        df = df[["time", "symbol", "open", "high", "low", "close", "volume"]].copy()
        
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        
        return df
    except Exception as e:
        print(f"Error fetching Binance data for {symbol}: {e}")
        return pd.DataFrame()

def generate_synthetic_ohlcv(symbol: str, days: int = 365, interval: str = "1d") -> pd.DataFrame:
    """Generate synthetic OHLCV data mimicking real MOEX stocks."""
    np.random.seed(hash(symbol) % (2**31))
    base_price = BASE_PRICES.get(symbol, 100.0)
    n_points = days if interval == "1d" else days * 60 * 8
    times = pd.date_range(
        start=datetime(2023, 1, 1),
        periods=n_points,
        freq="D" if interval == "1d" else "min"
    )
    if interval in ("1min", "1h"):
        times = times[(times.hour >= 10) & (times.hour < 19)]
        times = times[times.dayofweek < 5]
        n_points = len(times)

    returns = np.random.normal(0.0001, 0.02, n_points)
    price = base_price * np.exp(np.cumsum(returns))
    
    # Generate realistic OHLC: open and close should differ significantly
    daily_volatility = np.abs(np.random.normal(0, 0.015, n_points))
    open_offset = np.random.normal(0, 0.008, n_points)
    close_offset = np.random.normal(0, 0.008, n_points)
    
    df = pd.DataFrame({
        "time": times[:n_points],
        "symbol": symbol,
        "open": price * (1 + open_offset),
        "high": price * (1 + daily_volatility),
        "low": price * (1 - daily_volatility),
        "close": price * (1 + close_offset),
        "volume": np.random.randint(100000, 5000000, n_points).astype(np.int64),
    })
    
    # Ensure high >= max(open, close) and low <= min(open, close)
    df["high"] = df[["open", "close", "high"]].max(axis=1)
    df["low"] = df[["open", "close", "low"]].min(axis=1)
    
    return df

async def load_market_data():
    """Load data from MOEX ISS or generate synthetic data."""
    client = MOEXISSClient()
    async with async_session_factory() as session:
        for symbol in SYMBOLS:
            df = await client.get_history(symbol, "2023-01-01", "2026-12-31")
            if df.empty:
                print(f"Using synthetic data for {symbol}")
                df = generate_synthetic_ohlcv(symbol, days=4*365, interval="1d")
            
            for _, row in df.iterrows():
                await session.execute(
                    text("""
                        INSERT INTO ohlcv_daily (time, symbol, open, high, low, close, volume)
                        VALUES (:time, :symbol, :open, :high, :low, :close, :volume)
                        ON CONFLICT (time, symbol) DO NOTHING
                    """),
                    {
                        "time": row["time"],
                        "symbol": row["symbol"],
                        "open": float(row["open"]),
                        "high": float(row["high"]),
                        "low": float(row["low"]),
                        "close": float(row["close"]),
                        "volume": int(row["volume"]),
                    }
                )
            await session.commit()
            print(f"Loaded {len(df)} rows for {symbol}")
    await client.close()
