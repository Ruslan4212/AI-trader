import asyncio
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy import text
from app.core.database import async_session_factory
from app.market_data.iss_client import MOEXISSClient
import httpx

SYMBOLS = [
    "ADAUSDT", "APTUSDT", "ARBUSDT", "ATOMUSDT", "AVAXUSDT",
    "BNBUSDT", "BTCUSDT", "DOGEUSDT", "DOTUSDT", "ETHUSDT",
    "FILUSDT", "ICPUSDT", "LINKUSDT", "LTCUSDT", "MATICUSDT",
    "OPUSDT", "SOLUSDT", "TRXUSDT", "UNIUSDT", "XRPUSDT",
]

BASE_PRICES = {
    "ADAUSDT": 0.45, "APTUSDT": 9.0, "ARBUSDT": 1.2, "ATOMUSDT": 8.0, "AVAXUSDT": 35.0,
    "BNBUSDT": 610.0, "BTCUSDT": 67000.0, "DOGEUSDT": 0.15, "DOTUSDT": 7.0, "ETHUSDT": 3500.0,
    "FILUSDT": 6.0, "ICPUSDT": 12.0, "LINKUSDT": 16.0, "LTCUSDT": 85.0, "MATICUSDT": 0.70,
    "OPUSDT": 3.0, "SOLUSDT": 170.0, "TRXUSDT": 0.12, "UNIUSDT": 10.0, "XRPUSDT": 0.55,
}

BYBIT_API = "https://api.bybit.com/v5"

def interval_to_bybit(interval: str) -> str:
    """Convert our interval format to Bybit kline interval."""
    mapping = {
        "1d": "D",
        "1h": "60",
        "1min": "1",
        "5m": "5",
        "15m": "15",
        "4h": "240",
    }
    return mapping.get(interval, "D")

interval_to_binance = interval_to_bybit

async def fetch_binance_ohlcv(symbol: str, interval: str = "1d", limit: int = 500) -> pd.DataFrame:
    """Fetch real OHLCV data from Bybit API."""
    bybit_interval = interval_to_bybit(interval)
    url = f"{BYBIT_API}/market/kline"
    params = {
        "category": "spot",
        "symbol": symbol.upper(),
        "interval": bybit_interval,
        "limit": min(limit, 1000),
    }
    
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
        
        result = data.get("result", {})
        klines = result.get("list", [])
        if not klines:
            return pd.DataFrame()
        
        rows = []
        for k in klines:
            rows.append({
                "time": datetime.fromtimestamp(int(k[0]) / 1000),
                "symbol": symbol,
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
            })
        
        df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
        return df
    except Exception as e:
        print(f"Error fetching Bybit data for {symbol}: {e}")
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
