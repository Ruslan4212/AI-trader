import asyncio
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy import text
from app.core.database import async_session_factory
from app.market_data.iss_client import MOEXISSClient

SYMBOLS = ["SBER", "GAZP", "LKOH", "YNDX", "ROSN", "TATN", "NVTK", "MGNT", "MOEX", "VTBR"]

BASE_PRICES = {
    "SBER": 300.0, "GAZP": 170.0, "LKOH": 7000.0, "YNDX": 2500.0,
    "ROSN": 560.0, "TATN": 670.0, "NVTK": 1500.0, "MGNT": 6500.0,
    "MOEX": 220.0, "VTBR": 0.025,
}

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
    
    df = pd.DataFrame({
        "time": times[:n_points],
        "symbol": symbol,
        "open": price * (1 + np.random.normal(0, 0.001, n_points)),
        "high": price * (1 + np.abs(np.random.normal(0, 0.005, n_points))),
        "low": price * (1 - np.abs(np.random.normal(0, 0.005, n_points))),
        "close": price,
        "volume": np.random.randint(100000, 5000000, n_points).astype(np.int64),
    })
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
