import httpx
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, List, Dict
from app.core.config import settings

class MOEXISSClient:
    def __init__(self):
        self.base_url = settings.moex_iss_base_url
        self.client = httpx.AsyncClient(timeout=30.0)

    async def get_history(self, symbol: str, from_date: str, to_date: str, interval: int = 24) -> pd.DataFrame:
        """Get historical OHLCV data from MOEX ISS.
        interval: 24 (daily), 60 (1min), etc."""
        url = f"{self.base_url}/engines/stock/markets/shares/boards/TQBR/securities/{symbol}/candles.json"
        params = {
            "from": from_date,
            "till": to_date,
            "interval": interval,
            "iss.meta": "off",
        }
        try:
            response = await self.client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            if "candles" in data and data["candles"].get("data"):
                columns = [col["name"] for col in data["candles"]["columns"]]
                df = pd.DataFrame(data["candles"]["data"], columns=columns)
                df = df.rename(columns={
                    "open": "open", "high": "high", "low": "low",
                    "close": "close", "volume": "volume",
                    "begin": "time"
                })
                df["time"] = pd.to_datetime(df["time"])
                df["symbol"] = symbol
                return df
        except Exception as e:
            print(f"MOEX ISS API error for {symbol}: {e}")
        return pd.DataFrame()

    async def get_security_info(self, symbol: str) -> dict:
        """Get security info (name, lot size, etc.)"""
        url = f"{self.base_url}/securities/{symbol}.json"
        params = {"iss.meta": "off"}
        try:
            response = await self.client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            result = {}
            if "description" in data:
                for item in data["description"]["data"]:
                    result[item[0]] = item[2]
            return result
        except Exception:
            return {}

    async def close(self):
        await self.client.aclose()
