import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, List, Tuple
import pickle
import yaml
import requests

BASE_PRICES = {
    "SBER": 300.0, "GAZP": 170.0, "LKOH": 7000.0, "YNDX": 2500.0,
    "ROSN": 560.0, "TATN": 670.0, "NVTK": 1500.0, "MGNT": 6500.0,
    "MOEX": 220.0, "VTBR": 0.025,
}

with open("configs/train_config.yaml", "r") as f:
    CONFIG = yaml.safe_load(f)

def generate_synthetic_data(
    symbols: List[str] = None,
    start_date: str = "2023-01-01",
    end_date: str = "2026-12-31",
) -> pd.DataFrame:
    """Generate synthetic OHLCV data with realistic properties."""
    if symbols is None:
        symbols = CONFIG["data"]["symbols"]
    
    all_dfs = []
    for symbol in symbols:
        base_price = BASE_PRICES.get(symbol, 100.0)
        np.random.seed(hash(symbol) % (2**31))
        
        dates = pd.date_range(start=start_date, end=end_date, freq="D")
        dates = dates[dates.dayofweek < 5]
        n = len(dates)
        
        # Random walk with momentum and mean reversion
        returns = np.zeros(n)
        momentum = 0
        for i in range(1, n):
            momentum = 0.95 * momentum + 0.05 * returns[i-1] if i > 1 else 0
            vol = 0.02 + 0.5 * abs(returns[i-1]) if i > 1 else 0.02
            trend = -0.001 * (np.log(base_price * np.exp(np.sum(returns[:i]))) - np.log(base_price)) / 20
            returns[i] = momentum * 0.1 + trend + np.random.normal(0.0005, vol)
        
        price = base_price * np.exp(np.cumsum(returns))
        
        df = pd.DataFrame({
            "time": dates,
            "symbol": symbol,
            "open": price * (1 + np.random.normal(0, 0.002, n)),
            "high": price * (1 + np.abs(np.random.normal(0, 0.008, n))),
            "low": price * (1 - np.abs(np.random.normal(0, 0.008, n))),
            "close": price,
            "volume": np.random.lognormal(12, 1, n).astype(int),
        })
        all_dfs.append(df)
    
    return pd.concat(all_dfs, ignore_index=True)

def fetch_moex_iss(symbol: str, from_date: str, to_date: str, interval: int = 24) -> pd.DataFrame:
    """Fetch data from MOEX ISS API."""
    url = f"https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/{symbol}/candles.json"
    params = {"from": from_date, "till": to_date, "interval": interval, "iss.meta": "off"}
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if "candles" in data and data["candles"].get("data"):
            columns = [col["name"] for col in data["candles"]["columns"]]
            df = pd.DataFrame(data["candles"]["data"], columns=columns)
            df = df.rename(columns={"open": "open", "high": "high", "low": "low",
                                     "close": "close", "volume": "volume", "begin": "time"})
            df["time"] = pd.to_datetime(df["time"])
            df["symbol"] = symbol
            return df
    except Exception as e:
        print(f"MOEX ISS error for {symbol}: {e}")
    return pd.DataFrame()

def load_data(use_synthetic: bool = True) -> pd.DataFrame:
    """Load all training data. Falls back to synthetic if ISS fails."""
    if not use_synthetic:
        dfs = []
        for symbol in CONFIG["data"]["symbols"]:
            df = fetch_moex_iss(symbol, CONFIG["data"]["train_start"], CONFIG["data"]["train_end"], 24)
            if not df.empty:
                dfs.append(df)
            else:
                print(f"Falling back to synthetic for {symbol}")
                df = generate_synthetic_data([symbol], CONFIG["data"]["train_start"], CONFIG["data"]["train_end"])
                dfs.append(df)
        return pd.concat(dfs, ignore_index=True) if dfs else generate_synthetic_data()
    return generate_synthetic_data()

def train_val_split(df: pd.DataFrame, val_split: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into train and validation sets by time."""
    df = df.sort_values("time")
    split_idx = int(len(df) * (1 - val_split))
    cut_date = df.iloc[split_idx]["time"]
    train = df[df["time"] < cut_date].copy()
    val = df[df["time"] >= cut_date].copy()
    return train, val
