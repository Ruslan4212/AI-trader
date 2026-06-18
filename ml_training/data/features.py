import numpy as np
import pandas as pd
from typing import List

def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all technical indicators for a single symbol."""
    result = df.copy()
    
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    result["rsi_14"] = 100 - (100 / (1 + rs))
    
    ema_12 = df["close"].ewm(span=12).mean()
    ema_26 = df["close"].ewm(span=26).mean()
    result["macd"] = ema_12 - ema_26
    result["macd_signal"] = result["macd"].ewm(span=9).mean()
    result["macd_hist"] = result["macd"] - result["macd_signal"]
    
    sma_20 = df["close"].rolling(20).mean()
    std_20 = df["close"].rolling(20).std()
    result["bb_upper"] = sma_20 + 2 * std_20
    result["bb_lower"] = sma_20 - 2 * std_20
    result["bb_width"] = (result["bb_upper"] - result["bb_lower"]) / sma_20.replace(0, np.nan)
    result["bb_pct"] = ((df["close"] - result["bb_lower"]) / 
                        (result["bb_upper"] - result["bb_lower"]).replace(0, np.nan))
    
    for period in [9, 20, 50, 200]:
        result[f"ema_{period}"] = df["close"].ewm(span=period).mean()
        result[f"sma_{period}"] = df["close"].rolling(period).mean()
    
    high_low = df["high"] - df["low"]
    high_close = abs(df["high"] - df["close"].shift())
    low_close = abs(df["low"] - df["close"].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    result["atr_14"] = tr.rolling(14).mean()
    
    result["vwap"] = ((df["volume"] * (df["high"] + df["low"] + df["close"]) / 3).cumsum() / 
                      df["volume"].cumsum())
    result["obv"] = (np.sign(df["close"].diff()) * df["volume"]).fillna(0).cumsum()
    
    highest_14 = df["high"].rolling(14).max()
    lowest_14 = df["low"].rolling(14).min()
    result["williams_r"] = -100 * (highest_14 - df["close"]) / (highest_14 - lowest_14).replace(0, np.nan)
    
    for period in [1, 5, 10, 20, 60]:
        result[f"return_{period}"] = df["close"].pct_change(period)
    
    for period in [10, 20, 30]:
        result[f"volatility_{period}"] = df["close"].pct_change().rolling(period).std()
    
    result["volume_ratio"] = df["volume"] / df["volume"].rolling(20).mean().replace(0, np.nan)
    result["dollar_volume"] = df["close"] * df["volume"]
    result["price_position"] = ((df["close"] - df["low"]) / 
                                (df["high"] - df["low"]).replace(0, np.nan))
    
    return result

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute features for all symbols."""
    results = []
    for symbol in df["symbol"].unique():
        sym_df = df[df["symbol"] == symbol].sort_values("time").copy()
        feat_df = compute_technical_indicators(sym_df)
        results.append(feat_df)
    return pd.concat(results, ignore_index=True)

def create_target(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Create target variable: 1 if price goes up, 0 otherwise."""
    df = df.copy()
    df["target"] = (df.groupby("symbol")["close"].shift(-horizon) > df["close"]).astype(int)
    df["target_return"] = df.groupby("symbol")["close"].pct_change(-horizon)
    return df

def get_feature_columns() -> List[str]:
    return [
        "rsi_14", "macd", "macd_signal", "macd_hist",
        "bb_width", "bb_pct", "atr_14", "vwap", "obv", "williams_r",
        "ema_9", "ema_20", "ema_50", "ema_200",
        "sma_20", "sma_50", "sma_200",
        "return_1", "return_5", "return_10", "return_20", "return_60",
        "volatility_10", "volatility_20", "volatility_30",
        "volume_ratio", "dollar_volume", "price_position",
    ]
