import asyncio
import json
import numpy as np
from datetime import date, datetime, timedelta
from typing import Optional, List
from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text

from app.core.database import get_db
from app.core.redis import get_redis
from app.api.ws_manager import manager
from app.market_data.iss_client import MOEXISSClient
from app.market_data.data_loader import generate_synthetic_ohlcv, SYMBOLS, BASE_PRICES

router = APIRouter(tags=["market"])

@router.get("/api/v1/market/symbols")
async def get_symbols():
    return {
        "symbols": SYMBOLS,
        "count": len(SYMBOLS),
        "base_prices": BASE_PRICES,
    }

@router.get("/api/v1/market/ohlcv/{symbol}")
async def get_ohlcv(
    symbol: str,
    from_date: str = Query(default="2023-01-01", alias="from"),
    to_date: str = Query(default="2026-12-31", alias="to"),
    interval: str = Query(default="1d"),
    db: AsyncSession = Depends(get_db),
):
    symbol = symbol.upper()
    interval = interval.lower().strip()
    if interval in ("1d", "daily"):
        table = "ohlcv_daily"
        interval_code = "1d"
    elif interval in ("60", "60min", "1h", "1hour", "hourly"):
        table = "ohlcv_1min"
        interval_code = "1h"
    elif interval in ("1m", "1min", "minute"):
        table = "ohlcv_1min"
        interval_code = "1min"
    else:
        table = "ohlcv_daily"
        interval_code = "1d"

    try:
        from_date_obj = date.fromisoformat(from_date)
        to_date_obj = date.fromisoformat(to_date)
    except ValueError:
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=400,
            content={"error": "Invalid date format. Use YYYY-MM-DD."},
        )

    result = await db.execute(
        text(f"""
            SELECT time, open, high, low, close, volume
            FROM {table}
            WHERE symbol = :symbol AND time::date >= :from_date AND time::date <= :to_date
            ORDER BY time ASC
        """),
        {"symbol": symbol, "from_date": from_date_obj, "to_date": to_date_obj},
    )
    rows = result.fetchall()

    if rows:
        data = [
            {
                "time": row[0].isoformat() if hasattr(row[0], 'isoformat') else str(row[0]),
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": int(row[5]),
            }
            for row in rows
        ]
    else:
        # Normalize interval for synthetic data
        synth_interval = interval_code
        if interval == "1D" or interval == "daily":
            synth_interval = "1d"
        elif interval == "60" or interval == "1H" or interval == "1h":
            synth_interval = "1h"
        elif interval == "1m" or interval == "1min":
            synth_interval = "1min"
        else:
            synth_interval = "1d"
        
        days = (to_date_obj - from_date_obj).days
        df = generate_synthetic_ohlcv(symbol, days=max(days, 1), interval=synth_interval)
        data = df.to_dict(orient="records")
        for d in data:
            if hasattr(d["time"], 'isoformat'):
                d["time"] = d["time"].isoformat()
            else:
                d["time"] = str(d["time"])
            for k in ["open", "high", "low", "close", "volume"]:
                if hasattr(d[k], 'item'):
                    d[k] = d[k].item()
            d["volume"] = int(d["volume"])

    return {
        "symbol": symbol,
        "interval": interval_code,
        "count": len(data),
        "data": data,
    }

@router.get("/api/v1/market/quote/{symbol}")
async def get_quote(symbol: str):
    symbol = symbol.upper()
    base_price = BASE_PRICES.get(symbol, 100.0)
    last = base_price + np.random.normal(0, base_price * 0.001)
    bid = last * 0.999
    ask = last * 1.001
    return {
        "symbol": symbol,
        "last": round(last, 2),
        "bid": round(bid, 2),
        "ask": round(ask, 2),
        "spread": round(ask - bid, 2),
        "change": round(np.random.normal(0, 0.5), 2),
        "volume": int(np.random.randint(1000, 100000)),
    }

@router.get("/api/v1/market/orderbook/{symbol}")
async def get_orderbook(symbol: str):
    symbol = symbol.upper()
    base_price = BASE_PRICES.get(symbol, 100.0)

    bids = []
    asks = []
    for level in range(10):
        bid_price = base_price * (1 - (level + 1) * 0.001)
        ask_price = base_price * (1 + (level + 1) * 0.001)
        bids.append({
            "price": round(bid_price, 2),
            "volume": int(np.random.randint(100, 10000)),
            "level": level + 1,
        })
        asks.append({
            "price": round(ask_price, 2),
            "volume": int(np.random.randint(100, 10000)),
            "level": level + 1,
        })

    return {
        "symbol": symbol,
        "timestamp": datetime.utcnow().isoformat(),
        "bids": bids,
        "asks": asks,
    }

@router.websocket("/ws/market/{symbol}")
async def market_websocket(websocket: WebSocket, symbol: str):
    await manager.connect(websocket, "market")
    try:
        while True:
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket, "market")
    except Exception:
        manager.disconnect(websocket, "market")
