import asyncio
import json
import logging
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
from app.market_data.binance_client import binance_client, CRYPTO_SYMBOLS
from app.market_data.data_loader import generate_synthetic_ohlcv, fetch_binance_ohlcv, SYMBOLS, BASE_PRICES, interval_to_bybit as interval_to_binance
from app.market_data.moex_client import MOEX_SYMBOLS

logger = logging.getLogger(__name__)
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
    
    # Map frontend intervals to database tables and Binance intervals
    interval_map = {
        "1m": ("ohlcv_1min", "1m"),
        "1min": ("ohlcv_1min", "1m"),
        "5m": ("ohlcv_1min", "5m"),
        "15m": ("ohlcv_1min", "15m"),
        "1h": ("ohlcv_1min", "1h"),
        "60": ("ohlcv_1min", "1h"),
        "60min": ("ohlcv_1min", "1h"),
        "4h": ("ohlcv_1min", "4h"),
        "1d": ("ohlcv_daily", "1d"),
        "1D": ("ohlcv_daily", "1d"),
        "daily": ("ohlcv_daily", "1d"),
    }
    
    if interval in interval_map:
        table, interval_code = interval_map[interval]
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
        # For crypto symbols, fetch real data from Binance
        if symbol in CRYPTO_SYMBOLS:
            binance_interval = interval_to_binance(interval_code)
            df = await fetch_binance_ohlcv(symbol, interval=binance_interval, limit=500)
            if not df.empty:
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
            else:
                # Fallback to synthetic if Binance fails
                days = (to_date_obj - from_date_obj).days
                df = generate_synthetic_ohlcv(symbol, days=max(days, 1), interval=interval_code)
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
        else:
            # For non-crypto symbols, use synthetic data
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

@router.get("/api/v1/market/binance/status")
async def get_binance_status():
    quotes = binance_client.get_all_quotes()
    fallback_active = not binance_client.is_connected

    quotes_data = {}
    for symbol, q in quotes.items():
        quotes_data[symbol] = {
            "last": q.last,
            "bid": q.bid,
            "ask": q.ask,
            "spread": round(q.spread, 6),
            "volume": q.volume,
            "change": q.change,
        }

    return {
        "connected": binance_client.is_connected,
        "symbols": CRYPTO_SYMBOLS,
        "quotes": quotes_data,
        "stats": {
            "connected_since": binance_client.stats.connected_since,
            "last_message_at": binance_client.stats.last_message_at,
            "reconnect_count": binance_client.stats.reconnect_count,
            "messages_received": binance_client.stats.messages_received,
        },
        "fallback_active": fallback_active,
    }


@router.websocket("/ws/market/{symbol}")
async def market_websocket(websocket: WebSocket, symbol: str):
    await manager.connect(websocket, "market")
    try:
        # Send initial data
        await websocket.send_json({
            "type": "connected",
            "data": {"symbol": symbol}
        })
        
        # Keep connection alive
        while True:
            try:
                # Wait for messages with timeout
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                # Handle ping/pong or other messages
                if data == "ping":
                    await websocket.send_json({"type": "pong"})
            except asyncio.TimeoutError:
                # Send keepalive ping
                await websocket.send_json({"type": "ping"})
    except WebSocketDisconnect:
        manager.disconnect(websocket, "market")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket, "market")
