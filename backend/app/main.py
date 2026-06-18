import asyncio
import json
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.database import init_db, close_db, async_session_factory
from app.core.redis import get_redis, close_redis
from app.api.ws_manager import manager
from app.api import market_data, trading, portfolio, ai_models, reports
from app.trading.engine import get_engine
from app.ml.ensemble import predictor
from app.portfolio.portfolio import PortfolioEngine
from app.trading.strategy_service import strategy_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting AI Quant Trading Platform...")
    await init_db()
    await get_redis()
    asyncio.create_task(market_simulator())
    yield
    await close_db()
    await close_redis()
    logger.info("Shutting down...")

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(market_data.router)
app.include_router(trading.router)
app.include_router(portfolio.router)
app.include_router(ai_models.router)
app.include_router(reports.router)

@app.get("/api/v1/health")
async def health_check():
    return {"status": "ok", "service": settings.app_name}

@app.get("/api/v1/strategy/status")
async def get_strategy_status():
    status = strategy_service.get_strategy_status()
    status["signals"] = strategy_service.get_all_signals()
    return status

@app.get("/api/v1/strategy/signal/{symbol}")
async def get_strategy_signal(symbol: str):
    return strategy_service.get_signal(symbol.upper())

async def market_simulator():
    import numpy as np
    from datetime import datetime

    prices = {
        "SBER": 300.0, "GAZP": 170.0, "LKOH": 7000.0, "YNDX": 2500.0,
        "ROSN": 560.0, "TATN": 670.0, "NVTK": 1500.0, "MGNT": 6500.0,
        "MOEX": 220.0,
    }

    tick_counter = 0

    # Seed strategy with initial prices so signals are available immediately
    logger.info("Seeding strategy with initial price history...")
    for _ in range(60):  # Seed 60 candles
        for symbol in prices:
            prices[symbol] *= (1 + np.random.normal(0, 0.005))
            strategy_service.update_prices(symbol, prices[symbol])
    logger.info("Strategy seeded with 60 candles per symbol")

    while True:
        try:
            await asyncio.sleep(1)
            tick_counter += 1

            for symbol in prices:
                change = np.random.normal(0, prices[symbol] * 0.0005)
                prices[symbol] = max(prices[symbol] + change, prices[symbol] * 0.95)

            # Every 10 ticks = 1 candle update for strategy
            if tick_counter % 10 == 0:
                for symbol in prices:
                    strategy_service.update_prices(symbol, prices[symbol])

            # Quotes every second
            market_data_msg = {
                "type": "quote",
                "data": {
                    symbol: {
                        "symbol": symbol,
                        "last": round(price, 2),
                        "bid": round(price * 0.999, 2),
                        "ask": round(price * 1.001, 2),
                        "spread": round(price * 0.002, 2),
                        "change": round(np.random.normal(0, 0.5), 2),
                        "volume": int(np.random.randint(1000, 100000)),
                    }
                    for symbol, price in prices.items()
                },
            }
            await manager.broadcast("market", market_data_msg)

            # AI signals every 5 ticks (after warmup)
            if tick_counter % 5 == 0 and len(strategy_service.historical_data.get("SBER", [])) >= 50:
                signals = strategy_service.get_all_signals()
                for symbol, signal in signals.items():
                    if signal["signal"] != "WAIT":
                        await manager.broadcast("ai_signal", {
                            "type": "ai_signal",
                            "data": signal,
                        })

            # Strategy status every 10 ticks
            if tick_counter % 10 == 0:
                s = strategy_service.get_strategy_status()
                await manager.broadcast("market", {
                    "type": "strategy_status",
                    "data": {
                        "status": s["status"],
                        "status_message": s["status_message"],
                        "symbols_tracked": s["symbols_tracked"],
                        "symbols_with_signals": s["symbols_with_signals"],
                        "last_update": s["last_update"],
                        "strategy": s["strategy"],
                    }
                })

        except Exception as e:
            logger.error(f"Market simulator error: {e}")
            await asyncio.sleep(5)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=True,
    )
