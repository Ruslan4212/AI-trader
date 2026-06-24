import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Dict
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.core.config import settings
from app.core.database import init_db, close_db, async_session_factory
from app.core.redis import get_redis, close_redis
from app.api.ws_manager import manager
from app.api import market_data, trading, portfolio, ai_models, reports, ml_trading
from app.trading.engine import get_engine
from app.ml.ensemble import predictor
from app.portfolio.portfolio import PortfolioEngine
from app.trading.strategy_service import strategy_service
from app.market_data.binance_client import binance_client, candle_manager, CRYPTO_SYMBOLS, BinanceKline
from app.market_data.moex_client import build_moex_feed, MOEX_SYMBOLS
from app.ml.ml_trading_service import ml_trading_service
from app.ml.production_strategy import strategy as universal_strategy
from app.ml.smc_instance import smc_service
from app.ml.smc_paper_trader import get_smc_trader
from app.ml.train_smc_poi import run_retrain

# ─── Daily retrain state ───────────────────────────────────────────
_retrain_lock = asyncio.Lock()
_last_retrain_time: datetime | None = None
_last_retrain_result: dict = {}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_last_ticker_broadcast: Dict[str, float] = {}
TICKER_THROTTLE_MS = 250
_ticker_count = 0

_moex_feed = None
_moex_quotes: Dict[str, dict] = {}


async def handle_ticker_update(ticker_data: dict):
    """Handle miniTicker updates and broadcast candle_tick events."""
    global _ticker_count
    try:
        symbol = ticker_data["symbol"]
        price = ticker_data["price"]
        volume_24h = ticker_data["volume_24h"]
        event_time = ticker_data["event_time"]

        _ticker_count += 1
        if _ticker_count <= 5:
            logger.info(f"Ticker update #{_ticker_count}: {symbol} @ {price:.2f}")

        now = asyncio.get_event_loop().time() * 1000
        last = _last_ticker_broadcast.get(symbol, 0)
        if now - last < TICKER_THROTTLE_MS:
            return
        _last_ticker_broadcast[symbol] = now

        candles = candle_manager.update(symbol, price, volume_24h, event_time)

        for interval, candle in candles.items():
            await manager.broadcast("market", {
                "type": "candle_tick",
                "data": candle,
            })
    except Exception as e:
        logger.error(f"Error handling ticker update: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting AI Quant Trading Platform...")
    await init_db()
    await get_redis()
    
    # Register kline callback
    binance_client.on_kline(handle_kline_update)
    
    # Register ticker callback for real-time candle updates
    binance_client.on_ticker(handle_ticker_update)
    
    await binance_client.start()
    # SMC POI v5 is the primary strategy; disable legacy ML auto-trading
    ml_trading_service.auto_trade_enabled = False
    asyncio.create_task(market_simulator())
    asyncio.create_task(universal_strategy_loop())
    asyncio.create_task(smc_strategy_loop())
    asyncio.create_task(moex_feed_loop())
    # Daily retrain enabled for SMC POI v5
    asyncio.create_task(daily_retrain_loop())
    yield
    await binance_client.stop()
    await close_db()
    await close_redis()
    logger.info("Shutting down...")


async def handle_kline_update(kline: BinanceKline):
    """Handle real-time kline updates from Binance."""
    try:
        candle_manager.seed_from_kline(kline.symbol, kline.interval, kline)

        # Feed 5-min closed klines to the universal strategy
        if kline.interval == '5m' and kline.is_closed:
            sym = kline.symbol.lower()
            if sym in universal_strategy.symbols_to_track:
                universal_strategy.update_kline(
                    symbol=sym,
                    time=datetime.fromtimestamp(kline.open_time / 1000, tz=timezone.utc),
                    open_=kline.open,
                    high=kline.high,
                    low=kline.low,
                    close=kline.close,
                    volume=kline.volume,
                )
                # Every 3 klines (15 min), resample and predict
                bars = list(universal_strategy.feature_engine.bars.get(sym, []))
                if len(bars) % 3 == 0:
                    universal_strategy.resample_to_15min()

            # Feed 5m closed klines to SMC (resampled to 1h internally)
            smc_service.update_kline(
                symbol=sym.upper(),
                time=datetime.fromtimestamp(kline.open_time / 1000, tz=timezone.utc),
                open_=kline.open,
                high=kline.high,
                low=kline.low,
                close=kline.close,
                volume=kline.volume,
            )
        
        candle_data = {
            "time": kline.open_time,
            "open": kline.open,
            "high": kline.high,
            "low": kline.low,
            "close": kline.close,
            "volume": kline.volume,
            "is_closed": kline.is_closed,
        }
        
        # Log first few updates for debugging
        if not hasattr(handle_kline_update, 'count'):
            handle_kline_update.count = 0
        handle_kline_update.count += 1
        
        if handle_kline_update.count <= 5:
            logger.info(f"Kline update #{handle_kline_update.count}: {kline.symbol} {kline.interval} - O:{kline.open:.2f} H:{kline.high:.2f} L:{kline.low:.2f} C:{kline.close:.2f}")
        
        await manager.broadcast("market", {
            "type": "kline_update",
            "data": {
                "symbol": kline.symbol,
                "interval": kline.interval,
                "candle": candle_data,
            }
        })
    except Exception as e:
        logger.error(f"Error handling kline update: {e}")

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
app.include_router(ml_trading.router)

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
        "BTCUSDT": 67000.0, "ETHUSDT": 3500.0, "SOLUSDT": 170.0,
        "BNBUSDT": 600.0, "XRPUSDT": 0.55, "DOGEUSDT": 0.15,
    }

    tick_counter = 0

    logger.info("Waiting for Binance WebSocket to connect...")
    await asyncio.sleep(3)

    for symbol in CRYPTO_SYMBOLS:
        quote = binance_client.get_quote(symbol)
        if quote:
            prices[symbol] = quote.last
            logger.info(f"Using Binance price for {symbol}: {quote.last}")

    logger.info("Seeding strategy with initial price history...")
    for _ in range(60):
        for symbol in prices:
            prices[symbol] *= (1 + np.random.normal(0, 0.005))
            strategy_service.update_prices(symbol, prices[symbol])
    logger.info("Strategy seeded with 60 candles per symbol")

    while True:
        try:
            await asyncio.sleep(1)
            tick_counter += 1

            for symbol in prices:
                if binance_client.is_connected:
                    quote = binance_client.get_quote(symbol)
                    if quote:
                        prices[symbol] = quote.last
                        ml_trading_service.update_price(symbol, quote.last, quote.volume)
                        continue
                change = np.random.normal(0, prices[symbol] * 0.0005)
                prices[symbol] = max(prices[symbol] + change, prices[symbol] * 0.95)
                ml_trading_service.update_price(symbol, prices[symbol])

            if tick_counter % 10 == 0:
                for symbol in prices:
                    strategy_service.update_prices(symbol, prices[symbol])

            quotes_dict = {}
            for symbol, price in prices.items():
                if binance_client.is_connected:
                    quote = binance_client.get_quote(symbol)
                    if quote:
                        quotes_dict[symbol] = {
                            "symbol": symbol,
                            "last": round(quote.last, 2),
                            "bid": round(quote.bid, 2),
                            "ask": round(quote.ask, 2),
                            "spread": round(quote.spread, 6),
                            "change": round(quote.change, 4),
                            "volume": round(quote.volume, 2),
                        }
                        continue
                quotes_dict[symbol] = {
                    "symbol": symbol,
                    "last": round(price, 2),
                    "bid": round(price * 0.999, 2),
                    "ask": round(price * 1.001, 2),
                    "spread": round(price * 0.002, 2),
                    "change": round(np.random.normal(0, 0.5), 2),
                    "volume": int(np.random.randint(1000, 100000)),
                }

            # Merge MOEX quotes
            quotes_dict.update(_moex_quotes)

            # Update SMC paper trader with latest prices (both crypto and MOEX)
            trader = get_smc_trader()
            all_prices = {s: q.get('last', 0) for s, q in quotes_dict.items()}
            trader.update_prices(all_prices)

            market_data_msg = {
                "type": "quote",
                "data": quotes_dict,
            }
            await manager.broadcast("market", market_data_msg)

            eng = await get_engine()
            if binance_client.is_connected:
                await eng.update_positions(prices)
            if tick_counter % 5 == 0:
                # Merge legacy engine positions with SMC paper positions
                legacy_positions = [
                    {"symbol": p.symbol, "quantity": p.quantity, "avg_entry": p.avg_entry,
                     "current_price": p.current_price, "pnl": round(p.quantity * (p.current_price - p.avg_entry), 2),
                     "stop_loss": p.stop_loss, "take_profit": p.take_profit}
                    for p in eng.positions.values()
                ]
                smc_state = trader.get_state()
                smc_positions = [
                    {"symbol": p["symbol"], "quantity": p["quantity"], "avg_entry": p["avg_entry"],
                     "current_price": p["current_price"], "pnl": p["pnl"],
                     "stop_loss": p["stop_loss"], "take_profit": p["take_profit"],
                     "side": p["side"], "pnl_pct": p["pnl_pct"]}
                    for p in smc_state["positions"]
                ]
                portfolio_state = {
                    "total_equity": round(eng.equity + smc_state["equity"] - trader.initial_capital, 2),
                    "cash_balance": round(eng.cash + smc_state["cash"] - trader.initial_capital, 2),
                    "open_pnl": round(sum(p["pnl"] for p in smc_positions) + sum(p["pnl"] for p in legacy_positions), 2),
                    "initial_capital": 20000.0,
                    "positions": smc_positions + legacy_positions,
                    "smc_state": smc_state,
                }
                await manager.broadcast("market", {
                    "type": "portfolio_update",
                    "data": portfolio_state,
                })

            if tick_counter % 5 == 0:
                for symbol in prices:
                    ml_signal = ml_trading_service.get_trading_signal(symbol)
                    if ml_signal["signal"] != "WAIT" and ml_signal["confidence"] >= 50:
                        await manager.broadcast("ml_signal", {
                            "type": "ml_signal",
                            "data": ml_signal,
                        })

                        # Auto-execute ML signals if enabled
                        if ml_signal.get("auto_trade_ready", False):
                            eng = await get_engine()
                            current_price = prices.get(symbol, 0)
                            if current_price > 0:
                                result = await eng.execute_ml_signal(ml_signal, current_price)
                                if result.get("success"):
                                    async with async_session_factory() as db:
                                        pnl = result.get("pnl")
                                        await db.execute(
                                            text("""
                                                INSERT INTO trades (id, symbol, side, order_type, quantity, price, commission, slippage, pnl, status, opened_at)
                                                VALUES (:id, :symbol, :side, :order_type, :quantity, :price, :commission, :slippage, :pnl, 'open', :opened_at)
                                            """),
                                            {
                                                "id": result["trade_id"],
                                                "symbol": symbol,
                                                "side": ml_signal["signal"].lower(),
                                                "order_type": "market",
                                                "quantity": result["quantity"],
                                                "price": result["execution_price"],
                                                "commission": result.get("commission", 0),
                                                "slippage": result.get("slippage", 0),
                                                "pnl": pnl,
                                                "opened_at": datetime.utcnow(),
                                            }
                                        )
                                        await db.commit()
                                    await manager.broadcast("market", {
                                        "type": "order_update",
                                        "data": {
                                            "id": result["trade_id"],
                                            "symbol": symbol,
                                            "side": ml_signal["signal"].lower(),
                                            "quantity": result["quantity"],
                                            "price": result["execution_price"],
                                            "status": "filled",
                                        }
                                    })
                                    pos_value = sum(p.quantity * p.current_price for p in eng.positions.values())
                                    open_pnl = sum(p.quantity * (p.current_price - p.avg_entry) for p in eng.positions.values())
                                    await manager.broadcast("market", {
                                        "type": "ml_trade",
                                        "data": {
                                            "symbol": symbol,
                                            "side": ml_signal["signal"].lower(),
                                            "price": result.get("execution_price", current_price),
                                            "quantity": result.get("quantity", 0),
                                            "confidence": ml_signal["confidence"],
                                        }
                                    })
                                    await manager.broadcast("market", {
                                        "type": "portfolio_update",
                                        "data": {
                                            "total_equity": round(eng.cash + pos_value, 2),
                                            "cash_balance": round(eng.cash, 2),
                                            "open_pnl": round(open_pnl, 2),
                                            "initial_capital": 20000.0,
                                            "positions": [
                                                {"symbol": p.symbol, "quantity": p.quantity, "avg_entry": p.avg_entry,
                                                 "current_price": p.current_price, "pnl": round(p.quantity * (p.current_price - p.avg_entry), 2),
                                                 "stop_loss": p.stop_loss, "take_profit": p.take_profit}
                                                for p in eng.positions.values()
                                            ],
                                        }
                                    })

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

async def universal_strategy_loop():
    """Background loop: generate universal strategy signals every 2 hours."""
    await asyncio.sleep(30)  # wait for data collection
    logger.info("Universal strategy loop started (signal every 2h)")

    while True:
        try:
            best = universal_strategy.get_best_signal()
            if best:
                await manager.broadcast("ml_signal", {
                    "type": "universal_signal",
                    "data": {
                        "symbol": best.symbol.upper(),
                        "direction": "LONG" if best.direction == 1 else "SHORT",
                        "confidence": round(best.confidence * 100, 1),
                        "entry_price": round(best.entry_price, 2),
                        "sl_adaptive": round(best.sl_adaptive * 100, 2),
                        "regime": best.regime,
                        "adx": round(best.adx, 1),
                        "model": best.model_version,
                        "timestamp": best.timestamp.isoformat(),
                    }
                })
            await asyncio.sleep(7200)  # 2 hours
        except Exception as e:
            logger.error(f"Universal strategy loop error: {e}")
            await asyncio.sleep(300)


# --- SMC Strategy Integration ---

async def smc_strategy_loop():
    """Background loop: generate SMC POI signals every hour and paper-trade them."""
    await asyncio.sleep(60)
    logger.info("SMC strategy loop started (signal every 1h)")

    last_signal_key = None
    trader = get_smc_trader()
    while True:
        try:
            best = smc_service.get_best_signal()
            if best:
                signal_key = f"{best.symbol.upper()}:{best.direction}"
                direction_str = "LONG" if best.direction == 1 else "SHORT"
                await manager.broadcast("ml_signal", {
                    "type": "smc_signal",
                    "data": {
                        "symbol": best.symbol.upper(),
                        "direction": direction_str,
                        "confidence": round(best.confidence * 100, 1),
                        "entry_price": round(best.entry_price, 4),
                        "sl_adaptive": round(best.sl_adaptive, 4),
                        "model": best.model_version,
                        "timestamp": best.timestamp.isoformat(),
                    }
                })
                # Execute only new signals to avoid pyramiding
                if signal_key != last_signal_key:
                    last_signal_key = signal_key
                    price = _moex_quotes.get(best.symbol.upper(), {}).get('last') or best.entry_price
                    trader.on_signal(best, current_price=price)
                    logger.info(f"SMC paper trade signal executed: {direction_str} {best.symbol.upper()}")
            await asyncio.sleep(3600)  # 1 hour
        except Exception as e:
            logger.error(f"SMC strategy loop error: {e}")
            await asyncio.sleep(300)


# ─── MOEX Feed Loop ────────────────────────────────────────────────

async def moex_feed_loop():
    """Warm up SMC with historical MOEX data, then poll ISS for live prices and 1h bars."""
    global _moex_feed, _moex_quotes
    await asyncio.sleep(5)
    logger.info(f"Starting MOEX feed for {len(MOEX_SYMBOLS)} symbols")
    try:
        _moex_feed = build_moex_feed(smc_service, quotes_dict=_moex_quotes)
        logger.info("MOEX feed warmup complete, starting live polling")
    except Exception as e:
        logger.error(f"MOEX feed warmup failed: {e}")
        return

    # Immediate 1h candle poll to bring SMC up to date after warmup
    try:
        if _moex_feed:
            _moex_feed.poll_all()
            logger.info("MOEX initial 1h candle poll complete")
    except Exception as e:
        logger.error(f"MOEX initial poll failed: {e}")

    poll_counter = 0
    while True:
        try:
            await asyncio.sleep(30)  # update live prices every 30s
            from app.market_data.moex_client import fetch_iss_last_prices
            prices = fetch_iss_last_prices(MOEX_SYMBOLS)
            for symbol, last in prices.items():
                _moex_quotes[symbol] = {
                    'symbol': symbol,
                    'last': round(last, 4),
                    'bid': round(last * 0.999, 4),
                    'ask': round(last * 1.001, 4),
                    'spread': round(last * 0.002, 4),
                    'change': 0.0,
                    'volume': 0,
                }

            poll_counter += 1
            if poll_counter >= 120:  # hourly 1h candle poll
                poll_counter = 0
                if _moex_feed:
                    _moex_feed.poll_all()
        except Exception as e:
            logger.error(f"MOEX feed loop error: {e}")
            await asyncio.sleep(300)


# ─── Daily Retrain Loop ────────────────────────────────────────────

async def daily_retrain_loop():
    """Retrain SMC model every 24 hours in a background thread."""
    global _last_retrain_time, _last_retrain_result
    await asyncio.sleep(120)  # wait for startup
    logger.info("Daily retrain loop started (every 24h)")

    while True:
        try:
            async with _retrain_lock:
                logger.info("[RETRAIN] Starting daily SMC model retrain...")
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(None, run_retrain)
                _last_retrain_time = datetime.now()
                _last_retrain_result = result
                if result.get('success'):
                    logger.info(f"[RETRAIN] Success: {result.get('version')}")
                    try:
                        smc_service.strategy._load_model()
                        logger.info(f"[RETRAIN] Model reloaded: {smc_service.model_version}")
                    except Exception as reload_err:
                        logger.error(f"[RETRAIN] Model reload failed: {reload_err}")
                else:
                    logger.error(f"[RETRAIN] Failed: {result.get('error')}")
            await asyncio.sleep(86400)  # 24 hours
        except Exception as e:
            logger.error(f"[RETRAIN] Loop error: {e}")
            await asyncio.sleep(3600)


@app.get("/api/v1/ml/smc/retrain/status")
async def get_retrain_status():
    """Show when model was last retrained and the result."""
    return {
        "last_retrain": _last_retrain_time.isoformat() if _last_retrain_time else None,
        "last_result": _last_retrain_result,
        "is_running": _retrain_lock.locked(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=True,
    )
