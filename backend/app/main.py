import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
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
from app.trading.engine import get_engine, Position
from app.ml.ensemble import predictor
from app.portfolio.portfolio import PortfolioEngine
from app.trading.strategy_service import strategy_service
from app.market_data.binance_client import binance_client, candle_manager, CRYPTO_SYMBOLS, BinanceKline
from app.ml.ml_trading_service import ml_trading_service
from app.ml.production_strategy import strategy as universal_strategy
from app.ml.pure_ml_strategy import pure_ml
from app.trading.engine import Order, OrderSide, OrderType
import uuid

# ─── Daily retrain state ───────────────────────────────────────────
_retrain_lock = asyncio.Lock()
_last_retrain_time: datetime | None = None
_last_retrain_result: dict = {}
_pure_ml_auto_trade_enabled = False
_pure_ml_last_signal_ts: datetime | None = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_last_ticker_broadcast: Dict[str, float] = {}
TICKER_THROTTLE_MS = 250
_ticker_count = 0


async def _persist_engine_state():
    """Persist engine cash and positions to Redis."""
    try:
        eng = await get_engine()
        r = await get_redis()
        state = {
            "cash": eng.cash,
            "positions": [
                {
                    "symbol": p.symbol,
                    "quantity": p.quantity,
                    "avg_entry": p.avg_entry,
                    "current_price": p.current_price,
                    "stop_loss": p.stop_loss,
                    "take_profit": p.take_profit,
                    "trade_id": p.trade_id,
                }
                for p in eng.positions.values()
            ],
        }
        await r.set("engine_state", json.dumps(state))
    except Exception as e:
        logger.error(f"Failed to persist engine state: {e}")


async def _restore_engine_state():
    """Restore engine cash and positions from Redis on startup."""
    try:
        r = await get_redis()
        val = await r.get("engine_state")
        if not val:
            return
        state = json.loads(val)
        eng = await get_engine()
        eng.cash = float(state.get("cash", eng.cash))
        for p in state.get("positions", []):
            eng.positions[p["symbol"]] = Position(
                symbol=p["symbol"],
                quantity=float(p["quantity"]),
                avg_entry=float(p["avg_entry"]),
                current_price=float(p["current_price"]),
                stop_loss=float(p["stop_loss"]) if p.get("stop_loss") else 0.0,
                take_profit=float(p["take_profit"]) if p.get("take_profit") else 0.0,
                trade_id=p.get("trade_id", ""),
            )
        logger.info(f"Restored engine state: cash={eng.cash:.2f}, positions={len(eng.positions)}")
    except Exception as e:
        logger.error(f"Failed to restore engine state: {e}")


async def _cleanup_zombie_trades():
    """On startup, mark any DB open trades without matching engine position as cancelled."""
    try:
        eng = await get_engine()
        live_trade_ids = [p.trade_id for p in eng.positions.values()]
        async with async_session_factory() as db:
            if live_trade_ids:
                # Build safe UUID list literal
                ids_literal = ", ".join(f"'{tid}'" for tid in live_trade_ids)
                result = await db.execute(
                    text(f"""
                        UPDATE trades
                        SET status = 'cancelled', closed_at = NOW(), closed_reason = 'RESTART'
                        WHERE status = 'open' AND id NOT IN ({ids_literal})
                    """)
                )
            else:
                result = await db.execute(
                    text("""
                        UPDATE trades
                        SET status = 'cancelled', closed_at = NOW(), closed_reason = 'RESTART'
                        WHERE status = 'open'
                    """)
                )
            await db.commit()
            if result.rowcount:
                logger.info(f"Cleaned up {result.rowcount} zombie open trades")
    except Exception as e:
        logger.error(f"Failed to cleanup zombie trades: {e}")


async def _restore_auto_trade_state():
    """Restore auto-trade enabled state from Redis. Default: enabled."""
    global _pure_ml_auto_trade_enabled
    try:
        r = await get_redis()
        val = await r.get('pure_ml_auto_trade_enabled')
        if val is not None:
            _pure_ml_auto_trade_enabled = val.lower() == 'true'
            logger.info(f"PureML auto-trade restored from Redis: {_pure_ml_auto_trade_enabled}")
        else:
            _pure_ml_auto_trade_enabled = True
            await r.set('pure_ml_auto_trade_enabled', 'true')
            logger.info("PureML auto-trade default enabled (Redis was empty)")
        ml_trading_service.auto_trade_enabled = _pure_ml_auto_trade_enabled
    except Exception as e:
        logger.error(f"Failed to restore auto-trade state: {e}")
        _pure_ml_auto_trade_enabled = True


async def _persist_auto_trade_state(enabled: bool):
    """Persist auto-trade enabled state to Redis."""
    try:
        r = await get_redis()
        await r.set('pure_ml_auto_trade_enabled', 'true' if enabled else 'false')
    except Exception as e:
        logger.error(f"Failed to persist auto-trade state: {e}")


async def _persist_trade_close(trade_id: str, result: dict):
    """Persist a position close (SL/TP/manual) to the database."""
    try:
        async with async_session_factory() as db:
            await db.execute(
                text("""
                    UPDATE trades
                    SET status = 'closed',
                        pnl = :pnl,
                        closed_at = :closed_at,
                        closed_reason = :closed_reason
                    WHERE id = :id
                """),
                {
                    "id": trade_id,
                    "pnl": result.get("pnl"),
                    "closed_at": datetime.utcnow(),
                    "closed_reason": result.get("closed_reason") or 'CLOSE',
                }
            )
            await db.commit()
        await _persist_engine_state()
    except Exception as e:
        logger.error(f"Failed to persist trade close {trade_id}: {e}")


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
    await _restore_engine_state()
    await _cleanup_zombie_trades()

    # Ensure initial_capital exists in Redis
    if not await (await get_redis()).exists('initial_capital'):
        await (await get_redis()).set('initial_capital', '20000')
        logger.info("Initial capital set to $20,000 in Redis")

    eng = await get_engine()
    logger.info(f"Startup: engine cash={eng.cash:.2f}, positions={len(eng.positions)}")
    
    # Register kline callback
    binance_client.on_kline(handle_kline_update)
    
    # Register ticker callback for real-time candle updates
    binance_client.on_ticker(handle_ticker_update)
    
    await binance_client.start()
    
    # Restore auto-trade state from Redis (default enabled)
    await _restore_auto_trade_state()
    
    asyncio.create_task(market_simulator())
    asyncio.create_task(universal_strategy_loop())
    asyncio.create_task(pure_ml_strategy_loop())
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
    global _pure_ml_last_signal_ts
    import numpy as np

    prices = {
        "ADAUSDT": 0.45, "APTUSDT": 9.0, "ARBUSDT": 1.2, "ATOMUSDT": 8.0, "AVAXUSDT": 35.0,
        "BNBUSDT": 610.0, "BTCUSDT": 67000.0, "DOGEUSDT": 0.15, "DOTUSDT": 7.0, "ETHUSDT": 3500.0,
        "FILUSDT": 6.0, "ICPUSDT": 12.0, "LINKUSDT": 16.0, "LTCUSDT": 85.0, "MATICUSDT": 0.70,
        "OPUSDT": 3.0, "SOLUSDT": 170.0, "TRXUSDT": 0.12, "UNIUSDT": 10.0, "XRPUSDT": 0.55,
    }

    tick_counter = 0

    logger.info("Waiting for Binance WebSocket to connect...")
    await asyncio.sleep(3)

    for symbol in CRYPTO_SYMBOLS:
        quote = binance_client.get_quote(symbol)
        if quote:
            prices[symbol] = quote.last
            logger.info(f"Using Binance price for {symbol}: {quote.last}")

    # Wait a bit more for WebSocket to stabilize
    await asyncio.sleep(5)

    logger.info("Seeding strategy with initial price history...")
    for _ in range(60):
        for symbol in prices:
            prices[symbol] *= (1 + np.random.normal(0, 0.005))
            strategy_service.update_prices(symbol, prices[symbol])
    logger.info("Strategy seeded with 60 candles per symbol")

    # Track last good price per symbol (skip fallback prices for position updates)
    last_good_prices: dict[str, float] = {}

    while True:
        try:
            await asyncio.sleep(1)
            tick_counter += 1

            for symbol in prices:
                if binance_client.is_connected:
                    quote = binance_client.get_quote(symbol)
                    if quote:
                        prices[symbol] = quote.last
                        last_good_prices[symbol] = quote.last
                        ml_trading_service.update_price(symbol, quote.last, quote.volume)
                        continue
                # Random walk fallback for display/quotes
                change = np.random.normal(0, prices[symbol] * 0.0005)
                prices[symbol] = max(prices[symbol] + change, prices[symbol] * 0.95)
                ml_trading_service.update_price(symbol, prices[symbol])

            if tick_counter % 10 == 0:
                for symbol in prices:
                    strategy_service.update_prices(symbol, prices[symbol])

            # Build display quotes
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

            market_data_msg = {
                "type": "quote",
                "data": quotes_dict,
            }
            await manager.broadcast("market", market_data_msg)

            eng = await get_engine()

            # Update positions ONLY with live Binance prices (skip fallback)
            if last_good_prices:
                await eng.update_positions(last_good_prices, on_close=_persist_trade_close)

            # Save portfolio snapshot every 15 minutes
            if tick_counter % 900 == 0:
                try:
                    async with async_session_factory() as db:
                        open_pnl = sum(p.quantity * (p.current_price - p.avg_entry) for p in eng.positions.values())
                        await db.execute(
                            text("""
                                INSERT INTO portfolio_snapshots (time, total_equity, cash_balance, open_pnl, daily_return)
                                VALUES (NOW(), :total_equity, :cash_balance, :open_pnl, :daily_return)
                            """),
                            {
                                "total_equity": round(eng.equity, 2),
                                "cash_balance": round(eng.cash, 2),
                                "open_pnl": round(open_pnl, 2),
                                "daily_return": 0,
                            }
                        )
                        await db.commit()
                except Exception as e:
                    logger.error(f"Failed to save portfolio snapshot: {e}")

            if tick_counter % 5 == 0:
                from app.core.redis import get_redis
                try:
                    r = await get_redis()
                    ic_val = await r.get('initial_capital')
                    ic = float(ic_val) if ic_val else eng.equity
                except Exception:
                    ic = eng.equity
                positions = [
                    {"symbol": p.symbol, "quantity": p.quantity, "avg_entry": p.avg_entry,
                     "current_price": p.current_price, "pnl": round(p.quantity * (p.current_price - p.avg_entry), 2),
                     "stop_loss": p.stop_loss, "take_profit": p.take_profit}
                    for p in eng.positions.values()
                ]
                portfolio_state = {
                    "total_equity": round(eng.equity, 2),
                    "cash_balance": round(eng.cash, 2),
                    "open_pnl": round(sum(p["pnl"] for p in positions), 2),
                    "initial_capital": round(ic, 2),
                    "positions": positions,
                }
                await manager.broadcast("market", {
                    "type": "portfolio_update",
                    "data": portfolio_state,
                })

            # PureML H1: evaluate signals on retrain, hold until next retrain
            if tick_counter % 30 == 0 and pure_ml._trained:
                all_signals = pure_ml.get_all_signals()
                if not all_signals:
                    continue
                latest_ts = max(s.timestamp for s in all_signals)
                if _pure_ml_last_signal_ts is not None and latest_ts <= _pure_ml_last_signal_ts:
                    continue
                _pure_ml_last_signal_ts = latest_ts
                sig_by_sym = {s.symbol: s for s in all_signals}
                logger.info(f"Auto-trade H1: {len(all_signals)} signals, {len(eng.positions)} open positions")

                # Broadcast all valid signals
                for sig in sorted(all_signals, key=lambda x: x.confidence, reverse=True):
                    if sig.direction == 0:
                        continue
                    direction_str = "LONG" if sig.direction == 1 else "SHORT"
                    sl_price = sig.entry_price - 4 * sig.atr if sig.direction == 1 else sig.entry_price + 4 * sig.atr
                    await manager.broadcast("ml_signal", {
                        "type": "pure_ml_signal",
                        "data": {
                            "symbol": sig.symbol,
                            "direction": direction_str,
                            "confidence": round(sig.confidence * 100, 1),
                            "entry_price": round(sig.entry_price, 4),
                            "stop_loss": round(sl_price, 4),
                            "atr": round(sig.atr, 4),
                            "model": sig.model_version,
                            "timestamp": sig.timestamp.isoformat(),
                        }
                    })

                # Smart position management: close only where signal reversed, hold the rest
                if _pure_ml_auto_trade_enabled:
                    eng = await get_engine()
                    try:
                        r2 = await get_redis()
                        ic_val2 = await r2.get('initial_capital')
                        base_capital = max(eng.equity, float(ic_val2) if ic_val2 else 20000)
                    except Exception:
                        base_capital = max(eng.equity, 20000)

                    # Price validation: fetch Bybit REST API prices to catch WebSocket glitches
                    rest_prices = {}
                    try:
                        import requests as _req
                        resp = _req.get('https://api.bybit.com/v5/market/tickers', params={'category': 'spot'}, timeout=5)
                        if resp.status_code == 200:
                            for item in resp.json().get('result', {}).get('list', []):
                                if item['symbol'] in [s.symbol for s in all_signals]:
                                    rest_prices[item['symbol']] = float(item['lastPrice'])
                    except Exception as e:
                        logger.warning(f"Price validation: Bybit REST API failed: {e}")

                    closed_syms = set()
                    opened_syms = set()

                    # 1. Close positions where signal reversed or is WAIT
                    for sym, pos in list(eng.positions.items()):
                        sig = sig_by_sym.get(sym)
                        sig_dir = sig.direction if sig else 0
                        pos_dir = 1 if pos.quantity > 0 else -1
                        if sig_dir != pos_dir:
                            price = prices.get(sym, pos.current_price)
                            if price <= 0:
                                price = pos.current_price
                            # Price validation for close too
                            if rest_prices and sym in rest_prices:
                                rest_px = rest_prices[sym]
                                if rest_px > 0 and abs(price - rest_px) / rest_px > 0.05:
                                    logger.warning(f"PRICE GLITCH on CLOSE {sym}: WS={price:.6f} REST={rest_px:.6f} — SKIP close, will retry next tick")
                                    continue
                            close_side = OrderSide.SELL if pos.quantity > 0 else OrderSide.BUY
                            close_order = Order(symbol=sym, side=close_side, order_type=OrderType.MARKET, quantity=abs(pos.quantity))
                            result = await eng.execute_order(close_order, price)
                            logger.info(f"Rebalance close {sym}: pnl={result.get('pnl','?')}, reason={result.get('closed_reason','?')}")
                            if result.get("success"):
                                async with async_session_factory() as db:
                                    await db.execute(
                                        text("UPDATE trades SET status='closed', pnl=:pnl, closed_at=:closed_at, closed_reason=:closed_reason WHERE id=:id"),
                                        {"id": pos.trade_id, "pnl": result.get("pnl"), "closed_at": datetime.utcnow(), "closed_reason": 'REBALANCE'}
                                    )
                                    await db.commit()
                                await _persist_engine_state()
                                closed_syms.add(sym)

                    # 2. Open positions for signals that have no position (or were just closed)
                    for sig in all_signals:
                        if sig.direction == 0:
                            continue
                        symbol = sig.symbol
                        if symbol in eng.positions:
                            continue
                        price = prices.get(symbol, 0) or 0
                        if not price or price <= 0:
                            continue
                        # Price validation: skip if WebSocket price deviates >5% from REST
                        if rest_prices and symbol in rest_prices:
                            rest_px = rest_prices[symbol]
                            if rest_px > 0:
                                deviation = abs(price - rest_px) / rest_px
                                if deviation > 0.05:
                                    logger.warning(f"PRICE GLITCH {symbol}: WS={price:.6f} REST={rest_px:.6f} dev={deviation*100:.1f}% — SKIP")
                                    continue
                        side = OrderSide.BUY if sig.direction == 1 else OrderSide.SELL
                        pos_value = base_capital * 0.05
                        qty = max(pos_value / price, 0)
                        if qty <= 0:
                            continue
                        atr_val = getattr(sig, 'atr', price * 0.02) or price * 0.02
                        sl_mult = 4.0
                        sl = price - sl_mult * atr_val if side == OrderSide.BUY else price + sl_mult * atr_val
                        order = Order(symbol=symbol, side=side, order_type=OrderType.MARKET,
                                      quantity=qty, stop_loss=sl, take_profit=0.0)
                        try:
                            result = await eng.execute_order(order, price)
                        except Exception as e:
                            logger.error(f"OPEN FAILED {symbol}: {e}")
                            continue
                        if result.get("success"):
                            opened_syms.add(symbol)
                            async with async_session_factory() as db:
                                await db.execute(
                                    text("INSERT INTO trades (id, symbol, side, order_type, quantity, price, commission, slippage, pnl, status, opened_at) VALUES (:id,:symbol,:side,:order_type,:quantity,:price,:commission,:slippage,:pnl,'open',:opened_at)"),
                                    {"id": result["trade_id"], "symbol": symbol, "side": side.value, "order_type": "market",
                                     "quantity": result["quantity"], "price": result["execution_price"],
                                     "commission": result.get("commission",0), "slippage": result.get("slippage",0),
                                     "pnl": result.get("pnl"), "opened_at": datetime.utcnow()}
                                )
                                await db.commit()
                            await _persist_engine_state()
                    logger.info(f"Auto-trade done: closed={closed_syms}, opened={opened_syms}, holding={list(eng.positions.keys())}")
                    # Broadcast portfolio
                    pos_list = [
                        {"symbol": p.symbol, "quantity": p.quantity, "avg_entry": p.avg_entry,
                         "current_price": p.current_price, "pnl": round(p.quantity * (p.current_price - p.avg_entry), 2),
                         "stop_loss": p.stop_loss, "take_profit": p.take_profit}
                        for p in eng.positions.values()
                    ]
                    try:
                        r = await get_redis()
                        ic_val = await r.get('initial_capital')
                        ic = float(ic_val) if ic_val else eng.equity
                    except Exception:
                        ic = eng.equity
                    pos_value = sum(p.quantity * p.current_price for p in eng.positions.values())
                    open_pnl = sum(p.quantity * (p.current_price - p.avg_entry) for p in eng.positions.values())
                    await manager.broadcast("market", {
                        "type": "portfolio_update",
                        "data": {
                            "total_equity": round(eng.cash + pos_value, 2),
                            "cash_balance": round(eng.cash, 2),
                            "open_pnl": round(open_pnl, 2),
                            "initial_capital": round(ic, 2),
                            "positions": pos_list,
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
            import traceback
            logger.error(f"Market simulator error: {e}\n{traceback.format_exc()}")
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


# ─── Pure ML Strategy Integration ───────────────────────────────────

async def pure_ml_strategy_loop():
    """Background loop: retrain PureML at 00:00 UTC daily, execute trades on 24h cycle."""
    global _last_retrain_time, _last_retrain_result, _pure_ml_auto_trade_enabled, _pure_ml_last_signal_ts
    await asyncio.sleep(30)

    if pure_ml._trained and pure_ml.latest_predictions:
        logger.info(f"PureML: model loaded from disk ({len(pure_ml.latest_predictions)} predictions), skipping initial retrain")
    else:
        logger.info("PureML: initial training...")
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, pure_ml.train)
        logger.info(f"PureML initial training complete: {result.get('samples', 0)} samples")
        _last_retrain_time = datetime.now()
        _last_retrain_result = result

    while True:
        try:
            now_utc = datetime.utcnow()
            next_midnight = datetime(now_utc.year, now_utc.month, now_utc.day) + timedelta(days=1)
            sleep_seconds = (next_midnight - now_utc).total_seconds()
            logger.info(f"PureML: sleeping {sleep_seconds/3600:.1f}h until next retrain at {next_midnight.isoformat()} UTC")
            await asyncio.sleep(sleep_seconds)

            logger.info("PureML: retraining at 00:00 UTC...")
            async with _retrain_lock:
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(None, pure_ml.train)
                _last_retrain_time = datetime.now()
                _last_retrain_result = result
                logger.info(f"PureML retrain complete: {result.get('samples', 0)} samples, th={pure_ml.threshold:.3f}")

                _pure_ml_auto_trade_enabled = True
                _pure_ml_last_signal_ts = None
                try:
                    r = await get_redis()
                    await r.set('pure_ml_auto_trade_enabled', 'true')
                except Exception as e:
                    logger.warning(f"Failed to persist auto-trade enabled: {e}")

                logger.info("PureML: signals reset, auto-trade enabled. market_simulator will execute new batch on next tick.")
        except Exception as e:
            logger.error(f"PureML strategy loop error: {e}")
            await asyncio.sleep(3600)


@app.get("/api/v1/ml/pure/retrain/status")
async def get_retrain_status():
    return {
        "last_retrain": _last_retrain_time.isoformat() if _last_retrain_time else None,
        "last_result": _last_retrain_result,
        "is_running": _retrain_lock.locked(),
    }

@app.get("/api/v1/ml/pure/status")
async def get_pure_ml_status():
    return pure_ml.get_status()

@app.get("/api/v1/ml/pure/predict/{symbol}")
async def get_pure_ml_prediction(symbol: str):
    sig = pure_ml.predict(symbol.upper())
    if sig is None:
        return {"symbol": symbol.upper(), "signal": "WAIT", "reason": "No signal"}
    return {
        "symbol": sig.symbol,
        "direction": "LONG" if sig.direction == 1 else "SHORT",
        "confidence": round(sig.confidence * 100, 1),
        "entry_price": round(sig.entry_price, 4),
        "model": sig.model_version,
        "timestamp": sig.timestamp.isoformat(),
    }

@app.get("/api/v1/ml/pure/best")
async def get_pure_ml_best():
    sig = pure_ml.get_best_signal()
    if sig is None:
        return {"signal": "WAIT", "reason": "No valid signals"}
    return {
        "symbol": sig.symbol,
        "direction": "LONG" if sig.direction == 1 else "SHORT",
        "confidence": round(sig.confidence * 100, 1),
        "entry_price": round(sig.entry_price, 4),
        "model": sig.model_version,
        "timestamp": sig.timestamp.isoformat(),
    }

@app.get("/api/v1/ml/pure/signals")
async def get_pure_ml_signals():
    signals = pure_ml.get_all_signals()
    return {
        "count": len(signals),
        "signals": [{
            "symbol": s.symbol,
            "direction": "LONG" if s.direction == 1 else "SHORT",
            "confidence": round(s.confidence * 100, 1),
        } for s in sorted(signals, key=lambda x: x.confidence, reverse=True)]
    }


# ─── Pure ML Auto-Trade ─────────────────────────────────────────

from pydantic import BaseModel

class PureMLAutoTradeConfig(BaseModel):
    enabled: bool

@app.post("/api/v1/ml/pure/auto-trade")
async def configure_pure_ml_auto_trade(config: PureMLAutoTradeConfig):
    global _pure_ml_auto_trade_enabled, _pure_ml_last_signal_ts
    _pure_ml_auto_trade_enabled = config.enabled
    ml_trading_service.auto_trade_enabled = config.enabled
    await _persist_auto_trade_state(config.enabled)
    if config.enabled:
        _pure_ml_last_signal_ts = None  # force re-evaluation on next batch
    logger.info(f"PureML auto-trade {'ENABLED' if config.enabled else 'DISABLED'}")
    return {"success": True, "enabled": config.enabled}

@app.get("/api/v1/ml/pure/auto-trade/status")
async def get_pure_ml_auto_trade_status():
    return {"enabled": _pure_ml_auto_trade_enabled}


@app.post("/api/v1/ml/pure/compensate")
async def compensate_anomalous_losses():
    global _pure_ml_last_signal_ts
    try:
        eng = await get_engine()
        amount = 1672.20
        eng.cash += amount
        await _persist_engine_state()
        async with async_session_factory() as db:
            await db.execute(
                text("""
                    UPDATE trades SET pnl = 0, closed_reason = 'COMPENSATED'
                    WHERE closed_reason = 'SL' AND symbol IN ('DOTUSDT', 'ATOMUSDT')
                    AND pnl < -100
                """)
            )
            await db.commit()
        logger.info(f"Compensated ${amount:.2f} for anomalous DOT/ATOM SL losses")
        return {"success": True, "compensated": amount, "new_cash": round(eng.cash, 2)}
    except Exception as e:
        logger.error(f"Compensation failed: {e}")
        return {"success": False, "error": str(e)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=True,
    )
