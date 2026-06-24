import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Callable, Awaitable

import websockets

from app.core.config import settings

logger = logging.getLogger(__name__)

CRYPTO_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT",
    "ADAUSDT", "APTUSDT", "ARBUSDT", "ATOMUSDT", "AVAXUSDT",
    "DOTUSDT", "FILUSDT", "ICPUSDT", "LINKUSDT", "OPUSDT", "UNIUSDT",
    "TRXUSDT",
]

INTERVAL_MS = {
    "1m": 60000,
    "5m": 300000,
    "15m": 900000,
    "1h": 3600000,
    "4h": 14400000,
    "1d": 86400000,
}


@dataclass
class CandleState:
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class CandleManager:
    def __init__(self):
        self._state: Dict[str, Dict[str, CandleState]] = {}
        self._prev_24h_volume: Dict[str, float] = {}

    def update(self, symbol: str, price: float, volume_24h: float, event_time: int) -> Dict[str, dict]:
        if symbol not in self._state:
            self._state[symbol] = {}
        if symbol not in self._prev_24h_volume:
            self._prev_24h_volume[symbol] = volume_24h

        volume_delta = max(0, volume_24h - self._prev_24h_volume[symbol])
        self._prev_24h_volume[symbol] = volume_24h

        results = {}
        for interval, interval_ms in INTERVAL_MS.items():
            open_time = (event_time // interval_ms) * interval_ms
            close_time = open_time + interval_ms

            if interval not in self._state[symbol]:
                self._state[symbol][interval] = CandleState(
                    open_time=open_time,
                    open=price,
                    high=price,
                    low=price,
                    close=price,
                    volume=0,
                )

            state = self._state[symbol][interval]

            if open_time > state.open_time:
                state.open_time = open_time
                state.open = price
                state.high = price
                state.low = price
                state.close = price
                state.volume = 0
            else:
                state.close = price
                state.high = max(state.high, price)
                state.low = min(state.low, price)
                state.volume += volume_delta / len(INTERVAL_MS)

            results[interval] = {
                "symbol": symbol,
                "interval": interval,
                "open_time": state.open_time,
                "close_time": close_time,
                "open": state.open,
                "high": state.high,
                "low": state.low,
                "close": state.close,
                "volume": state.volume,
            }

        return results

    def seed_from_kline(self, symbol: str, interval: str, kline: 'BinanceKline'):
        if symbol not in self._state:
            self._state[symbol] = {}
        self._state[symbol][interval] = CandleState(
            open_time=kline.open_time,
            open=kline.open,
            high=kline.high,
            low=kline.low,
            close=kline.close,
            volume=kline.volume,
        )


@dataclass
class BinanceQuote:
    symbol: str
    last: float
    bid: float
    ask: float
    spread: float
    volume: float
    change: float
    timestamp: float


@dataclass
class BinanceKline:
    symbol: str
    interval: str
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int
    is_closed: bool


@dataclass
class BinanceConnectionStats:
    connected_since: Optional[str] = None
    last_message_at: Optional[str] = None
    reconnect_count: int = 0
    messages_received: int = 0


class BinanceWebSocketClient:
    def __init__(self, symbols: Optional[List[str]] = None):
        self.symbols = symbols or CRYPTO_SYMBOLS
        self._cache: Dict[str, BinanceQuote] = {}
        self._klines: Dict[str, Dict[str, BinanceKline]] = {}  # symbol -> interval -> kline
        self._initial_prices: Dict[str, float] = {}
        self._stats = BinanceConnectionStats()
        self._connected = False
        self._task: Optional[asyncio.Task] = None
        self._kline_task: Optional[asyncio.Task] = None
        self._ws_url = settings.binance_ws_url
        self._kline_callbacks: List[Callable[[BinanceKline], Awaitable[None]]] = []
        self._ticker_callbacks: List[Callable[[dict], Awaitable[None]]] = []

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def stats(self) -> BinanceConnectionStats:
        return self._stats

    def get_quote(self, symbol: str) -> Optional[BinanceQuote]:
        return self._cache.get(symbol.upper())

    def get_all_quotes(self) -> Dict[str, BinanceQuote]:
        return dict(self._cache)

    def get_kline(self, symbol: str, interval: str = "1m") -> Optional[BinanceKline]:
        return self._klines.get(symbol.upper(), {}).get(interval)

    def on_kline(self, callback: Callable[[BinanceKline], Awaitable[None]]):
        """Register callback for kline updates."""
        self._kline_callbacks.append(callback)

    def on_ticker(self, callback: Callable[[dict], Awaitable[None]]):
        """Register callback for miniTicker updates."""
        self._ticker_callbacks.append(callback)

    async def start(self):
        self._task = asyncio.create_task(self._run())
        self._kline_task = asyncio.create_task(self._run_klines())

    async def stop(self):
        for task in [self._task, self._kline_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._connected = False

    async def _run(self):
        backoff = 1
        max_backoff = 30

        while True:
            try:
                stream_path = "/".join(f"{s.lower()}@miniTicker" for s in self.symbols)
                url = f"{self._ws_url}/ws/{stream_path}"
                logger.info(f"Connecting to Binance WebSocket: {url}")

                async with websockets.connect(url, ping_interval=20, ping_timeout=10) as ws:
                    self._connected = True
                    self._stats.connected_since = datetime.now(timezone.utc).isoformat()
                    backoff = 1
                    logger.info("Binance WebSocket connected")

                    async for raw in ws:
                        try:
                            event = json.loads(raw)
                            self._process_event(event)
                            self._stats.messages_received += 1
                            self._stats.last_message_at = datetime.now(timezone.utc).isoformat()
                        except Exception as e:
                            logger.warning(f"Error parsing Binance message: {e}")

            except asyncio.CancelledError:
                self._connected = False
                return
            except Exception as e:
                self._connected = False
                self._stats.reconnect_count += 1
                logger.warning(f"Binance WebSocket disconnected: {e}. Reconnecting in {backoff}s...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, max_backoff)

    async def _run_klines(self):
        """Subscribe to kline streams for all symbols."""
        backoff = 1
        max_backoff = 30

        while True:
            try:
                intervals = ["1m", "5m", "15m", "1h", "4h", "1d"]
                streams = []
                for symbol in self.symbols:
                    for interval in intervals:
                        streams.append(f"{symbol.lower()}@kline_{interval}")
                
                stream_path = "/".join(streams)
                url = f"{self._ws_url}/stream?streams={stream_path}"
                logger.info(f"Connecting to Binance kline WebSocket")

                async with websockets.connect(url, ping_interval=20, ping_timeout=10) as ws:
                    logger.info("Binance kline WebSocket connected")

                    async for raw in ws:
                        try:
                            message = json.loads(raw)
                            if "data" in message:
                                self._process_kline(message["data"])
                        except Exception as e:
                            logger.warning(f"Error parsing kline message: {e}")

            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.warning(f"Kline WebSocket disconnected: {e}. Reconnecting in {backoff}s...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, max_backoff)

    def _process_event(self, event: dict):
        raw_symbol = event.get("s", "")
        symbol = raw_symbol.upper()

        if symbol not in self.symbols:
            return

        close_price = float(event.get("c", 0))
        best_bid = float(event.get("b", 0))
        best_ask = float(event.get("a", 0))
        volume = float(event.get("v", 0))
        event_time = int(event.get("E", 0))

        if symbol not in self._initial_prices:
            self._initial_prices[symbol] = close_price

        initial = self._initial_prices[symbol]
        change = ((close_price - initial) / initial * 100) if initial else 0.0

        self._cache[symbol] = BinanceQuote(
            symbol=symbol,
            last=close_price,
            bid=best_bid,
            ask=best_ask,
            spread=best_ask - best_bid,
            volume=volume,
            change=round(change, 4),
            timestamp=event_time,
        )

        ticker_data = {
            "symbol": symbol,
            "price": close_price,
            "volume_24h": volume,
            "event_time": event_time,
        }
        for callback in self._ticker_callbacks:
            asyncio.create_task(callback(ticker_data))

    def _process_kline(self, event: dict):
        """Process kline/candlestick event."""
        k = event.get("k", {})
        if not k:
            return

        symbol = k.get("s", "").upper()
        interval = k.get("i", "")
        
        kline = BinanceKline(
            symbol=symbol,
            interval=interval,
            open_time=int(k.get("t", 0)),
            open=float(k.get("o", 0)),
            high=float(k.get("h", 0)),
            low=float(k.get("l", 0)),
            close=float(k.get("c", 0)),
            volume=float(k.get("v", 0)),
            close_time=int(k.get("T", 0)),
            is_closed=k.get("x", False),
        )

        if symbol not in self._klines:
            self._klines[symbol] = {}
        self._klines[symbol][interval] = kline

        # Notify callbacks
        for callback in self._kline_callbacks:
            asyncio.create_task(callback(kline))


binance_client = BinanceWebSocketClient()
candle_manager = CandleManager()
