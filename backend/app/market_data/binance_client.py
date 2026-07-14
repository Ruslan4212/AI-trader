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
    "ADAUSDT", "APTUSDT", "ARBUSDT", "ATOMUSDT", "AVAXUSDT",
    "BNBUSDT", "BTCUSDT", "DOGEUSDT", "DOTUSDT", "ETHUSDT",
    "FILUSDT", "ICPUSDT", "LINKUSDT", "LTCUSDT",
    "OPUSDT", "SOLUSDT", "TRXUSDT", "UNIUSDT", "XRPUSDT",
]

BYBIT_WS_PUBLIC = "wss://stream.bybit.com/v5/public/spot"
BYBIT_REST_BASE = "https://api.bybit.com/v5"

INTERVAL_MS = {
    "1m": 60000,
    "5m": 300000,
    "15m": 900000,
    "1h": 3600000,
    "4h": 14400000,
    "1d": 86400000,
}

BINANCE_TO_BYBIT_INTERVAL = {
    "1m": "1",
    "5m": "5",
    "15m": "15",
    "1h": "60",
    "4h": "240",
    "1d": "D",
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
        self._klines: Dict[str, Dict[str, BinanceKline]] = {}
        self._initial_prices: Dict[str, float] = {}
        self._stats = BinanceConnectionStats()
        self._connected = False
        self._tasks: List[asyncio.Task] = []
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
        self._kline_callbacks.append(callback)

    def on_ticker(self, callback: Callable[[dict], Awaitable[None]]):
        self._ticker_callbacks.append(callback)

    async def start(self):
        self._tasks.append(asyncio.create_task(self._run_tickers()))
        self._tasks.append(asyncio.create_task(self._run_klines()))

    async def stop(self):
        for task in self._tasks:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._connected = False

    async def _run_tickers(self):
        backoff = 1
        max_backoff = 30

        while True:
            try:
                logger.info("Connecting to Bybit ticker WebSocket...")
                async with websockets.connect(BYBIT_WS_PUBLIC, ping_interval=20, ping_timeout=10) as ws:
                    self._connected = True
                    self._stats.connected_since = datetime.now(timezone.utc).isoformat()
                    backoff = 1
                    logger.info("Bybit ticker WebSocket connected")

                    # Subscribe to tickers in batches of 10 (Bybit spot limit)
                    for i in range(0, len(self.symbols), 10):
                        batch = self.symbols[i:i+10]
                        sub_msg = {
                            "op": "subscribe",
                            "args": [f"tickers.{s}" for s in batch]
                        }
                        await ws.send(json.dumps(sub_msg))

                    async for raw in ws:
                        try:
                            event = json.loads(raw)
                            if event.get("topic", "").startswith("tickers."):
                                self._process_ticker(event)
                            self._stats.messages_received += 1
                            self._stats.last_message_at = datetime.now(timezone.utc).isoformat()
                        except Exception as e:
                            logger.warning(f"Error parsing Bybit ticker: {e}")

            except asyncio.CancelledError:
                self._connected = False
                return
            except Exception as e:
                self._connected = False
                self._stats.reconnect_count += 1
                logger.warning(f"Bybit ticker WS disconnected: {e}. Reconnecting in {backoff}s...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, max_backoff)

    async def _run_klines(self):
        backoff = 1
        max_backoff = 30
        intervals = ["1m", "5m", "15m", "1h", "4h", "1d"]

        while True:
            try:
                logger.info("Connecting to Bybit kline WebSocket...")
                async with websockets.connect(BYBIT_WS_PUBLIC, ping_interval=20, ping_timeout=10) as ws:
                    logger.info("Bybit kline WebSocket connected")

                    # Build all kline topics
                    topics = []
                    for symbol in self.symbols:
                        for interval in intervals:
                            bybit_int = BINANCE_TO_BYBIT_INTERVAL[interval]
                            topics.append(f"kline.{bybit_int}.{symbol}")

                    # Subscribe in batches of 10 (Bybit spot limit)
                    for i in range(0, len(topics), 10):
                        batch = topics[i:i+10]
                        sub_msg = {"op": "subscribe", "args": batch}
                        await ws.send(json.dumps(sub_msg))

                    async for raw in ws:
                        try:
                            event = json.loads(raw)
                            if event.get("topic", "").startswith("kline."):
                                self._process_kline(event)
                        except Exception as e:
                            logger.warning(f"Error parsing Bybit kline: {e}")

            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.warning(f"Bybit kline WS disconnected: {e}. Reconnecting in {backoff}s...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, max_backoff)

    def _process_ticker(self, event: dict):
        data = event.get("data")
        if not data:
            return

        symbol = data.get("symbol", "").upper()
        if symbol not in self.symbols:
            return

        close_price = float(data.get("lastPrice", 0))
        best_bid = float(data.get("bid1Price", 0))
        best_ask = float(data.get("ask1Price", 0))
        volume = float(data.get("volume24h", 0))
        event_time = event.get("ts", int(datetime.now(timezone.utc).timestamp() * 1000))

        if close_price <= 0:
            return

        if symbol not in self._initial_prices:
            self._initial_prices[symbol] = close_price

        initial = self._initial_prices[symbol]
        change = ((close_price - initial) / initial * 100) if initial else 0.0

        self._cache[symbol] = BinanceQuote(
            symbol=symbol,
            last=close_price,
            bid=best_bid if best_bid > 0 else close_price,
            ask=best_ask if best_ask > 0 else close_price,
            spread=(best_ask - best_bid) if best_bid > 0 and best_ask > 0 else 0,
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
        data_list = event.get("data")
        if not data_list or not isinstance(data_list, list):
            return

        for k in data_list:
            if not isinstance(k, dict):
                continue

            topic = event.get("topic", "")
            parts = topic.split(".")
            if len(parts) != 3:
                continue

            bybit_interval = parts[1]
            symbol = parts[2].upper()

            if symbol not in self.symbols:
                continue

            # Convert Bybit interval back to our format
            interval = None
            for our_int, bybit_int in BINANCE_TO_BYBIT_INTERVAL.items():
                if bybit_int == bybit_interval:
                    interval = our_int
                    break
            if not interval:
                continue

            open_time = int(k.get("start", 0))
            close_time = int(k.get("end", 0))

            kline = BinanceKline(
                symbol=symbol,
                interval=interval,
                open_time=open_time,
                open=float(k.get("open", 0)),
                high=float(k.get("high", 0)),
                low=float(k.get("low", 0)),
                close=float(k.get("close", 0)),
                volume=float(k.get("volume", 0)),
                close_time=close_time,
                is_closed=bool(k.get("confirm", False)),
            )

            if symbol not in self._klines:
                self._klines[symbol] = {}
            self._klines[symbol][interval] = kline

            for callback in self._kline_callbacks:
                asyncio.create_task(callback(kline))


binance_client = BinanceWebSocketClient()
candle_manager = CandleManager()
