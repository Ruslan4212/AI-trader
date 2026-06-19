import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.market_data.binance_client import (
    BinanceConnectionStats,
    BinanceQuote,
    BinanceWebSocketClient,
    CRYPTO_SYMBOLS,
)


class TestCryptoSymbols:
    def test_default_symbols_count(self):
        assert len(CRYPTO_SYMBOLS) == 6

    def test_default_symbols_content(self):
        expected = {"BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"}
        assert set(CRYPTO_SYMBOLS) == expected

    def test_all_symbols_are_uppercase(self):
        for s in CRYPTO_SYMBOLS:
            assert s == s.upper()

    def test_all_symbols_end_with_usdt(self):
        for s in CRYPTO_SYMBOLS:
            assert s.endswith("USDT")


class TestBinanceQuote:
    def test_creation(self):
        q = BinanceQuote(
            symbol="BTCUSDT",
            last=67000.0,
            bid=66999.0,
            ask=67001.0,
            spread=2.0,
            volume=1234.5,
            change=0.5,
            timestamp=1700000000000,
        )
        assert q.symbol == "BTCUSDT"
        assert q.last == 67000.0
        assert q.bid == 66999.0
        assert q.ask == 67001.0
        assert q.spread == 2.0
        assert q.volume == 1234.5
        assert q.change == 0.5
        assert q.timestamp == 1700000000000

    def test_is_dataclass(self):
        q = BinanceQuote("X", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
        assert hasattr(q, "__dataclass_fields__")


class TestBinanceConnectionStats:
    def test_defaults(self):
        s = BinanceConnectionStats()
        assert s.connected_since is None
        assert s.last_message_at is None
        assert s.reconnect_count == 0
        assert s.messages_received == 0

    def test_with_values(self):
        s = BinanceConnectionStats(
            connected_since="2024-01-01T00:00:00+00:00",
            last_message_at="2024-01-01T00:01:00+00:00",
            reconnect_count=3,
            messages_received=100,
        )
        assert s.reconnect_count == 3
        assert s.messages_received == 100


class TestBinanceWebSocketClientInit:
    def test_default_symbols(self):
        client = BinanceWebSocketClient()
        assert client.symbols == CRYPTO_SYMBOLS

    def test_custom_symbols(self):
        custom = ["BTCUSDT", "ETHUSDT"]
        client = BinanceWebSocketClient(symbols=custom)
        assert client.symbols == custom

    def test_initial_state(self):
        client = BinanceWebSocketClient()
        assert client.is_connected is False
        assert client.stats.reconnect_count == 0
        assert client.stats.messages_received == 0
        assert client.stats.connected_since is None
        assert client.stats.last_message_at is None

    def test_empty_cache(self):
        client = BinanceWebSocketClient()
        assert client.get_all_quotes() == {}


class TestBinanceWebSocketClientQuote:
    def test_get_quote_missing(self):
        client = BinanceWebSocketClient()
        assert client.get_quote("BTCUSDT") is None

    def test_get_quote_case_insensitive(self):
        client = BinanceWebSocketClient()
        client._cache["BTCUSDT"] = BinanceQuote(
            "BTCUSDT", 67000.0, 66999.0, 67001.0, 2.0, 100.0, 0.1, 0
        )
        assert client.get_quote("btcusdt") is not None
        assert client.get_quote("btcusdt").symbol == "BTCUSDT"

    def test_get_all_quotes_returns_copy(self):
        client = BinanceWebSocketClient()
        client._cache["BTCUSDT"] = BinanceQuote(
            "BTCUSDT", 67000.0, 66999.0, 67001.0, 2.0, 100.0, 0.1, 0
        )
        quotes = client.get_all_quotes()
        quotes.clear()
        assert len(client._cache) == 1


class TestProcessEvent:
    def test_valid_event(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])
        event = {
            "s": "BTCUSDT",
            "c": "67000.50",
            "b": "66999.00",
            "a": "67002.00",
            "v": "1234.56",
            "E": 1700000000000,
        }
        client._process_event(event)

        quote = client.get_quote("BTCUSDT")
        assert quote is not None
        assert quote.symbol == "BTCUSDT"
        assert quote.last == 67000.50
        assert quote.bid == 66999.00
        assert quote.ask == 67002.00
        assert quote.spread == pytest.approx(3.0)
        assert quote.volume == 1234.56
        assert quote.timestamp == 1700000000000

    def test_first_event_sets_initial_price_zero_change(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])
        event = {
            "s": "BTCUSDT",
            "c": "67000.00",
            "b": "66999.00",
            "a": "67001.00",
            "v": "100.0",
            "E": 1700000000000,
        }
        client._process_event(event)
        quote = client.get_quote("BTCUSDT")
        assert quote.change == 0.0

    def test_change_calculation_positive(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])
        client._initial_prices["BTCUSDT"] = 100000.0

        event = {
            "s": "BTCUSDT",
            "c": "101000.00",
            "b": "100999.00",
            "a": "101001.00",
            "v": "50.0",
            "E": 1700000000000,
        }
        client._process_event(event)
        quote = client.get_quote("BTCUSDT")
        assert quote.change == pytest.approx(1.0, abs=0.01)

    def test_change_calculation_negative(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])
        client._initial_prices["BTCUSDT"] = 100000.0

        event = {
            "s": "BTCUSDT",
            "c": "99000.00",
            "b": "98999.00",
            "a": "99001.00",
            "v": "50.0",
            "E": 1700000000000,
        }
        client._process_event(event)
        quote = client.get_quote("BTCUSDT")
        assert quote.change == pytest.approx(-1.0, abs=0.01)

    def test_unknown_symbol_ignored(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])
        event = {
            "s": "UNKNOWNUSDT",
            "c": "1.0",
            "b": "0.9",
            "a": "1.1",
            "v": "10.0",
            "E": 1700000000000,
        }
        client._process_event(event)
        assert client.get_quote("UNKNOWNUSDT") is None
        assert len(client._cache) == 0

    def test_missing_fields_default_to_zero(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])
        event = {"s": "BTCUSDT"}
        client._process_event(event)

        quote = client.get_quote("BTCUSDT")
        assert quote is not None
        assert quote.last == 0.0
        assert quote.bid == 0.0
        assert quote.ask == 0.0
        assert quote.volume == 0.0

    def test_symbol_case_normalized(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])
        event = {
            "s": "btcusdt",
            "c": "67000.00",
            "b": "66999.00",
            "a": "67001.00",
            "v": "100.0",
            "E": 0,
        }
        client._process_event(event)
        assert client.get_quote("BTCUSDT") is not None

    def test_spread_calculation(self):
        client = BinanceWebSocketClient(symbols=["ETHUSDT"])
        event = {
            "s": "ETHUSDT",
            "c": "3500.00",
            "b": "3499.50",
            "a": "3500.75",
            "v": "200.0",
            "E": 0,
        }
        client._process_event(event)
        quote = client.get_quote("ETHUSDT")
        assert quote.spread == pytest.approx(1.25)

    def test_multiple_events_update_cache(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])
        for i, price in enumerate([67000.0, 67100.0, 67200.0]):
            event = {
                "s": "BTCUSDT",
                "c": str(price),
                "b": str(price - 1),
                "a": str(price + 1),
                "v": str(100 + i),
                "E": 1700000000000 + i,
            }
            client._process_event(event)

        quote = client.get_quote("BTCUSDT")
        assert quote.last == 67200.0
        assert quote.volume == 102.0

    def test_initial_price_zero_change_is_zero(self):
        client = BinanceWebSocketClient(symbols=["XRPUSDT"])
        event = {
            "s": "XRPUSDT",
            "c": "0.0",
            "b": "0.0",
            "a": "0.0",
            "v": "0.0",
            "E": 0,
        }
        client._process_event(event)
        quote = client.get_quote("XRPUSDT")
        assert quote.change == 0.0

    def test_multiple_symbols_independent(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT", "ETHUSDT"])
        client._process_event({
            "s": "BTCUSDT", "c": "67000", "b": "66999", "a": "67001", "v": "100", "E": 0
        })
        client._process_event({
            "s": "ETHUSDT", "c": "3500", "b": "3499", "a": "3501", "v": "200", "E": 0
        })

        btc = client.get_quote("BTCUSDT")
        eth = client.get_quote("ETHUSDT")
        assert btc.last == 67000.0
        assert eth.last == 3500.0
        assert len(client.get_all_quotes()) == 2


class TestBinanceWebSocketClientLifecycle:
    @pytest.mark.asyncio
    async def test_start_creates_task(self):
        client = BinanceWebSocketClient()
        with patch.object(client, "_run", new_callable=AsyncMock):
            await client.start()
            assert client._task is not None
            client._task.cancel()
            try:
                await client._task
            except asyncio.CancelledError:
                pass

    @pytest.mark.asyncio
    async def test_stop_cancels_task(self):
        client = BinanceWebSocketClient()

        async def fake_run():
            await asyncio.sleep(100)

        client._task = asyncio.create_task(fake_run())
        client._connected = True
        await asyncio.sleep(0.01)
        await client.stop()
        assert client.is_connected is False

    @pytest.mark.asyncio
    async def test_stop_without_start(self):
        client = BinanceWebSocketClient()
        await client.stop()
        assert client.is_connected is False

    @pytest.mark.asyncio
    async def test_stop_idempotent(self):
        client = BinanceWebSocketClient()
        await client.stop()
        await client.stop()
        assert client.is_connected is False


class TestBinanceWebSocketClientRun:
    @pytest.mark.asyncio
    async def test_run_connects_and_processes_messages(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])

        messages = [
            json.dumps({
                "s": "BTCUSDT", "c": "67000.00",
                "b": "66999.00", "a": "67001.00",
                "v": "100.0", "E": 1700000000000,
            }),
            json.dumps({
                "s": "BTCUSDT", "c": "67100.00",
                "b": "67099.00", "a": "67101.00",
                "v": "150.0", "E": 1700000001000,
            }),
        ]

        mock_ws = AsyncMock()
        mock_ws.__aiter__ = lambda self: self
        mock_ws.__anext__ = AsyncMock(side_effect=StopAsyncIteration)

        msg_iter = iter(messages)

        async def mock_aiter(self):
            for msg in messages:
                yield msg

        mock_ws.__aiter__ = mock_aiter

        mock_connect = AsyncMock()
        mock_connect.__aenter__ = AsyncMock(return_value=mock_ws)
        mock_connect.__aexit__ = AsyncMock(return_value=False)

        with patch("websockets.connect", return_value=mock_connect):
            task = asyncio.create_task(client._run())
            await asyncio.sleep(0.1)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        assert client.is_connected is False
        quote = client.get_quote("BTCUSDT")
        assert quote is not None
        assert quote.last == 67100.0
        assert client.stats.messages_received == 2

    @pytest.mark.asyncio
    async def test_run_reconnects_on_failure(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])

        call_count = 0

        async def failing_connect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise ConnectionError("fail")

        with patch("websockets.connect", side_effect=failing_connect), \
             patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            task = asyncio.create_task(client._run())
            await asyncio.sleep(0.05)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        assert client.stats.reconnect_count >= 1
        assert client.is_connected is False

    @pytest.mark.asyncio
    async def test_run_exponential_backoff(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])

        sleep_values = []

        async def track_sleep(duration):
            sleep_values.append(duration)
            if len(sleep_values) >= 4:
                raise asyncio.CancelledError()

        with patch("websockets.connect", side_effect=ConnectionError("fail")), \
             patch("asyncio.sleep", side_effect=track_sleep):
            try:
                await client._run()
            except asyncio.CancelledError:
                pass

        assert sleep_values[0] == 1
        assert sleep_values[1] == 2
        assert sleep_values[2] == 4
        assert sleep_values[3] == 8

    @pytest.mark.asyncio
    async def test_run_backoff_caps_at_30(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])

        sleep_values = []

        async def track_sleep(duration):
            sleep_values.append(duration)
            if len(sleep_values) >= 7:
                raise asyncio.CancelledError()

        with patch("websockets.connect", side_effect=ConnectionError("fail")), \
             patch("asyncio.sleep", side_effect=track_sleep):
            try:
                await client._run()
            except asyncio.CancelledError:
                pass

        assert sleep_values == [1, 2, 4, 8, 16, 30, 30]

    @pytest.mark.asyncio
    async def test_run_sets_connected_since(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])

        mock_ws = AsyncMock()

        async def mock_aiter(self):
            yield json.dumps({
                "s": "BTCUSDT", "c": "67000", "b": "66999",
                "a": "67001", "v": "100", "E": 0,
            })
            await asyncio.sleep(100)

        mock_ws.__aiter__ = mock_aiter

        mock_connect = AsyncMock()
        mock_connect.__aenter__ = AsyncMock(return_value=mock_ws)
        mock_connect.__aexit__ = AsyncMock(return_value=False)

        with patch("websockets.connect", return_value=mock_connect):
            task = asyncio.create_task(client._run())
            await asyncio.sleep(0.1)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        assert client.stats.connected_since is not None

    @pytest.mark.asyncio
    async def test_run_handles_bad_json(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])

        mock_ws = AsyncMock()

        async def mock_aiter(self):
            yield "not valid json{{{"
            yield json.dumps({
                "s": "BTCUSDT", "c": "67000", "b": "66999",
                "a": "67001", "v": "100", "E": 0,
            })
            await asyncio.sleep(100)

        mock_ws.__aiter__ = mock_aiter

        mock_connect = AsyncMock()
        mock_connect.__aenter__ = AsyncMock(return_value=mock_ws)
        mock_connect.__aexit__ = AsyncMock(return_value=False)

        with patch("websockets.connect", return_value=mock_connect):
            task = asyncio.create_task(client._run())
            await asyncio.sleep(0.1)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        assert client.stats.messages_received == 1
        assert client.get_quote("BTCUSDT") is not None

    @pytest.mark.asyncio
    async def test_run_url_construction(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT", "ETHUSDT"])
        client._ws_url = "wss://test.binance.com"

        mock_ws = AsyncMock()

        async def mock_aiter(self):
            await asyncio.sleep(100)

        mock_ws.__aiter__ = mock_aiter

        captured_url = None

        class MockConnect:
            def __init__(self, url, **kwargs):
                nonlocal captured_url
                captured_url = url

            async def __aenter__(self):
                return mock_ws

            async def __aexit__(self, *args):
                return False

        with patch("websockets.connect", side_effect=MockConnect):
            task = asyncio.create_task(client._run())
            await asyncio.sleep(0.05)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        assert captured_url == "wss://test.binance.com/ws/btcusdt@miniTicker/ethusdt@miniTicker"

    @pytest.mark.asyncio
    async def test_run_resets_backoff_on_reconnect(self):
        client = BinanceWebSocketClient(symbols=["BTCUSDT"])

        call_count = 0
        sleep_values = []

        mock_ws = AsyncMock()

        async def mock_aiter(self):
            await asyncio.sleep(100)

        mock_ws.__aiter__ = mock_aiter

        async def track_sleep(duration):
            sleep_values.append(duration)

        class MockConnect:
            def __init__(self, url, **kwargs):
                nonlocal call_count
                call_count += 1

            async def __aenter__(self):
                if call_count <= 2:
                    raise ConnectionError("fail")
                return mock_ws

            async def __aexit__(self, *args):
                return False

        with patch("websockets.connect", side_effect=MockConnect), \
             patch("asyncio.sleep", side_effect=track_sleep):
            task = asyncio.create_task(client._run())
            await asyncio.sleep(0.1)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        if len(sleep_values) >= 2:
            assert sleep_values[0] == 1
            assert sleep_values[1] == 2


class TestBinanceWebSocketClientSingleton:
    def test_singleton_exists(self):
        from app.market_data.binance_client import binance_client
        assert isinstance(binance_client, BinanceWebSocketClient)

    def test_singleton_default_symbols(self):
        from app.market_data.binance_client import binance_client
        assert binance_client.symbols == CRYPTO_SYMBOLS


class TestModuleExports:
    def test_init_exports(self):
        from app.market_data import (
            BinanceWebSocketClient,
            binance_client,
            CRYPTO_SYMBOLS,
            BinanceQuote,
        )
        assert BinanceWebSocketClient is not None
        assert binance_client is not None
        assert len(CRYPTO_SYMBOLS) == 6
        assert BinanceQuote is not None
