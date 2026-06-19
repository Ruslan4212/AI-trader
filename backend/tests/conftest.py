import pytest


@pytest.fixture(autouse=True)
def _patch_settings(monkeypatch):
    monkeypatch.setenv("BINANCE_WS_URL", "wss://test.binance.com")
