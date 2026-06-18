-- Enable TimescaleDB
CREATE EXTENSION IF NOT EXISTS timescaledb;

-- OHLCV 1-minute
CREATE TABLE ohlcv_1min (
    time        TIMESTAMPTZ NOT NULL,
    symbol      VARCHAR(20) NOT NULL,
    open        DECIMAL(12,2),
    high        DECIMAL(12,2),
    low         DECIMAL(12,2),
    close       DECIMAL(12,2),
    volume      BIGINT
);
SELECT create_hypertable('ohlcv_1min', 'time');

-- OHLCV daily
CREATE TABLE ohlcv_daily (
    time        TIMESTAMPTZ NOT NULL,
    symbol      VARCHAR(20) NOT NULL,
    open        DECIMAL(12,2),
    high        DECIMAL(12,2),
    low         DECIMAL(12,2),
    close       DECIMAL(12,2),
    volume      BIGINT
);
SELECT create_hypertable('ohlcv_daily', 'time');

-- Ticks
CREATE TABLE ticks (
    time        TIMESTAMPTZ NOT NULL,
    symbol      VARCHAR(20) NOT NULL,
    price       DECIMAL(12,2),
    quantity    BIGINT,
    direction   VARCHAR(4)
);
SELECT create_hypertable('ticks', 'time');

-- Order book snapshots
CREATE TABLE orderbook (
    time        TIMESTAMPTZ NOT NULL,
    symbol      VARCHAR(20) NOT NULL,
    side        VARCHAR(4),
    price       DECIMAL(12,2),
    volume      BIGINT,
    level       INT
);
SELECT create_hypertable('orderbook', 'time');

-- Trades
CREATE TABLE trades (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    symbol          VARCHAR(20) NOT NULL,
    side            VARCHAR(4) NOT NULL,
    order_type      VARCHAR(10) NOT NULL,
    quantity        INT NOT NULL,
    price           DECIMAL(12,2) NOT NULL,
    commission      DECIMAL(12,2) DEFAULT 0,
    slippage        DECIMAL(12,2) DEFAULT 0,
    pnl             DECIMAL(12,2),
    opened_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    closed_at       TIMESTAMPTZ,
    ai_confidence   DECIMAL(5,2),
    ai_reasoning    JSONB,
    status          VARCHAR(20) DEFAULT 'open'
);

-- Portfolio snapshots
CREATE TABLE portfolio_snapshots (
    time            TIMESTAMPTZ NOT NULL,
    total_equity    DECIMAL(12,2) NOT NULL,
    cash_balance    DECIMAL(12,2) NOT NULL,
    open_pnl        DECIMAL(12,2) DEFAULT 0,
    daily_return    DECIMAL(6,4)
);
SELECT create_hypertable('portfolio_snapshots', 'time');

-- Predictions
CREATE TABLE predictions (
    time            TIMESTAMPTZ NOT NULL,
    symbol          VARCHAR(20) NOT NULL,
    model_version   VARCHAR(20),
    prediction      DECIMAL(5,2),
    volatility      DECIMAL(5,2),
    market_regime   VARCHAR(20),
    features_used   JSONB
);
SELECT create_hypertable('predictions', 'time');

-- Indexes
CREATE INDEX idx_ohlcv_1min_symbol ON ohlcv_1min (symbol, time DESC);
CREATE INDEX idx_ohlcv_daily_symbol ON ohlcv_daily (symbol, time DESC);
CREATE INDEX idx_ticks_symbol ON ticks (symbol, time DESC);
CREATE INDEX idx_trades_status ON trades (status);
CREATE INDEX idx_trades_symbol ON trades (symbol, opened_at DESC);
