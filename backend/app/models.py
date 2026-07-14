import uuid
from datetime import datetime
from sqlalchemy import Column, String, Integer, BigInteger, Numeric, DateTime, ForeignKey, Text, Enum as SAEnum, JSON
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column
from app.core.database import Base
from decimal import Decimal
import enum

class TradeStatus(str, enum.Enum):
    OPEN = "open"
    CLOSED = "closed"
    CANCELLED = "cancelled"

class TradeSide(str, enum.Enum):
    BUY = "buy"
    SELL = "sell"

class OrderType(str, enum.Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    TRAILING_STOP = "trailing_stop"

class OHLCV1Min(Base):
    __tablename__ = "ohlcv_1min"
    __table_args__ = {"extend_existing": True}

    time = mapped_column(DateTime(timezone=True), primary_key=True)
    symbol = mapped_column(String(20), primary_key=True)
    open = mapped_column(Numeric(12, 2))
    high = mapped_column(Numeric(12, 2))
    low = mapped_column(Numeric(12, 2))
    close = mapped_column(Numeric(12, 2))
    volume = mapped_column(BigInteger)

class OHLCVDaily(Base):
    __tablename__ = "ohlcv_daily"
    __table_args__ = {"extend_existing": True}

    time = mapped_column(DateTime(timezone=True), primary_key=True)
    symbol = mapped_column(String(20), primary_key=True)
    open = mapped_column(Numeric(12, 2))
    high = mapped_column(Numeric(12, 2))
    low = mapped_column(Numeric(12, 2))
    close = mapped_column(Numeric(12, 2))
    volume = mapped_column(BigInteger)

class Tick(Base):
    __tablename__ = "ticks"
    __table_args__ = {"extend_existing": True}

    time = mapped_column(DateTime(timezone=True), primary_key=True)
    symbol = mapped_column(String(20), primary_key=True)
    price = mapped_column(Numeric(12, 2))
    quantity = mapped_column(BigInteger)
    direction = mapped_column(String(4))

class OrderBook(Base):
    __tablename__ = "orderbook"
    __table_args__ = {"extend_existing": True}

    time = mapped_column(DateTime(timezone=True), primary_key=True)
    symbol = mapped_column(String(20), primary_key=True)
    side = mapped_column(String(4), primary_key=True)
    price = mapped_column(Numeric(12, 2), primary_key=True)
    volume = mapped_column(BigInteger)
    level = mapped_column(Integer, primary_key=True)

class Trade(Base):
    __tablename__ = "trades"
    __table_args__ = {"extend_existing": True}

    id = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    symbol = mapped_column(String(20), nullable=False)
    side = mapped_column(String(4), nullable=False)
    order_type = mapped_column(String(10), nullable=False)
    quantity = mapped_column(Integer, nullable=False)
    price = mapped_column(Numeric(12, 2), nullable=False)
    commission = mapped_column(Numeric(12, 2), default=0)
    slippage = mapped_column(Numeric(12, 2), default=0)
    pnl = mapped_column(Numeric(12, 2), nullable=True)
    opened_at = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    closed_at = mapped_column(DateTime(timezone=True), nullable=True)
    closed_reason = mapped_column(String(20), nullable=True)
    ai_confidence = mapped_column(Numeric(5, 2), nullable=True)
    ai_reasoning = mapped_column(JSON, nullable=True)
    status = mapped_column(String(20), default="open")

class PortfolioSnapshot(Base):
    __tablename__ = "portfolio_snapshots"
    __table_args__ = {"extend_existing": True}

    time = mapped_column(DateTime(timezone=True), primary_key=True)
    total_equity = mapped_column(Numeric(12, 2), nullable=False)
    cash_balance = mapped_column(Numeric(12, 2), nullable=False)
    open_pnl = mapped_column(Numeric(12, 2), default=0)
    daily_return = mapped_column(Numeric(6, 4), nullable=True)

class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = {"extend_existing": True}

    time = mapped_column(DateTime(timezone=True), primary_key=True)
    symbol = mapped_column(String(20), primary_key=True)
    model_version = mapped_column(String(20), nullable=True)
    prediction = mapped_column(Numeric(5, 2), nullable=True)
    volatility = mapped_column(Numeric(5, 2), nullable=True)
    market_regime = mapped_column(String(20), nullable=True)
    features_used = mapped_column(JSON, nullable=True)
