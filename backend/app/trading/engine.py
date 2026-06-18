import uuid
from datetime import datetime
from decimal import Decimal
from typing import Optional, Dict, List
from dataclasses import dataclass, field
from enum import Enum
import asyncio
import json
from app.core.redis import get_redis
from app.core.database import async_session_factory
from app.models import Trade
from sqlalchemy import text

class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"

class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    TRAILING_STOP = "trailing_stop"

@dataclass
class Order:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str = ""
    side: OrderSide = OrderSide.BUY
    order_type: OrderType = OrderType.MARKET
    quantity: int = 0
    filled_quantity: int = 0
    price: float = 0.0
    stop_price: float = 0.0
    trailing_activation: float = 0.0
    trailing_distance: float = 0.0
    created_at: datetime = field(default_factory=datetime.utcnow)
    status: str = "active"

@dataclass
class Position:
    symbol: str = ""
    quantity: int = 0
    avg_entry: float = 0.0
    current_price: float = 0.0
    pnl: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    trailing_stop_high: float = 0.0

class VirtualExchangeEngine:
    def __init__(self, initial_capital: float = 20000.0):
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        self.orders: Dict[str, Order] = {}
        self.trade_history: List[dict] = []
        self.commission_rate = 0.0005
        self.min_commission = 0.04
        self.max_daily_loss_pct = 0.05
        self.max_position_pct = 0.30
        self.risk_per_trade_pct = 0.02
        self.daily_pnl = 0.0
        self.trading_day = None

    @property
    def equity(self) -> float:
        pos_value = sum(p.quantity * p.current_price for p in self.positions.values())
        return self.cash + pos_value

    def _calculate_slippage(self, market_price: float, spread: float,
                           order_size: int, avg_volume: int) -> float:
        liquidity_impact = (order_size / max(avg_volume, 1)) * spread * 2
        size_impact = max(0, (order_size / 1000 - 1)) * 0.001
        return market_price * (spread / 2 + liquidity_impact + size_impact)

    def _calculate_commission(self, price: float, quantity: int) -> float:
        amount = price * quantity
        comm = amount * self.commission_rate
        return max(comm, self.min_commission)

    async def execute_order(self, order: Order, market_price: float,
                           spread: float = 0.001, avg_volume: int = 1000000) -> dict:
        if self.daily_pnl <= -self.max_daily_loss_pct * (self.cash + sum(
            p.quantity * p.current_price for p in self.positions.values())):
            return {"success": False, "reason": "daily_loss_limit_reached"}

        if order.side == OrderSide.BUY:
            total_value = self.equity
            order_value = market_price * order.quantity
            if order_value > total_value * self.max_position_pct:
                max_qty = int((total_value * self.max_position_pct) / market_price)
                if max_qty <= 0:
                    return {"success": False, "reason": "position_limit_exceeded"}
                order.quantity = max_qty

        slippage = self._calculate_slippage(market_price, spread, order.quantity, avg_volume)
        if order.side == OrderSide.BUY:
            exec_price = market_price + slippage
        else:
            exec_price = market_price - slippage

        commission = self._calculate_commission(exec_price, order.quantity)

        if order.side == OrderSide.BUY:
            total_cost = exec_price * order.quantity + commission
            if total_cost > self.cash:
                affordable = int(self.cash / (exec_price + commission / order.quantity))
                if affordable <= 0:
                    return {"success": False, "reason": "insufficient_funds"}
                order.quantity = affordable
                total_cost = exec_price * order.quantity + commission

        if order.side == OrderSide.BUY:
            self.cash -= total_cost
            if order.symbol in self.positions:
                pos = self.positions[order.symbol]
                total_qty = pos.quantity + order.quantity
                pos.avg_entry = (pos.avg_entry * pos.quantity + exec_price * order.quantity) / total_qty
                pos.quantity = total_qty
            else:
                self.positions[order.symbol] = Position(
                    symbol=order.symbol,
                    quantity=order.quantity,
                    avg_entry=exec_price,
                    current_price=exec_price
                )
        else:
            if order.symbol not in self.positions or self.positions[order.symbol].quantity < order.quantity:
                return {"success": False, "reason": "insufficient_shares"}
            pos = self.positions[order.symbol]
            pos.quantity -= order.quantity
            self.cash += exec_price * order.quantity - commission

            if pos.quantity <= 0:
                del self.positions[order.symbol]

        trade_id = str(uuid.uuid4())
        self.trade_history.append({
            "id": trade_id,
            "symbol": order.symbol,
            "side": order.side.value,
            "order_type": order.order_type.value,
            "quantity": order.quantity,
            "price": exec_price,
            "commission": commission,
            "slippage": slippage,
            "opened_at": datetime.utcnow().isoformat(),
        })

        order.status = "filled"
        order.filled_quantity = order.quantity

        return {
            "success": True,
            "trade_id": trade_id,
            "execution_price": exec_price,
            "quantity": order.quantity,
            "commission": commission,
            "slippage": slippage,
        }

    async def update_positions(self, market_prices: Dict[str, float]):
        for symbol, pos in list(self.positions.items()):
            if symbol in market_prices:
                pos.current_price = market_prices[symbol]

                if pos.current_price > pos.trailing_stop_high:
                    pos.trailing_stop_high = pos.current_price

                if pos.stop_loss > 0 and pos.current_price <= pos.stop_loss:
                    order = Order(symbol=symbol, side=OrderSide.SELL, order_type=OrderType.STOP_LOSS, quantity=pos.quantity)
                    await self.execute_order(order, market_prices[symbol])
                    continue

                if pos.take_profit > 0 and pos.current_price >= pos.take_profit:
                    order = Order(symbol=symbol, side=OrderSide.SELL, order_type=OrderType.TAKE_PROFIT, quantity=pos.quantity)
                    await self.execute_order(order, market_prices[symbol])
                    continue

                if pos.trailing_stop_high > 0:
                    trailing_stop = pos.trailing_stop_high * (1 - pos.trailing_distance / 100)
                    if pos.current_price <= trailing_stop:
                        order = Order(symbol=symbol, side=OrderSide.SELL, order_type=OrderType.TRAILING_STOP, quantity=pos.quantity)
                        await self.execute_order(order, market_prices[symbol])
                        continue

    def get_metrics(self) -> dict:
        pos_value = sum(p.quantity * p.current_price for p in self.positions.values())
        return {
            "total_equity": round(self.cash + pos_value, 2),
            "cash_balance": round(self.cash, 2),
            "open_positions": len(self.positions),
            "total_trades": len(self.trade_history),
        }

engine: VirtualExchangeEngine = None

async def get_engine() -> VirtualExchangeEngine:
    global engine
    if engine is None:
        engine = VirtualExchangeEngine(initial_capital=20000.0)
    return engine
