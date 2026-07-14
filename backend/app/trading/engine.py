import uuid
from datetime import datetime
from decimal import Decimal
from typing import Optional, Dict, List
from dataclasses import dataclass, field
from enum import Enum
import asyncio
import json
import logging
from app.core.redis import get_redis
from app.core.database import async_session_factory
from app.models import Trade
from sqlalchemy import text
from app.core.config import settings

logger = logging.getLogger(__name__)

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
    quantity: float = 0.0
    filled_quantity: float = 0.0
    price: float = 0.0
    stop_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    trailing_activation: float = 0.0
    trailing_distance: float = 0.0
    created_at: datetime = field(default_factory=datetime.utcnow)
    status: str = "active"

@dataclass
class Position:
    symbol: str = ""
    quantity: float = 0.0
    avg_entry: float = 0.0
    current_price: float = 0.0
    pnl: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    trailing_stop_high: float = 0.0
    trailing_distance: float = 0.0
    trade_id: str = ""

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
        self._last_trading_day = None

    @property
    def equity(self) -> float:
        pos_value = sum(p.quantity * p.current_price for p in self.positions.values())
        return self.cash + pos_value

    def _calculate_slippage(self, market_price: float, spread: float,
                           order_size: float, avg_volume: int) -> float:
        liquidity_impact = (order_size / max(avg_volume, 1)) * spread * 2
        size_impact = max(0.0, (order_size / 1000 - 1)) * 0.001
        return market_price * (spread / 2 + liquidity_impact + size_impact)

    def _calculate_commission(self, price: float, quantity: int) -> float:
        amount = price * quantity
        comm = amount * self.commission_rate
        return max(comm, self.min_commission)

    async def _persist_initial_capital(self):
        try:
            r = await get_redis()
            exists = await r.exists('initial_capital')
            if not exists:
                await r.set('initial_capital', str(self.equity))
        except Exception:
            pass

    async def execute_order(self, order: Order, market_price: float,
                           spread: float = 0.001, avg_volume: int = 1000000) -> dict:
        # Reset daily PnL at UTC midnight
        today = datetime.utcnow().date()
        if self._last_trading_day is not None and self._last_trading_day != today:
            self.daily_pnl = 0.0
        self._last_trading_day = today

        equity_val = self.cash + sum(p.quantity * p.current_price for p in self.positions.values())
        if self.daily_pnl < 0 and abs(self.daily_pnl) > self.max_daily_loss_pct * max(equity_val, 0):
            return {"success": False, "reason": "daily_loss_limit_reached"}

        trade_id = str(uuid.uuid4())
        pnl = None
        closed_reason = None

        # Position size limit — only apply when INCREASING or opening a position
        existing = self.positions.get(order.symbol)
        is_reduce = (
            existing is not None and
            ((order.side == OrderSide.SELL and existing.quantity > 0) or
             (order.side == OrderSide.BUY and existing.quantity < 0))
        )
        if not is_reduce:
            total_value = max(self.equity, 0)
            order_value = market_price * abs(order.quantity)
            if order_value > total_value * self.max_position_pct and total_value > 0:
                max_qty = (total_value * self.max_position_pct) / market_price
                if max_qty <= 0:
                    return {"success": False, "reason": "position_limit_exceeded"}
                order.quantity = max_qty

        slippage = self._calculate_slippage(market_price, spread, order.quantity, avg_volume)
        exec_price = market_price + slippage if order.side == OrderSide.BUY else market_price - slippage
        commission = self._calculate_commission(exec_price, order.quantity)

        existing = self.positions.get(order.symbol)

        if order.side == OrderSide.BUY:
            buy_cost = exec_price * order.quantity + commission
            # Cap to available cash when no position exists to cover
            if existing is None and buy_cost > self.cash and self.cash > 0:
                affordable = self.cash / (exec_price + commission / order.quantity)
                if affordable <= 0:
                    return {"success": False, "reason": "insufficient_funds"}
                order.quantity = affordable
                buy_cost = exec_price * order.quantity + commission

            self.cash -= buy_cost

            if existing is None:
                # Open LONG
                self.positions[order.symbol] = Position(
                    symbol=order.symbol, quantity=order.quantity,
                    avg_entry=exec_price, current_price=exec_price,
                    stop_loss=order.stop_loss, take_profit=order.take_profit,
                    trade_id=trade_id,
                )
            elif existing.quantity >= 0:
                # Add to LONG
                total_qty = existing.quantity + order.quantity
                existing.avg_entry = (existing.avg_entry * existing.quantity + exec_price * order.quantity) / total_qty
                existing.quantity = total_qty
            else:
                # Close/reduce SHORT (existing qty < 0)
                close_qty = min(order.quantity, abs(existing.quantity))
                pnl = round((existing.avg_entry - exec_price) * close_qty - commission, 2)
                self.daily_pnl += pnl
                existing.quantity += order.quantity
                if existing.quantity >= 0:
                    if existing.quantity == 0:
                        del self.positions[order.symbol]
                    else:
                        existing.avg_entry = exec_price
                    if order.order_type == OrderType.STOP_LOSS:
                        closed_reason = 'SL'
                    elif order.order_type == OrderType.TAKE_PROFIT:
                        closed_reason = 'TP'
                    else:
                        closed_reason = 'CLOSE'
                    await self._persist_initial_capital()

        else:  # SELL
            self.cash += exec_price * order.quantity - commission

            if existing is None:
                # Open SHORT
                self.positions[order.symbol] = Position(
                    symbol=order.symbol, quantity=-order.quantity,
                    avg_entry=exec_price, current_price=exec_price,
                    stop_loss=order.stop_loss, take_profit=order.take_profit,
                    trade_id=trade_id,
                )
            elif existing.quantity > 0:
                # Close/reduce LONG
                close_qty = min(order.quantity, existing.quantity)
                pnl = round((exec_price - existing.avg_entry) * close_qty - commission, 2)
                self.daily_pnl += pnl
                existing.quantity -= order.quantity
                if existing.quantity <= 0:
                    if existing.quantity < 0:
                        existing.avg_entry = exec_price
                    else:
                        del self.positions[order.symbol]
                if order.order_type == OrderType.STOP_LOSS:
                    closed_reason = 'SL'
                elif order.order_type == OrderType.TAKE_PROFIT:
                    closed_reason = 'TP'
                elif order.order_type == OrderType.TRAILING_STOP:
                    closed_reason = 'TRAILING'
                else:
                    closed_reason = 'CLOSE'
                await self._persist_initial_capital()
            else:
                # Add to SHORT (existing qty <= 0)
                abs_old = abs(existing.quantity)
                existing.avg_entry = (existing.avg_entry * abs_old + exec_price * order.quantity) / (abs_old + order.quantity)
                existing.quantity -= order.quantity

        self.trade_history.append({
            "id": trade_id, "symbol": order.symbol, "side": order.side.value,
            "order_type": order.order_type.value, "quantity": order.quantity,
            "price": exec_price, "commission": commission, "slippage": slippage,
            "pnl": pnl, "opened_at": datetime.utcnow().isoformat(),
        })
        order.status = "filled"
        order.filled_quantity = order.quantity
        return {
            "success": True, "trade_id": trade_id, "execution_price": exec_price,
            "quantity": order.quantity, "commission": commission, "slippage": slippage,
            "pnl": pnl, "closed_reason": closed_reason,
        }

    async def update_positions(self, market_prices: Dict[str, float], on_close: Optional[callable] = None):
        for symbol, pos in list(self.positions.items()):
            if symbol in market_prices:
                pos.current_price = market_prices[symbol]
            else:
                logger.debug(f"update_positions: {symbol} not in market_prices")

            if pos.current_price > pos.trailing_stop_high:
                pos.trailing_stop_high = pos.current_price

            close_side = OrderSide.SELL if pos.quantity > 0 else OrderSide.BUY

            sl = pos.stop_loss or 0
            if sl > 0:
                hit = (pos.quantity > 0 and pos.current_price <= sl) or \
                      (pos.quantity < 0 and pos.current_price >= sl)
                if hit:
                    order = Order(symbol=symbol, side=close_side, order_type=OrderType.STOP_LOSS, quantity=abs(pos.quantity))
                    close_result = await self.execute_order(order, market_prices.get(symbol, pos.current_price))
                    if on_close and close_result.get("success"):
                        await on_close(pos.trade_id, close_result)
                    logger.info(f"SL hit: {symbol} at {pos.current_price:.4f}")
                    continue

            tp = pos.take_profit or 0
            if tp > 0:
                hit = (pos.quantity > 0 and pos.current_price >= tp) or \
                      (pos.quantity < 0 and pos.current_price <= tp)
                if hit:
                    order = Order(symbol=symbol, side=close_side, order_type=OrderType.TAKE_PROFIT, quantity=abs(pos.quantity))
                    close_result = await self.execute_order(order, market_prices.get(symbol, pos.current_price))
                    if on_close and close_result.get("success"):
                        await on_close(pos.trade_id, close_result)
                    logger.info(f"TP hit: {symbol} at {pos.current_price:.4f}")
                    continue

                if pos.trailing_stop_high > 0:
                    trailing_stop = pos.trailing_stop_high * (1 - pos.trailing_distance / 100)
                    if pos.current_price <= trailing_stop:
                        order = Order(symbol=symbol, side=OrderSide.SELL, order_type=OrderType.TRAILING_STOP, quantity=pos.quantity)
                        close_result = await self.execute_order(order, market_prices[symbol])
                        if on_close and close_result.get("success"):
                            await on_close(pos.trade_id, close_result)
                        continue

    def get_metrics(self) -> dict:
        pos_value = sum(p.quantity * p.current_price for p in self.positions.values())
        return {
            "total_equity": round(self.cash + pos_value, 2),
            "cash_balance": round(self.cash, 2),
            "open_positions": len(self.positions),
            "total_trades": len(self.trade_history),
        }

    async def execute_ml_signal(self, signal: Dict, current_price: float) -> Dict:
        """
        Execute a trade based on ML signal.
        
        Args:
            signal: ML signal dict with 'symbol', 'signal', 'confidence', 'predicted_return'
            current_price: Current market price
            
        Returns:
            Execution result dict
        """
        from app.ml.ml_trading_service import ml_trading_service
        
        if not ml_trading_service.auto_trade_enabled:
            return {"success": False, "reason": "auto_trade_disabled"}
        
        symbol = signal.get("symbol")
        ml_signal = signal.get("signal", "HOLD")
        confidence = signal.get("confidence", 0) / 100.0
        
        if ml_signal == "HOLD" or confidence < ml_trading_service.min_confidence:
            return {"success": False, "reason": "signal_below_threshold"}
        
        # Calculate position size based on confidence and risk
        base_position_pct = 0.10  # 10% of equity per trade
        position_pct = base_position_pct * (confidence / ml_trading_service.min_confidence)
        position_pct = min(position_pct, self.max_position_pct)
        
        # Calculate quantity
        position_value = self.equity * position_pct
        quantity = position_value / current_price
        
        if quantity <= 0:
            return {"success": False, "reason": "position_too_small"}
        
        # Determine order side
        side = OrderSide.BUY if ml_signal == "BUY" else OrderSide.SELL
        
        # Check if we need to close opposite position first
        if symbol in self.positions:
            pos = self.positions[symbol]
            if side == OrderSide.SELL and pos.quantity > 0:
                # Close long position
                close_order = Order(
                    symbol=symbol,
                    side=OrderSide.SELL,
                    order_type=OrderType.MARKET,
                    quantity=pos.quantity,
                )
                close_result = await self.execute_order(close_order, current_price)
                logger.info(f"ML auto-trade: closed long {symbol}, result={close_result}")
            elif side == OrderSide.BUY and pos.quantity < 0:
                # Close short position (if shorting supported)
                pass
        
        # Open new position
        order = Order(
            symbol=symbol,
            side=side,
            order_type=OrderType.MARKET,
            quantity=quantity,
        )
        
        result = await self.execute_order(order, current_price)
        
        if result["success"]:
            logger.info(
                f"ML auto-trade: {side.value} {quantity} {symbol} @ {current_price:.2f}, "
                f"confidence={confidence:.2f}, predicted_return={signal.get('predicted_return', 0):+.3f}%"
            )
        
        return result

engine: VirtualExchangeEngine = None

async def get_engine() -> VirtualExchangeEngine:
    global engine
    if engine is None:
        engine = VirtualExchangeEngine(initial_capital=20000.0)
    return engine
