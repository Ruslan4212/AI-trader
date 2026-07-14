import uuid
from datetime import datetime
from typing import Optional, List
from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
from pydantic import BaseModel

from app.core.database import get_db
from app.core.redis import get_redis
from app.api.ws_manager import manager
from app.trading.engine import get_engine, VirtualExchangeEngine, Order, OrderSide, OrderType

router = APIRouter(tags=["trading"])

class OrderCreate(BaseModel):
    symbol: str
    side: str
    order_type: str = "market"
    quantity: float
    price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None

@router.post("/api/v1/trading/order")
async def create_order(order: OrderCreate, db: AsyncSession = Depends(get_db)):
    engine = await get_engine()
    order.symbol = order.symbol.upper()

    if order.side not in ("buy", "sell"):
        raise HTTPException(400, "side must be 'buy' or 'sell'")
    if order.order_type not in ("market", "limit", "stop_loss", "take_profit", "trailing_stop"):
        raise HTTPException(400, "Invalid order_type")

    if order.order_type == "limit" and order.price is None:
        raise HTTPException(400, "Price required for limit orders")

    side = OrderSide.BUY if order.side == "buy" else OrderSide.SELL
    otype = OrderType(order.order_type)

    trade_order = Order(
        symbol=order.symbol,
        side=side,
        order_type=otype,
        quantity=order.quantity,
        price=order.price or 0.0,
    )

    from app.market_data.binance_client import binance_client
    quote = binance_client.get_quote(order.symbol)
    if quote and quote.last > 0:
        market_price = order.price or quote.last
    else:
        all_quotes = binance_client.get_all_quotes()
        q = all_quotes.get(order.symbol)
        market_price = order.price or (q.last if q and q.last > 0 else BASE_PRICES.get(order.symbol, 100.0))
    result = await engine.execute_order(trade_order, market_price)

    if not result["success"]:
        raise HTTPException(400, result.get("reason", "Order failed"))

    if side == OrderSide.BUY and order.symbol in engine.positions:
        pos = engine.positions[order.symbol]
        if order.stop_loss is not None:
            pos.stop_loss = order.stop_loss
        if order.take_profit is not None:
            pos.take_profit = order.take_profit

    pnl = result.get("pnl")

    await db.execute(
        text("""
            INSERT INTO trades (id, symbol, side, order_type, quantity, price, commission, slippage, pnl, status, opened_at)
            VALUES (:id, :symbol, :side, :order_type, :quantity, :price, :commission, :slippage, :pnl, 'open', :opened_at)
        """),
        {
            "id": result["trade_id"],
            "symbol": order.symbol,
            "side": order.side,
            "order_type": order.order_type,
            "quantity": result["quantity"],
            "price": result["execution_price"],
            "commission": result["commission"],
            "slippage": result["slippage"],
            "pnl": pnl,
            "opened_at": datetime.utcnow(),
        }
    )
    await db.commit()

    await manager.broadcast("market", {
        "type": "order_update",
        "data": {
            "id": result["trade_id"],
            "symbol": order.symbol,
            "side": order.side,
            "quantity": result["quantity"],
            "price": result["execution_price"],
            "status": "filled",
        }
    })

    try:
        r = await get_redis()
        ic_val = await r.get('initial_capital')
        ic = float(ic_val) if ic_val else engine.equity
    except Exception:
        ic = engine.equity

    await manager.broadcast("market", {
        "type": "portfolio_update",
        "data": {
            "total_equity": round(engine.equity, 2),
            "cash_balance": round(engine.cash, 2),
            "open_pnl": sum(p.pnl for p in engine.positions.values()),
            "initial_capital": round(ic, 2),
            "positions": [
                {"symbol": p.symbol, "quantity": p.quantity, "avg_entry": p.avg_entry,
                 "current_price": p.current_price, "pnl": p.pnl,
                 "stop_loss": p.stop_loss, "take_profit": p.take_profit}
                for p in engine.positions.values()
            ],
        }
    })

    return {"success": True, "trade_id": result["trade_id"], "execution_price": result["execution_price"]}

@router.post("/api/v1/trading/close-all")
async def close_all_positions(db: AsyncSession = Depends(get_db)):
    engine = await get_engine()
    results = []
    for sym, pos in list(engine.positions.items()):
        order_obj = Order(symbol=sym, side=OrderSide.SELL, order_type=OrderType.MARKET, quantity=pos.quantity)
        result = await engine.execute_order(order_obj, pos.current_price)
        if result["success"]:
            await db.execute(
                text("""
                    INSERT INTO trades (id, symbol, side, order_type, quantity, price, commission, slippage, pnl, status, opened_at)
                    VALUES (:id, :symbol, :side, :order_type, :quantity, :price, :commission, :slippage, :pnl, :status, :opened_at)
                """),
                {"id": result["trade_id"], "symbol": sym, "side": "sell", "order_type": "market",
                 "quantity": result["quantity"], "price": result["execution_price"],
                 "commission": result.get("commission", 0), "slippage": result.get("slippage", 0),
                 "pnl": result.get("pnl"), "status": "closed", "opened_at": datetime.utcnow()}
            )
            results.append({"symbol": sym, "pnl": result.get("pnl"), "execution_price": result["execution_price"]})
    await db.commit()
    return {"success": True, "closed": results, "equity": round(engine.equity, 2), "cash": round(engine.cash, 2)}

@router.delete("/api/v1/trading/order/{order_id}")
async def cancel_order(order_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        text("UPDATE trades SET status = 'cancelled', closed_at = :closed_at WHERE id = :id AND status = 'open' RETURNING id"),
        {"id": order_id, "closed_at": datetime.utcnow()}
    )
    await db.commit()
    row = result.fetchone()
    if not row:
        raise HTTPException(404, "Order not found or already closed")
    return {"success": True, "order_id": order_id, "status": "cancelled"}

@router.get("/api/v1/trading/orders")
async def list_orders(status: Optional[str] = None, db: AsyncSession = Depends(get_db)):
    query = "SELECT id, symbol, side, order_type, quantity, price, pnl, status, opened_at, closed_reason, closed_at FROM trades WHERE 1=1"
    params = {}
    if status:
        query += " AND status = :status"
        params["status"] = status
    query += " ORDER BY opened_at DESC"

    result = await db.execute(text(query), params)
    rows = result.fetchall()
    return [
        {
            "id": str(row[0]),
            "symbol": row[1],
            "side": row[2],
            "order_type": row[3],
            "quantity": row[4],
            "price": float(row[5]) if row[5] else 0,
            "pnl": float(row[6]) if row[6] else None,
            "status": row[7],
            "openedAt": row[8].isoformat() if hasattr(row[8], 'isoformat') else str(row[8]),
            "closed_reason": row[9] if row[9] else None,
            "closed_at": row[10].isoformat() if row[10] and hasattr(row[10], 'isoformat') else (str(row[10]) if row[10] else None),
        }
        for row in rows
    ]

@router.get("/api/v1/trading/trades")
async def list_trades(
    status: Optional[str] = None,
    symbol: Optional[str] = None,
    from_date: Optional[str] = Query(None, alias="from"),
    to_date: Optional[str] = Query(None, alias="to"),
    db: AsyncSession = Depends(get_db),
):
    query = "SELECT id, symbol, side, order_type, quantity, price, commission, slippage, pnl, status, opened_at, closed_at, closed_reason FROM trades WHERE 1=1"
    params = {}
    if status:
        query += " AND status = :status"
        params["status"] = status
    if symbol:
        query += " AND symbol = :symbol"
        params["symbol"] = symbol.upper()
    if from_date:
        query += " AND opened_at >= :from_date"
        params["from_date"] = from_date
    if to_date:
        query += " AND opened_at <= :to_date"
        params["to_date"] = to_date
    query += " ORDER BY opened_at DESC"

    result = await db.execute(text(query), params)
    rows = result.fetchall()
    return [
        {
            "id": str(row[0]),
            "symbol": row[1],
            "side": row[2],
            "order_type": row[3],
            "quantity": row[4],
            "price": float(row[5]) if row[5] else 0,
            "commission": float(row[6]) if row[6] else 0,
            "slippage": float(row[7]) if row[7] else 0,
            "pnl": float(row[8]) if row[8] else None,
            "status": row[9],
            "opened_at": row[10].isoformat() if hasattr(row[10], 'isoformat') else str(row[10]),
            "closed_at": row[11].isoformat() if row[11] and hasattr(row[11], 'isoformat') else (str(row[11]) if row[11] else None),
            "closed_reason": row[12] if row[12] else None,
        }
        for row in rows
    ]

@router.websocket("/ws/orders")
async def orders_websocket(websocket: WebSocket):
    await manager.connect(websocket, "orders")
    try:
        while True:
            data = await websocket.receive_text()
            await websocket.send_json({"type": "pong", "data": "connected"})
    except WebSocketDisconnect:
        manager.disconnect(websocket, "orders")

from app.market_data.data_loader import BASE_PRICES
