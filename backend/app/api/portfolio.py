from datetime import datetime, timedelta
from typing import Optional
from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.api.ws_manager import manager
from app.portfolio.portfolio import PortfolioEngine

router = APIRouter(tags=["portfolio"])
portfolio_engine = PortfolioEngine()

@router.get("/api/v1/portfolio")
async def get_portfolio(db: AsyncSession = Depends(get_db)):
    state = await portfolio_engine.get_current_state(db)
    return state

@router.get("/api/v1/portfolio/history")
async def get_portfolio_history(
    days: int = Query(default=365, ge=1, le=3650),
    db: AsyncSession = Depends(get_db),
):
    history = await portfolio_engine.get_equity_curve(db, days)
    return {"days": days, "data": history}

@router.get("/api/v1/portfolio/metrics")
async def get_portfolio_metrics(db: AsyncSession = Depends(get_db)):
    metrics = await portfolio_engine.calculate_metrics(db)
    return metrics

@router.get("/api/v1/portfolio/trades-stats")
async def get_trades_stats(db: AsyncSession = Depends(get_db)):
    """Detailed per-trade and per-symbol PnL statistics."""
    stats = await portfolio_engine.get_trades_stats(db)
    return stats

@router.websocket("/ws/portfolio")
async def portfolio_websocket(websocket: WebSocket):
    await manager.connect(websocket, "portfolio")
    try:
        while True:
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket, "portfolio")
    except Exception:
        manager.disconnect(websocket, "portfolio")
