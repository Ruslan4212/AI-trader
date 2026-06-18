import numpy as np
from decimal import Decimal
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from app.core.database import async_session_factory
from app.models import Trade, PortfolioSnapshot
from sqlalchemy import text, select
from sqlalchemy.ext.asyncio import AsyncSession

class PortfolioEngine:
    def __init__(self, initial_capital: float = 20000.0):
        self.initial_capital = initial_capital

    async def get_current_state(self, session: AsyncSession) -> dict:
        result = await session.execute(
            text("SELECT total_equity, cash_balance, open_pnl FROM portfolio_snapshots ORDER BY time DESC LIMIT 1")
        )
        row = result.fetchone()
        if row:
            return {
                "total_equity": float(row[0]),
                "cash_balance": float(row[1]),
                "open_pnl": float(row[2]),
                "initial_capital": self.initial_capital,
            }
        return {
            "total_equity": self.initial_capital,
            "cash_balance": self.initial_capital,
            "open_pnl": 0.0,
            "initial_capital": self.initial_capital,
        }

    async def get_equity_curve(self, session: AsyncSession, days: int = 365) -> List[dict]:
        result = await session.execute(
            text("""
                SELECT time, total_equity, cash_balance, daily_return
                FROM portfolio_snapshots
                WHERE time >= NOW() - INTERVAL :days DAY
                ORDER BY time ASC
            """),
            {"days": days}
        )
        return [
            {
                "time": row[0].isoformat() if hasattr(row[0], 'isoformat') else str(row[0]),
                "total_equity": float(row[1]),
                "cash_balance": float(row[2]),
                "daily_return": float(row[3]) if row[3] else 0,
            }
            for row in result.fetchall()
        ]

    async def calculate_metrics(self, session: AsyncSession) -> dict:
        result = await session.execute(
            text("SELECT total_equity FROM portfolio_snapshots ORDER BY time ASC")
        )
        rows = result.fetchall()
        if len(rows) < 2:
            return {"error": "Not enough data"}

        equity_curve = [float(r[0]) for r in rows]
        returns = np.diff(equity_curve) / equity_curve[:-1]

        trades_result = await session.execute(
            text("SELECT pnl FROM trades WHERE status = 'closed' AND pnl IS NOT NULL")
        )
        pnls = [float(r[0]) for r in trades_result.fetchall()]
        winning_trades = [p for p in pnls if p > 0]

        total_return = (equity_curve[-1] - self.initial_capital) / self.initial_capital * 100

        days = len(equity_curve)
        cagr = ((equity_curve[-1] / self.initial_capital) ** (365 / max(days, 1)) - 1) * 100

        sharpe = np.mean(returns) / max(np.std(returns), 1e-6) * np.sqrt(252) if len(returns) > 0 else 0

        downside = returns[returns < 0]
        sortino = np.mean(returns) / max(np.std(downside), 1e-6) * np.sqrt(252) if len(downside) > 0 else sharpe

        peak = np.maximum.accumulate(equity_curve)
        drawdowns = (equity_curve - peak) / peak
        max_dd = np.min(drawdowns) * 100

        win_rate = len(winning_trades) / max(len(pnls), 1) * 100 if pnls else 0

        gross_profit = sum(winning_trades)
        gross_loss = abs(sum(p for p in pnls if p < 0))
        profit_factor = gross_profit / max(gross_loss, 1e-6) if gross_loss > 0 else gross_profit

        return {
            "total_return_pct": round(total_return, 2),
            "cagr_pct": round(cagr, 2),
            "sharpe_ratio": round(sharpe, 3),
            "sortino_ratio": round(sortino, 3),
            "max_drawdown_pct": round(max_dd, 2),
            "win_rate_pct": round(win_rate, 2),
            "profit_factor": round(profit_factor, 2),
            "total_trades": len(pnls),
            "final_equity": round(equity_curve[-1], 2),
        }
