import numpy as np
from decimal import Decimal
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from app.core.database import async_session_factory
from app.models import Trade, PortfolioSnapshot
from sqlalchemy import text, select
from sqlalchemy.ext.asyncio import AsyncSession
from app.trading.engine import get_engine
from app.ml.smc_paper_trader import get_smc_trader

class PortfolioEngine:
    def __init__(self, initial_capital: float = 20000.0):
        self.initial_capital = initial_capital

    async def get_current_state(self, session: AsyncSession) -> dict:
        eng = await get_engine()
        smc_trader = get_smc_trader()
        smc_state = smc_trader.get_state()

        legacy_pos_value = sum(p.quantity * p.current_price for p in eng.positions.values())
        legacy_open_pnl = sum(p.quantity * (p.current_price - p.avg_entry) for p in eng.positions.values())
        smc_open_pnl = sum(p["pnl"] for p in smc_state["positions"])

        legacy_positions = [
            {"symbol": p.symbol, "quantity": p.quantity, "avg_entry": p.avg_entry,
             "current_price": p.current_price, "pnl": round(p.quantity * (p.current_price - p.avg_entry), 2),
             "stop_loss": p.stop_loss, "take_profit": p.take_profit}
            for p in eng.positions.values()
        ]
        smc_positions = [
            {"symbol": p["symbol"], "quantity": p["quantity"], "avg_entry": p["avg_entry"],
             "current_price": p["current_price"], "pnl": p["pnl"],
             "stop_loss": p["stop_loss"], "take_profit": p["take_profit"],
             "side": p["side"], "pnl_pct": p["pnl_pct"]}
            for p in smc_state["positions"]
        ]

        return {
            "total_equity": round(eng.equity + smc_state["equity"] - smc_trader.initial_capital, 2),
            "cash_balance": round(eng.cash + smc_state["cash"] - smc_trader.initial_capital, 2),
            "open_pnl": round(legacy_open_pnl + smc_open_pnl, 2),
            "initial_capital": self.initial_capital,
            "positions": smc_positions + legacy_positions,
            "smc_state": smc_state,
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
