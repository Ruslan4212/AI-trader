from datetime import datetime, timedelta
from typing import List, Dict
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from collections import defaultdict

class ReportGenerator:
    @staticmethod
    async def monthly_report(session: AsyncSession, year: int = 2026) -> List[Dict]:
        result = await session.execute(
            text("""
                SELECT
                    DATE_TRUNC('month', closed_at) as month,
                    COUNT(*) as trades,
                    SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as winning_trades,
                    SUM(pnl) as total_pnl,
                    MAX(pnl) as best_trade,
                    MIN(pnl) as worst_trade,
                    AVG(pnl) as avg_pnl
                FROM trades
                WHERE status = 'closed'
                  AND EXTRACT(YEAR FROM closed_at) = :year
                GROUP BY DATE_TRUNC('month', closed_at)
                ORDER BY month
            """),
            {"year": year}
        )

        monthly_data = []
        for row in result.fetchall():
            monthly_data.append({
                "month": row[0].strftime("%B %Y") if hasattr(row[0], 'strftime') else str(row[0]),
                "trades": row[1],
                "winning_trades": row[2],
                "total_pnl": float(row[3]) if row[3] else 0,
                "best_trade": float(row[4]) if row[4] else 0,
                "worst_trade": float(row[5]) if row[5] else 0,
                "avg_pnl": float(row[6]) if row[6] else 0,
            })

        return monthly_data

    @staticmethod
    async def leaderboard(session: AsyncSession) -> List[Dict]:
        result = await session.execute(
            text("""
                SELECT
                    ai_reasoning->>'model' as model_name,
                    COUNT(*) as trades,
                    SUM(pnl) as total_pnl,
                    AVG(ai_confidence) as avg_confidence
                FROM trades
                WHERE status = 'closed' AND ai_reasoning IS NOT NULL
                GROUP BY ai_reasoning->>'model'
                ORDER BY total_pnl DESC
            """)
        )

        models = []
        for row in result.fetchall():
            models.append({
                "name": row[0] or "unknown",
                "trades": row[1],
                "total_pnl": float(row[2]) if row[2] else 0,
                "avg_confidence": float(row[3]) if row[3] else 0,
            })

        return models

    @staticmethod
    async def ai_vs_buyhold(session: AsyncSession, symbol: str = "SBER") -> Dict:
        ai_result = await session.execute(
            text("SELECT total_equity FROM portfolio_snapshots ORDER BY time DESC LIMIT 1")
        )
        ai_row = ai_result.fetchone()
        ai_final = float(ai_row[0]) if ai_row else 20000

        buy_hold_return = 0.15

        return {
            "ai_final_equity": round(ai_final, 2),
            "ai_return_pct": round((ai_final - 20000) / 20000 * 100, 2),
            "buy_hold_return_pct": round(buy_hold_return * 100, 2),
            "ai_beats_buyhold": (ai_final - 20000) / 20000 > buy_hold_return,
            "difference_pct": round(((ai_final - 20000) / 20000 * 100) - (buy_hold_return * 100), 2),
        }
