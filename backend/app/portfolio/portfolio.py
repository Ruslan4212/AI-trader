import numpy as np
from decimal import Decimal
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from app.core.database import async_session_factory
from app.models import Trade, PortfolioSnapshot
from sqlalchemy import text, select
from sqlalchemy.ext.asyncio import AsyncSession
from app.trading.engine import get_engine
from app.core.redis import get_redis
from app.core.config import settings

class PortfolioEngine:
    def __init__(self, initial_capital: float = 20000.0):
        self._fallback: float = initial_capital

    async def initial_capital(self) -> float:
        try:
            r = await get_redis()
            val = await r.get('initial_capital')
            if val is not None:
                return float(val)
        except Exception:
            pass
        return self._fallback

    async def get_current_state(self, session: AsyncSession) -> dict:
        eng = await get_engine()
        ic = await self.initial_capital()

        positions = [
            {"symbol": p.symbol, "quantity": p.quantity, "avg_entry": p.avg_entry,
             "current_price": p.current_price, "pnl": round(p.quantity * (p.current_price - p.avg_entry), 2),
             "stop_loss": p.stop_loss, "take_profit": p.take_profit}
            for p in eng.positions.values()
        ]

        realized = await session.execute(
            text("SELECT COALESCE(SUM(pnl), 0) FROM trades WHERE status = 'closed' AND pnl IS NOT NULL")
        )
        realized_pnl = float(realized.scalar() or 0)

        return {
            "total_equity": round(eng.equity, 2),
            "cash_balance": round(eng.cash, 2),
            "open_pnl": round(sum(p["pnl"] for p in positions), 2),
            "realized_pnl": round(realized_pnl, 2),
            "initial_capital": ic,
            "original_capital": 20000.0,
            "positions": positions,
        }

    async def get_equity_curve(self, session: AsyncSession, days: int = 365) -> List[dict]:
        result = await session.execute(
            text(f"""
                SELECT time, total_equity, cash_balance, daily_return
                FROM portfolio_snapshots
                WHERE time >= NOW() - INTERVAL '{days} days'
                ORDER BY time ASC
            """)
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
            text("SELECT time, total_equity FROM portfolio_snapshots ORDER BY time ASC")
        )
        rows = result.fetchall()

        trades_result = await session.execute(
            text("SELECT pnl FROM trades WHERE status = 'closed' AND pnl IS NOT NULL")
        )
        pnls = [float(r[0]) for r in trades_result.fetchall()]
        winning_trades = [p for p in pnls if p > 0]

        # Use original $20,000 as starting point for total return
        original_capital = 20000.0

        if len(rows) >= 2:
            equity_curve = [float(r[1]) for r in rows]
            times = [r[0] for r in rows]
            returns = np.diff(equity_curve) / equity_curve[:-1]

            total_return = (equity_curve[-1] - original_capital) / original_capital * 100

            days = max((times[-1] - times[0]).days, 1) if hasattr(times[-1], 'days') else len(equity_curve)
            cagr = ((equity_curve[-1] / original_capital) ** (365 / max(days, 1)) - 1) * 100

            sharpe = np.mean(returns) / max(np.std(returns), 1e-6) * np.sqrt(252) if len(returns) > 0 else 0
            downside = returns[returns < 0]
            sortino = np.mean(returns) / max(np.std(downside), 1e-6) * np.sqrt(252) if len(downside) > 0 else sharpe

            peak = np.maximum.accumulate(equity_curve)
            drawdowns = (equity_curve - peak) / peak
            max_dd = np.min(drawdowns) * 100
            final_equity = equity_curve[-1]
        else:
            # Fallback to current engine state if not enough snapshots
            eng = await get_engine()
            final_equity = eng.equity
            total_return = (final_equity - original_capital) / original_capital * 100
            cagr = 0
            sharpe = 0
            sortino = 0
            max_dd = 0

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
            "final_equity": round(final_equity, 2),
            "realized_pnl": round(sum(pnls), 2),
        }

    async def get_trades_stats(self, session: AsyncSession) -> dict:
        """Detailed per-symbol and per-trade PnL statistics."""
        eng = await get_engine()

        # Open positions with return %
        positions_detail = []
        for p in eng.positions.values():
            ret_pct = ((p.current_price / p.avg_entry) - 1) * 100 if p.avg_entry > 0 else 0
            pnl = round(p.quantity * (p.current_price - p.avg_entry), 2)
            direction = 'LONG' if p.quantity > 0 else 'SHORT'
            positions_detail.append({
                'symbol': p.symbol,
                'direction': direction,
                'quantity': round(p.quantity, 4),
                'avg_entry': round(p.avg_entry, 4),
                'current_price': round(p.current_price, 4),
                'pnl': pnl,
                'return_pct': round(ret_pct, 2),
                'stop_loss': round(p.stop_loss, 4) if p.stop_loss else None,
            })

        # Closed trades from DB (exclude cancelled/restart cleanup artifacts)
        result = await session.execute(
            text("SELECT symbol, side, pnl, price, quantity, opened_at, closed_at, closed_reason FROM trades WHERE status = 'closed' AND pnl IS NOT NULL ORDER BY opened_at DESC")
        )
        closed = []
        symbol_stats = {}
        total_wins = 0
        total_losses = 0
        gross_profit = 0.0
        gross_loss = 0.0
        all_pnls = []

        for row in result.fetchall():
            sym = row[0]
            pnl_val = float(row[2]) if row[2] else 0
            all_pnls.append(pnl_val)

            # Per-symbol aggregation
            if sym not in symbol_stats:
                symbol_stats[sym] = {'trades': 0, 'wins': 0, 'losses': 0, 'total_pnl': 0.0,
                                     'avg_win': 0.0, 'avg_loss': 0.0, 'gross_profit': 0.0, 'gross_loss': 0.0}
            symbol_stats[sym]['trades'] += 1
            symbol_stats[sym]['total_pnl'] += pnl_val
            if pnl_val > 0:
                symbol_stats[sym]['wins'] += 1
                symbol_stats[sym]['gross_profit'] += pnl_val
                total_wins += 1
                gross_profit += pnl_val
            else:
                symbol_stats[sym]['losses'] += 1
                symbol_stats[sym]['gross_loss'] += abs(pnl_val)
                total_losses += 1
                gross_loss += abs(pnl_val)

            closed.append({
                'symbol': sym,
                'side': row[1],
                'pnl': round(pnl_val, 2),
                'price': float(row[3]) if row[3] else 0,
                'quantity': float(row[4]) if row[4] else 0,
                'opened_at': str(row[5])[:16] if row[5] else '',
                'closed_at': str(row[6])[:16] if row[6] else '',
                'closed_reason': row[7] or 'CLOSE',
            })

        # Per-symbol summary
        symbols_summary = []
        for sym, st in sorted(symbol_stats.items(), key=lambda x: -x[1]['total_pnl']):
            wr = st['wins'] / max(st['trades'], 1) * 100
            avg_win = st['gross_profit'] / max(st['wins'], 1)
            avg_loss = -st['gross_loss'] / max(st['losses'], 1)
            symbols_summary.append({
                'symbol': sym,
                'trades': st['trades'],
                'wins': st['wins'],
                'losses': st['losses'],
                'win_rate_pct': round(wr, 1),
                'total_pnl': round(st['total_pnl'], 2),
                'avg_win': round(avg_win, 2),
                'avg_loss': round(avg_loss, 2),
                'gross_profit': round(st['gross_profit'], 2),
                'gross_loss': round(st['gross_loss'], 2),
            })

        # PnL buckets
        if all_pnls:
            pnl_arr = sorted(all_pnls)
            buckets = {
                '> +100': len([p for p in all_pnls if p > 100]),
                '+10 to +100': len([p for p in all_pnls if 10 < p <= 100]),
                '+1 to +10': len([p for p in all_pnls if 1 < p <= 10]),
                '0 to +1': len([p for p in all_pnls if 0 < p <= 1]),
                '-1 to 0': len([p for p in all_pnls if -1 < p <= 0]),
                '-10 to -1': len([p for p in all_pnls if -10 < p <= -1]),
                '-100 to -10': len([p for p in all_pnls if -100 < p <= -10]),
                '< -100': len([p for p in all_pnls if p <= -100]),
            }
        else:
            buckets = {}

        total_trades = total_wins + total_losses
        return {
            'summary': {
                'total_trades': total_trades,
                'wins': total_wins,
                'losses': total_losses,
                'win_rate_pct': round(total_wins / max(total_trades, 1) * 100, 1),
                'gross_profit': round(gross_profit, 2),
                'gross_loss': round(gross_loss, 2),
                'profit_factor': round(gross_profit / max(gross_loss, 0.01), 2),
                'net_pnl': round(gross_profit - gross_loss, 2),
            },
            'open_positions': positions_detail,
            'per_symbol': symbols_summary,
            'pnl_buckets': buckets,
            'closed_trades': closed[:50],  # last 50
        }
