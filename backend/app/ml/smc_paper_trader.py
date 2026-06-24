"""Paper trading account for SMC POI v5 signals.

Tracks virtual long/short positions, computes unrealized P&L and broadcasts
position updates so the frontend can show live profit/loss per trade.
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from app.ml.smc_trading_service import StrategySignal

logger = logging.getLogger(__name__)


@dataclass
class SMCPosition:
    symbol: str
    side: str  # 'LONG' or 'SHORT'
    quantity: float
    avg_entry: float
    current_price: float
    stop_loss: float
    take_profit: float
    opened_at: datetime = field(default_factory=datetime.utcnow)
    pnl: float = 0.0
    pnl_pct: float = 0.0


class SMCPaperTrader:
    """Virtual account that executes SMC signals and tracks unrealized P&L."""

    def __init__(self, initial_capital: float = 20000.0,
                 risk_per_trade_pct: float = 0.035,
                 max_leverage: float = 10.0):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.risk_per_trade_pct = risk_per_trade_pct
        self.max_leverage = max_leverage
        self.positions: Dict[str, SMCPosition] = {}
        self.trade_history: List[dict] = []
        self.closed_pnl = 0.0

    @property
    def equity(self) -> float:
        return self.cash + sum(p.pnl for p in self.positions.values())

    def _position_size(self, entry: float, sl: float) -> float:
        risk = abs(entry - sl)
        if risk <= 0 or entry <= 0:
            return 0.0
        sl_pct = risk / entry
        leverage = min(self.risk_per_trade_pct / sl_pct, self.max_leverage)
        notional = self.equity * leverage
        return notional / entry

    def on_signal(self, signal: StrategySignal, current_price: Optional[float] = None) -> Optional[SMCPosition]:
        """Open or flip a position based on an SMC signal."""
        if signal is None:
            return None
        price = current_price or signal.entry_price
        if price <= 0:
            return None

        symbol = signal.symbol.upper()
        side = 'LONG' if signal.direction == 1 else 'SHORT'

        # Close existing opposite position before opening a new one
        existing = self.positions.get(symbol)
        if existing and existing.side != side:
            self._close_position(symbol, price, reason='signal_reverse')

        # If same-side position exists, keep it (avoid pyramiding)
        if symbol in self.positions:
            return self.positions[symbol]

        quantity = self._position_size(price, signal.sl_adaptive)
        if quantity <= 0:
            logger.warning(f'SMC paper trade skipped {symbol}: zero quantity')
            return None

        # Margin reserved for the position
        notional = quantity * price
        margin = notional / self.max_leverage
        if margin > self.cash:
            quantity = (self.cash * self.max_leverage) / price
            if quantity <= 0:
                logger.warning(f'SMC paper trade skipped {symbol}: insufficient margin')
                return None
            notional = quantity * price
            margin = notional / self.max_leverage

        self.cash -= margin

        self.positions[symbol] = SMCPosition(
            symbol=symbol,
            side=side,
            quantity=quantity,
            avg_entry=price,
            current_price=price,
            stop_loss=signal.sl_adaptive,
            take_profit=price + (price - signal.sl_adaptive) * 3.0
            if side == 'LONG' else
            price - (signal.sl_adaptive - price) * 3.0,
        )
        self._update_pnl(self.positions[symbol])

        self.trade_history.append({
            'symbol': symbol,
            'side': side,
            'quantity': quantity,
            'price': price,
            'stop_loss': signal.sl_adaptive,
            'take_profit': self.positions[symbol].take_profit,
            'opened_at': datetime.utcnow().isoformat(),
        })
        logger.info(f'SMC paper trade OPEN {side} {quantity:.4f} {symbol} @ {price:.4f}')
        return self.positions[symbol]

    def _update_pnl(self, pos: SMCPosition):
        if pos.side == 'LONG':
            pos.pnl = (pos.current_price - pos.avg_entry) * pos.quantity
        else:
            pos.pnl = (pos.avg_entry - pos.current_price) * pos.quantity
        if pos.avg_entry > 0:
            pos.pnl_pct = pos.pnl / (pos.avg_entry * pos.quantity) * 100

    def update_prices(self, prices: Dict[str, float]):
        """Update current prices and check SL/TP for all positions."""
        for symbol, price in prices.items():
            pos = self.positions.get(symbol.upper())
            if pos is None:
                continue
            pos.current_price = price
            self._update_pnl(pos)

            # Check stop loss / take profit
            if pos.side == 'LONG':
                if price <= pos.stop_loss:
                    self._close_position(symbol.upper(), price, reason='stop_loss')
                elif price >= pos.take_profit:
                    self._close_position(symbol.upper(), price, reason='take_profit')
            else:
                if price >= pos.stop_loss:
                    self._close_position(symbol.upper(), price, reason='stop_loss')
                elif price <= pos.take_profit:
                    self._close_position(symbol.upper(), price, reason='take_profit')

    def _close_position(self, symbol: str, price: float, reason: str = 'signal'):
        pos = self.positions.pop(symbol, None)
        if pos is None:
            return
        pos.current_price = price
        self._update_pnl(pos)
        self.closed_pnl += pos.pnl
        # Release margin
        margin = (pos.quantity * pos.avg_entry) / self.max_leverage
        self.cash += margin + pos.pnl
        logger.info(f'SMC paper trade CLOSE {pos.side} {pos.quantity:.4f} {symbol} @ {price:.4f} pnl={pos.pnl:.2f} reason={reason}')
        self.trade_history.append({
            'symbol': symbol,
            'side': pos.side,
            'quantity': pos.quantity,
            'price': price,
            'pnl': pos.pnl,
            'reason': reason,
            'closed_at': datetime.utcnow().isoformat(),
        })

    def get_state(self) -> dict:
        return {
            'initial_capital': self.initial_capital,
            'cash': round(self.cash, 2),
            'equity': round(self.equity, 2),
            'open_pnl': round(sum(p.pnl for p in self.positions.values()), 2),
            'closed_pnl': round(self.closed_pnl, 2),
            'positions': [
                {
                    'symbol': p.symbol,
                    'side': p.side,
                    'quantity': p.quantity,
                    'avg_entry': round(p.avg_entry, 6),
                    'current_price': round(p.current_price, 6),
                    'pnl': round(p.pnl, 2),
                    'pnl_pct': round(p.pnl_pct, 2),
                    'stop_loss': round(p.stop_loss, 6),
                    'take_profit': round(p.take_profit, 6),
                }
                for p in self.positions.values()
            ],
        }


smc_trader: Optional[SMCPaperTrader] = None


def get_smc_trader() -> SMCPaperTrader:
    global smc_trader
    if smc_trader is None:
        smc_trader = SMCPaperTrader()
    return smc_trader
