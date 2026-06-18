import uuid
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

@dataclass
class Trade:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str = ""
    side: str = ""
    order_type: str = "market"
    quantity: int = 0
    price: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    pnl: float = 0.0
    timestamp: Any = None

@dataclass
class Position:
    symbol: str = ""
    type: str = ""
    quantity: int = 0
    avg_price: float = 0.0
    current_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    entry_time: Any = None

class BacktestEngineV2:
    def __init__(self, config: dict):
        self.config = config
        self.initial_capital = config["backtest"]["initial_capital"]
        self.cash = self.initial_capital
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity_curve: List[dict] = []
        self.daily_pnl = 0.0
        self.peak_equity = self.initial_capital
        self.commission_rate = config["backtest"]["commission_rate"]

    @property
    def equity(self) -> float:
        pos_value = 0.0
        for sym, pos in self.positions.items():
            if pos.type == "long":
                pos_value += pos.quantity * pos.current_price
            elif pos.type == "short":
                pos_value -= pos.quantity * pos.current_price
        return self.cash + pos_value

    @property
    def total_open_pnl(self) -> float:
        pnl = 0.0
        for sym, pos in self.positions.items():
            if pos.type == "long":
                pnl += (pos.current_price - pos.avg_price) * pos.quantity
            elif pos.type == "short":
                pnl += (pos.avg_price - pos.current_price) * pos.quantity
        return pnl

    def calculate_position_size(self, symbol: str, price: float, side: str) -> int:
        max_pos_value = self.equity * 0.30
        risk_amount = self.equity * 0.02
        stop_distance = price * 0.02
        risk_based_qty = max(1, int(risk_amount / max(stop_distance, 1)))
        max_qty = int(max_pos_value / price)
        return min(risk_based_qty, max_qty)

    def execute_trade(self, symbol: str, side: str, quantity: int, market_price: float,
                     timestamp=None) -> Optional[Trade]:
        if timestamp is None:
            timestamp = datetime.utcnow()

        slippage = 0.0
        if self.config["backtest"]["slippage_model"]:
            liquidity_impact = max(0, (quantity / 1000 - 1)) * 0.001
            volume_impact = (quantity / 1000000) * 0.002
            total_slippage = 0.0005 + liquidity_impact + volume_impact
            slippage = market_price * total_slippage

        exec_price = market_price + slippage if side == "buy" else market_price - slippage
        commission = max(exec_price * quantity * self.commission_rate, 0.04)

        if side == "buy":
            if symbol in self.positions and self.positions[symbol].type == "short":
                pos = self.positions[symbol]
                close_qty = min(quantity, pos.quantity)
                pnl = (pos.avg_price - exec_price) * close_qty
                self.cash -= exec_price * close_qty + commission
                self.daily_pnl += pnl

                trade = Trade(symbol=symbol, side="buy", order_type="cover", quantity=close_qty,
                            price=exec_price, commission=commission, slippage=slippage, pnl=pnl, timestamp=timestamp)
                self.trades.append(trade)

                pos.quantity -= close_qty
                if pos.quantity <= 0:
                    del self.positions[symbol]
                return trade

            elif symbol not in self.positions:
                total_cost = exec_price * quantity + commission
                if total_cost > self.cash:
                    max_qty = int(self.cash / (exec_price + commission / quantity))
                    if max_qty <= 0: return None
                    quantity = max_qty
                    total_cost = exec_price * quantity + commission

                self.cash -= total_cost
                self.positions[symbol] = Position(symbol=symbol, type="long", quantity=quantity,
                                                avg_price=exec_price, current_price=exec_price,
                                                entry_time=timestamp)

                trade = Trade(symbol=symbol, side="buy", order_type="open_long", quantity=quantity,
                            price=exec_price, commission=commission, slippage=slippage, timestamp=timestamp)
                self.trades.append(trade)
                return trade

        elif side == "sell":
            if symbol in self.positions and self.positions[symbol].type == "long":
                pos = self.positions[symbol]
                close_qty = min(quantity, pos.quantity)
                proceeds = exec_price * close_qty - commission
                pnl = proceeds - (pos.avg_price * close_qty)
                self.cash += proceeds
                self.daily_pnl += pnl

                trade = Trade(symbol=symbol, side="sell", order_type="close_long", quantity=close_qty,
                            price=exec_price, commission=commission, slippage=slippage, pnl=pnl, timestamp=timestamp)
                self.trades.append(trade)

                pos.quantity -= close_qty
                if pos.quantity <= 0:
                    del self.positions[symbol]
                return trade

            elif symbol not in self.positions:
                proceeds = exec_price * quantity - commission
                self.cash += proceeds
                self.positions[symbol] = Position(symbol=symbol, type="short", quantity=quantity,
                                                avg_price=exec_price, current_price=exec_price,
                                                entry_time=timestamp)

                trade = Trade(symbol=symbol, side="sell", order_type="open_short", quantity=quantity,
                            price=exec_price, commission=commission, slippage=slippage, timestamp=timestamp)
                self.trades.append(trade)
                return trade

        return None

    def update_positions(self, market_prices: Dict[str, float]):
        for symbol, pos in list(self.positions.items()):
            if symbol in market_prices:
                pos.current_price = market_prices[symbol]

                if pos.type == "long":
                    if pos.stop_loss > 0 and pos.current_price <= pos.stop_loss:
                        self.execute_trade(symbol, "sell", pos.quantity, market_prices[symbol])
                    elif pos.take_profit > 0 and pos.current_price >= pos.take_profit:
                        self.execute_trade(symbol, "sell", pos.quantity, market_prices[symbol])

                elif pos.type == "short":
                    if pos.stop_loss > 0 and pos.current_price >= pos.stop_loss:
                        self.execute_trade(symbol, "buy", pos.quantity, market_prices[symbol])
                    elif pos.take_profit > 0 and pos.current_price <= pos.take_profit:
                        self.execute_trade(symbol, "buy", pos.quantity, market_prices[symbol])

    def _compute_metrics(self, equity_curve: List[dict]) -> dict:
        if len(equity_curve) < 2:
            return {"total_return_pct": 0, "sharpe_ratio": 0, "max_drawdown_pct": 0}

        eq_values = np.array([e["equity"] for e in equity_curve])
        returns = np.diff(eq_values) / eq_values[:-1]

        total_return = (eq_values[-1] - self.initial_capital) / self.initial_capital * 100

        sharpe = 0.0
        if len(returns) > 1 and np.std(returns) > 1e-8:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252)

        peak = np.maximum.accumulate(eq_values)
        drawdowns = (eq_values - peak) / peak
        max_dd = float(np.min(drawdowns)) * 100

        closed_trades = [t for t in self.trades if t.pnl != 0]
        winning = [t for t in closed_trades if t.pnl > 0]
        losing = [t for t in closed_trades if t.pnl < 0]
        win_rate = len(winning) / max(len(closed_trades), 1) * 100

        gross_profit = sum(t.pnl for t in winning)
        gross_loss = abs(sum(t.pnl for t in losing))
        profit_factor = gross_profit / max(gross_loss, 1) if gross_loss > 0 else gross_profit if gross_profit > 0 else 0

        downside = returns[returns < 0]
        sortino = 0.0
        if len(downside) > 0 and np.std(downside) > 1e-8:
            sortino = np.mean(returns) / np.std(downside) * np.sqrt(252)

        n_days = len(equity_curve)
        cagr = ((eq_values[-1] / self.initial_capital) ** (max(252, 1) / max(n_days, 1)) - 1) * 100 if n_days > 0 else 0

        return {
            "total_return_pct": round(total_return, 2),
            "cagr_pct": round(cagr, 2),
            "sharpe_ratio": round(sharpe, 3),
            "sortino_ratio": round(sortino, 3),
            "max_drawdown_pct": round(max_dd, 2),
            "win_rate_pct": round(win_rate, 2),
            "profit_factor": round(profit_factor, 2),
            "total_trades": len([t for t in self.trades if t.pnl != 0]),
            "final_equity": round(float(eq_values[-1]), 2),
            "equity_curve": equity_curve,
        }
