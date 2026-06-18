from decimal import Decimal
from dataclasses import dataclass
from typing import Optional

@dataclass
class RiskLimits:
    max_position_size_pct: float = 0.30
    risk_per_trade_pct: float = 0.02
    stop_loss_pct: float = 0.02
    take_profit_pct: float = 0.04
    max_daily_loss_pct: float = 0.05
    max_open_positions: int = 5

class RiskManager:
    def __init__(self, limits: Optional[RiskLimits] = None):
        self.limits = limits or RiskLimits()

    def calculate_position_size(self, equity: float, entry_price: float, stop_price: float) -> int:
        risk_per_unit = abs(entry_price - stop_price)
        if risk_per_unit == 0:
            return 0
        risk_amount = equity * self.limits.risk_per_trade_pct
        quantity = int(risk_amount / risk_per_unit)
        max_qty = int((equity * self.limits.max_position_size_pct) / entry_price)
        return min(quantity, max_qty)

    def calculate_stop_loss(self, entry_price: float, side: str) -> float:
        if side == "buy":
            return round(entry_price * (1 - self.limits.stop_loss_pct), 2)
        else:
            return round(entry_price * (1 + self.limits.stop_loss_pct), 2)

    def calculate_take_profit(self, entry_price: float, side: str) -> float:
        if side == "buy":
            return round(entry_price * (1 + self.limits.take_profit_pct), 2)
        else:
            return round(entry_price * (1 - self.limits.take_profit_pct), 2)

    def check_daily_loss(self, daily_pnl: float, equity: float) -> bool:
        return daily_pnl <= -equity * self.limits.max_daily_loss_pct
