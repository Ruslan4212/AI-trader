from decimal import Decimal
from typing import Tuple

def calculate_execution_price(
    market_price: float,
    side: str,
    quantity: int,
    spread: float = 0.001,
    avg_daily_volume: int = 1000000,
    bid_size: int = 1000,
    ask_size: int = 1000,
) -> Tuple[float, float]:
    if side == "buy":
        liquidity_impact = max(0, (quantity - ask_size) / ask_size) * 0.002
    else:
        liquidity_impact = max(0, (quantity - bid_size) / bid_size) * 0.002

    spread_impact = spread / 2
    volume_ratio = quantity / max(avg_daily_volume, 1)
    volume_impact = volume_ratio * spread * 2

    total_slippage_pct = spread_impact + liquidity_impact + volume_impact
    slippage_cost = market_price * total_slippage_pct

    if side == "buy":
        exec_price = market_price + slippage_cost
    else:
        exec_price = market_price - slippage_cost

    return round(exec_price, 2), round(slippage_cost, 2)
