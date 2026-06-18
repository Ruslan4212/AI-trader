"""Script to run 2026 backtest."""
import asyncio
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.trading.engine import VirtualExchangeEngine
from app.ml.ensemble import EnsemblePredictor
import numpy as np
from datetime import datetime, timedelta

async def main():
    print("Running 2026 backtest...")
    engine = VirtualExchangeEngine()
    predictor = EnsemblePredictor()

    for day in range(252):
        current_date = datetime(2026, 1, 1) + timedelta(days=day)
        if current_date.weekday() >= 5:
            continue

        market_prices = {
            "SBER": 300 + np.random.normal(0, 5),
            "GAZP": 170 + np.random.normal(0, 3),
        }

        for symbol in market_prices:
            features = {"mock": True}
            pred = await predictor.predict(symbol, features)

            if pred.signal == "BUY":
                order = engine.Order(symbol=symbol, side=engine.OrderSide.BUY, quantity=10)
                await engine.execute_order(order, market_prices[symbol])
            elif pred.signal == "SELL" and symbol in engine.positions:
                order = engine.Order(symbol=symbol, side=engine.OrderSide.SELL, quantity=engine.positions[symbol].quantity)
                await engine.execute_order(order, market_prices[symbol])

        await engine.update_positions(market_prices)

        if day % 30 == 0:
            metrics = engine.get_metrics()
            print(f"Day {day}: Equity={metrics['total_equity']:.2f}, Cash={metrics['cash_balance']:.2f}")

    print(f"\nFinal equity: {engine.equity:.2f}")
    print(f"Total trades: {len(engine.trade_history)}")

if __name__ == "__main__":
    asyncio.run(main())
