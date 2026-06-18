import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backtest.backtest_engine import BacktestEngine
import yaml

class MomentumStrategy(BacktestEngine):
    """Buy top 3 performers last 20 days, short bottom 3."""
    def run(self, price_data):
        symbols = price_data["symbol"].unique()
        dates = sorted(price_data["time"].unique())
        rebalance_freq = 20  # Rebalance every ~month
        
        for i, date in enumerate(dates):
            self.current_date = date
            day_data = price_data[price_data["time"] == date]
            if i > 0: self.daily_pnl = 0
            
            market_prices = {}
            for _, row in day_data.iterrows():
                market_prices[row["symbol"]] = float(row["close"])
            
            self.update_positions(market_prices)
            
            # Rebalance periodically
            if i > 0 and i % rebalance_freq == 0 and i > rebalance_freq:
                # Calculate momentum (returns over lookback)
                lookback = min(i, 20)
                momentum_scores = {}
                for symbol in symbols:
                    hist = price_data[price_data["symbol"] == symbol].sort_values("time")
                    if len(hist) > lookback:
                        ret = (market_prices.get(symbol, 1) / float(hist["close"].iloc[-lookback-1]) - 1) * 100
                        momentum_scores[symbol] = ret
                
                if momentum_scores:
                    sorted_sym = sorted(momentum_scores.items(), key=lambda x: x[1], reverse=True)
                    top3 = [s[0] for s in sorted_sym[:3]]
                    bottom3 = [s[0] for s in sorted_sym[-3:]]
                    
                    # Close existing positions not in top3
                    for sym in list(self.positions.keys()):
                        price = market_prices.get(sym)
                        if price and sym not in top3:
                            pos = self.positions[sym]
                            self.execute_trade(sym, "sell", pos["quantity"], price, timestamp=date)
                    
                    # Open new positions in top3
                    for sym in top3:
                        price = market_prices.get(sym)
                        if price and sym not in self.positions:
                            qty = self.calculate_position_size(sym, price)
                            if qty > 0:
                                self.execute_trade(sym, "buy", qty, price, timestamp=date)
                                if sym in self.positions:
                                    self.positions[sym]["stop_loss"] = price * 0.93
            
            self.equity_curve.append({
                "time": str(date.date()) if hasattr(date,'date') else str(date),
                "equity": round(self.equity, 2),
                "cash": round(self.cash, 2),
            })
        
        return self._compute_metrics(self.equity_curve)
