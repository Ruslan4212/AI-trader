import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backtest.backtest_engine import BacktestEngine
import yaml

class ShortBiasedStrategy(BacktestEngine):
    """For bear market: short on weakness, quick take profits."""
    def run(self, price_data):
        from data.features import compute_technical_indicators
        feature_data = compute_technical_indicators(price_data.copy())
        
        symbols = price_data["symbol"].unique()
        dates = sorted(price_data["time"].unique())
        
        for i, date in enumerate(dates):
            self.current_date = date
            day_data = price_data[price_data["time"] == date]
            if i > 0: self.daily_pnl = 0
            
            market_prices = {}
            for _, row in day_data.iterrows():
                market_prices[row["symbol"]] = float(row["close"])
            
            self.update_positions(market_prices)
            
            for symbol in symbols:
                fday = feature_data[(feature_data["symbol"] == symbol) & (feature_data["time"] == date)]
                if fday.empty: continue
                frow = fday.iloc[0]
                
                price = market_prices.get(symbol)
                if price is None: continue
                
                rsi = frow.get("rsi_14", 50)
                macd_hist = frow.get("macd_hist", 0)
                bb_pct = frow.get("bb_pct", 0.5)
                
                in_position = symbol in self.positions
                
                # Short when RSI > 55 (overvalued) or negative momentum
                short_signal = (rsi > 55 or macd_hist < -0.5) and not in_position
                
                # Cover when RSI < 40 (undervalued) or positive momentum  
                cover_signal = (rsi < 40 or bb_pct < 0.2) and in_position
                
                if short_signal:
                    qty = self.calculate_position_size(symbol, price)
                    if qty > 0:
                        # Sell first (short), buy back later
                        self.execute_trade(symbol, "sell", qty, price, timestamp=date)
                        # Track short position
                        if symbol in self.positions:
                            self.positions[symbol]["stop_loss"] = price * 1.05
                            self.positions[symbol]["take_profit"] = price * 0.93
                
                elif cover_signal and in_position:
                    pos_data = self.positions[symbol]
                    self.execute_trade(symbol, "buy", pos_data["quantity"], price, timestamp=date)
            
            self.equity_curve.append({
                "time": str(date.date()) if hasattr(date,'date') else str(date),
                "equity": round(self.equity, 2),
                "cash": round(self.cash, 2),
            })
        
        return self._compute_metrics(self.equity_curve)
