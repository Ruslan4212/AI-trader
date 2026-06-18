import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backtest.backtest_engine import BacktestEngine
import yaml

class RSI_MACD_Strategy(BacktestEngine):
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
                macd = frow.get("macd", 0)
                macd_signal = frow.get("macd_signal", 0)
                macd_hist = frow.get("macd_hist", 0)
                
                in_position = symbol in self.positions
                
                # Buy: RSI oversold + MACD bullish crossover
                buy_signal = (rsi < 40 or macd_hist > 0 and macd > macd_signal) and not in_position
                
                # Sell: RSI overbought + MACD bearish crossover or stop loss
                sell_signal = (rsi > 70 or macd_hist < 0) and in_position
                
                if buy_signal:
                    qty = self.calculate_position_size(symbol, price)
                    if qty > 0:
                        self.execute_trade(symbol, "buy", qty, price, timestamp=date)
                        if symbol in self.positions:
                            self.positions[symbol]["stop_loss"] = price * 0.97
                            self.positions[symbol]["take_profit"] = price * 1.08
                
                elif sell_signal and in_position:
                    pos_data = self.positions[symbol]
                    self.execute_trade(symbol, "sell", pos_data["quantity"], price, timestamp=date)
            
            self.equity_curve.append({
                "time": str(date.date()) if hasattr(date,'date') else str(date),
                "equity": round(self.equity, 2),
                "cash": round(self.cash, 2),
            })
        
        return self._compute_metrics(self.equity_curve)
