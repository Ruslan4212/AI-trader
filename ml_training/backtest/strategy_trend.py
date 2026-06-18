import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backtest.backtest_engine import BacktestEngine
import yaml

class TrendStrategy(BacktestEngine):
    def run(self, price_data):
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
                hist = price_data[price_data["symbol"] == symbol].sort_values("time")
                hist_idx = hist[hist["time"] == date].index
                if len(hist_idx) == 0: continue
                pos = hist.index.get_loc(hist_idx[0])
                if pos < 50: continue
                
                price = market_prices.get(symbol)
                if price is None: continue
                
                closes = hist["close"].values[:pos+1]
                ema_20 = pd.Series(closes).ewm(span=20).mean().iloc[-1]
                ema_50 = pd.Series(closes).ewm(span=50).mean().iloc[-1]
                ema_9 = pd.Series(closes).ewm(span=9).mean().iloc[-1]
                
                in_position = symbol in self.positions
                
                # Trend following: buy when price > EMA50 and EMA9 > EMA20
                buy_signal = price > ema_50 and ema_9 > ema_20
                # Sell when price < EMA50 or EMA9 < EMA20
                sell_signal = price < ema_50 or ema_9 < ema_20
                
                if buy_signal and not in_position:
                    qty = self.calculate_position_size(symbol, price)
                    if qty > 0:
                        self.execute_trade(symbol, "buy", qty, price, timestamp=date)
                        if symbol in self.positions:
                            self.positions[symbol]["stop_loss"] = price * 0.95
                            self.positions[symbol]["take_profit"] = price * 1.10
                
                elif sell_signal and in_position:
                    pos_data = self.positions[symbol]
                    self.execute_trade(symbol, "sell", pos_data["quantity"], price, timestamp=date)
            
            self.equity_curve.append({
                "time": str(date.date()) if hasattr(date,'date') else str(date),
                "equity": round(self.equity, 2),
                "cash": round(self.cash, 2),
            })
        
        return self._compute_metrics(self.equity_curve)
