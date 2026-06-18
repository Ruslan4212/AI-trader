import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class BacktestTrade:
    def __init__(self, symbol: str, side: str, quantity: int, price: float,
                 commission: float, slippage: float, timestamp):
        self.symbol = symbol
        self.side = side
        self.quantity = quantity
        self.price = price
        self.commission = commission
        self.slippage = slippage
        self.timestamp = timestamp
        self.pnl = 0.0


class SlippageModel:
    @staticmethod
    def calculate(market_price: float, side: str, quantity: int,
                  spread: float = 0.001, avg_volume: int = 1000000) -> Tuple[float, float]:
        spread_impact = spread / 2
        liquidity_impact = max(0, (quantity / 1000 - 1)) * 0.001
        volume_impact = (quantity / max(avg_volume, 1)) * spread * 2
        total_slippage = spread_impact + liquidity_impact + volume_impact
        slippage_cost = market_price * total_slippage
        exec_price = market_price + slippage_cost if side == "buy" else market_price - slippage_cost
        return exec_price, slippage_cost


class CommissionModel:
    RATES = {"stock": 0.0005, "etf": 0.0005, "futures": 1.0, "fx": 0.00003}
    MIN = {"stock": 0.04, "futures": 1.0}
    
    @staticmethod
    def calculate(price: float, quantity: int, instrument: str = "stock") -> float:
        rate = CommissionModel.RATES.get(instrument, 0.0005)
        min_comm = CommissionModel.MIN.get(instrument, 0.04)
        return max(price * quantity * rate, min_comm)


class BacktestEngine:
    def __init__(self, config: dict):
        self.config = config
        self.initial_capital = config["backtest"]["initial_capital"]
        self.cash = self.initial_capital
        self.positions: Dict[str, dict] = {}
        self.trades: List[BacktestTrade] = []
        self.equity_curve: List[dict] = []
        self.daily_pnl = 0.0
        self.current_date = None
    
    @property
    def equity(self) -> float:
        pos_value = sum(p["quantity"] * p["current_price"] for p in self.positions.values())
        return self.cash + pos_value
    
    def calculate_position_size(self, symbol: str, price: float) -> int:
        max_pos_value = self.equity * 0.30
        risk_amount = self.equity * 0.02
        stop_distance = price * 0.02
        risk_based_qty = int(risk_amount / max(stop_distance, 1))
        max_qty = int(max_pos_value / price)
        return max(1, min(risk_based_qty, max_qty))
    
    def execute_trade(self, symbol: str, side: str, quantity: int, 
                      market_price: float, spread: float = 0.001,
                      timestamp=None) -> Optional[BacktestTrade]:
        if timestamp is None:
            timestamp = datetime.utcnow()
        
        # Check daily loss limit
        if self.daily_pnl <= -self.equity * 0.05:
            return None
        
        # Apply slippage
        exec_price, slippage = SlippageModel.calculate(market_price, side, quantity, spread)
        
        # Calculate commission
        commission = CommissionModel.calculate(exec_price, quantity)
        
        if side == "buy":
            total_cost = exec_price * quantity + commission
            if total_cost > self.cash:
                max_qty = int(self.cash / (exec_price + commission / max(quantity, 1)))
                if max_qty <= 0:
                    return None
                quantity = max_qty
            
            self.cash -= exec_price * quantity + commission
            if symbol in self.positions:
                pos = self.positions[symbol]
                total_qty = pos["quantity"] + quantity
                pos["avg_entry"] = (pos["avg_entry"] * pos["quantity"] + exec_price * quantity) / total_qty
                pos["quantity"] = total_qty
            else:
                self.positions[symbol] = {
                    "quantity": quantity,
                    "avg_entry": exec_price,
                    "current_price": exec_price,
                    "stop_loss": exec_price * 0.98,
                    "take_profit": exec_price * 1.04,
                }
        else:  # sell
            if symbol not in self.positions or self.positions[symbol]["quantity"] < quantity:
                return None
            
            pos = self.positions[symbol]
            avg_entry = pos["avg_entry"]
            pos["quantity"] -= quantity
            proceeds = exec_price * quantity - commission
            pnl = proceeds - (avg_entry * quantity)
            self.cash += proceeds
            self.daily_pnl += pnl
            
            if pos["quantity"] <= 0:
                del self.positions[symbol]
        
        trade = BacktestTrade(symbol, side, quantity, exec_price, commission, slippage, timestamp)
        if side == "sell":
            trade.pnl = pnl
        self.trades.append(trade)
        return trade
    
    def update_positions(self, market_prices: Dict[str, float]):
        for symbol, pos in list(self.positions.items()):
            if symbol in market_prices:
                pos["current_price"] = market_prices[symbol]
                
                # Check stop loss
                if pos["current_price"] <= pos["stop_loss"]:
                    self.execute_trade(symbol, "sell", pos["quantity"], market_prices[symbol])
                    continue
                
                # Check take profit
                if pos["current_price"] >= pos["take_profit"]:
                    self.execute_trade(symbol, "sell", pos["quantity"], market_prices[symbol])
                    continue
    
    def run(self, price_data: pd.DataFrame, feature_data: pd.DataFrame, 
            predictions: np.ndarray) -> Dict:
        results = self._run_backtest(price_data, feature_data, predictions)
        return self._compute_metrics(results)
    
    def _run_backtest(self, price_data: pd.DataFrame, feature_data: pd.DataFrame,
                      predictions: np.ndarray) -> List[dict]:
        symbols = price_data["symbol"].unique()
        dates = sorted(price_data["time"].unique())
        
        for i, date in enumerate(dates):
            self.current_date = date
            day_data = price_data[price_data["time"] == date]
            
            if i > 0:
                self.daily_pnl = 0
            
            market_prices = {}
            for _, row in day_data.iterrows():
                market_prices[row["symbol"]] = row["close"]
            
            self.update_positions(market_prices)
            
            # Generate trades based on predictions (mock logic)
            for symbol in symbols:
                sym_data = price_data[price_data["symbol"] == symbol].sort_values("time")
                if len(sym_data) > i and i < len(predictions):
                    pred = predictions[i] if predictions.ndim == 1 else predictions[i, 0]
                    price = market_prices.get(symbol, sym_data.iloc[min(i, len(sym_data)-1)]["close"])
                    
                    if pred > 0.6 and symbol not in self.positions:
                        qty = self.calculate_position_size(symbol, price)
                        self.execute_trade(symbol, "buy", qty, price, timestamp=date)
                    elif pred < 0.4 and symbol in self.positions:
                        pos = self.positions[symbol]
                        self.execute_trade(symbol, "sell", pos["quantity"], price, timestamp=date)
            
            # Record equity
            self.equity_curve.append({
                "time": str(date),
                "equity": round(self.equity, 2),
                "cash": round(self.cash, 2),
            })
        
        return self.equity_curve
    
    def _compute_metrics(self, equity_curve: List[dict]) -> Dict:
        if len(equity_curve) < 2:
            return {"total_return": 0, "sharpe": 0, "max_drawdown": 0}
        
        equity_values = [e["equity"] for e in equity_curve]
        returns = np.diff(equity_values) / equity_values[:-1]
        
        total_return = (equity_values[-1] - self.initial_capital) / self.initial_capital * 100
        
        sharpe = 0
        if len(returns) > 0 and np.std(returns) > 0:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252)
        
        peak = np.maximum.accumulate(equity_values)
        drawdowns = (np.array(equity_values) - peak) / peak
        max_dd = np.min(drawdowns) * 100
        
        winning_trades = [t for t in self.trades if t.side == "sell" and t.pnl > 0]
        losing_trades = [t for t in self.trades if t.side == "sell" and t.pnl <= 0]
        win_rate = len(winning_trades) / max(len(winning_trades) + len(losing_trades), 1) * 100
        
        gross_profit = sum(t.pnl for t in winning_trades)
        gross_loss = abs(sum(t.pnl for t in losing_trades))
        profit_factor = gross_profit / max(gross_loss, 1) if gross_loss > 0 else gross_profit
        
        # Sortino
        downside = returns[returns < 0]
        sortino = 0
        if len(downside) > 0 and np.std(downside) > 0:
            sortino = np.mean(returns) / np.std(downside) * np.sqrt(252)
        
        cagr = ((equity_values[-1] / self.initial_capital) ** (252 / max(len(returns), 1)) - 1) * 100
        
        return {
            "total_return_pct": round(total_return, 2),
            "cagr_pct": round(cagr, 2),
            "sharpe_ratio": round(sharpe, 3),
            "sortino_ratio": round(sortino, 3),
            "max_drawdown_pct": round(max_dd, 2),
            "win_rate_pct": round(win_rate, 2),
            "profit_factor": round(profit_factor, 2),
            "total_trades": len([t for t in self.trades if t.side == "sell"]),
            "final_equity": round(equity_values[-1], 2),
            "equity_curve": equity_curve,
        }
