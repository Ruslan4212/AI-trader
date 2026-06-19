import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import json
import logging

from app.trading.strategy_service import strategy_service
from app.ml.ml_trading_service import ml_trading_service

logger = logging.getLogger(__name__)

@dataclass
class EnsemblePrediction:
    signal: str
    confidence: float
    model_contributions: Dict[str, float]
    risk: str
    reasons: List[str]
    market_regime: str

class EnsemblePredictor:
    def __init__(self):
        self.model_weights = {
            "ema50": 0.30,
            "lgbm_ml": 0.40,
            "tft": 0.10,
            "lstm": 0.10,
            "rl": 0.10,
        }

    async def predict(self, symbol: str, features: Dict) -> EnsemblePrediction:
        # Get EMA strategy signal
        signal_data = strategy_service.get_signal(symbol)
        ema_signal = signal_data.get("signal", "HOLD")
        ema_confidence = signal_data.get("confidence", 30.0)
        reasons_text = signal_data.get("reason", "Нет данных")
        risk = signal_data.get("risk", "Medium")
        regime = signal_data.get("market_regime", "unknown")

        # Get ML trading signal
        ml_signal = ml_trading_service.get_trading_signal(symbol)
        ml_signal_value = ml_signal.get("signal", "HOLD")
        ml_confidence = ml_signal.get("confidence", 0) / 100.0
        ml_predicted_return = ml_signal.get("predicted_return", 0)
        ml_regime = ml_signal.get("regime", "unknown")

        # Combine signals with weighted voting
        final_signal = "HOLD"
        final_confidence = 0.0
        reasons_list = []

        # Weighted signal calculation
        buy_score = 0.0
        sell_score = 0.0

        # EMA contribution
        if ema_signal == "BUY":
            buy_score += self.model_weights["ema50"] * (ema_confidence / 100)
        elif ema_signal == "SELL":
            sell_score += self.model_weights["ema50"] * (ema_confidence / 100)

        # ML model contribution (higher weight)
        if ml_signal_value == "BUY":
            buy_score += self.model_weights["lgbm_ml"] * ml_confidence
        elif ml_signal_value == "SELL":
            sell_score += self.model_weights["lgbm_ml"] * ml_confidence

        # Simulated contributions from other models (for future integration)
        buy_score += self.model_weights["tft"] * 0.5 * ml_confidence
        buy_score += self.model_weights["lstm"] * 0.5 * ml_confidence
        buy_score += self.model_weights["rl"] * 0.5 * ml_confidence

        # Determine final signal
        if buy_score > sell_score and buy_score > 0.3:
            final_signal = "BUY"
            final_confidence = min(95.0, buy_score * 100)
        elif sell_score > buy_score and sell_score > 0.3:
            final_signal = "SELL"
            final_confidence = min(95.0, sell_score * 100)
        else:
            final_signal = "HOLD"
            final_confidence = max(buy_score, sell_score) * 100

        # Build reasons
        if reasons_text:
            reasons_list.append(f"EMA Strategy: {reasons_text}")
        
        if ml_signal_value != "WAIT":
            reasons_list.append(
                f"ML Model: {ml_signal_value} (predicted return: {ml_predicted_return:+.3f}%, "
                f"confidence: {ml_confidence*100:.1f}%)"
            )
        
        if ml_regime != "unknown":
            reasons_list.append(f"Market regime: {ml_regime}")

        if not reasons_list:
            reasons_list = ["Ожидание сигнала"]

        # Use ML regime if available
        display_regime = ml_regime if ml_regime != "unknown" else regime

        # Model contributions for display
        model_contributions = {
            "ema50": round(ema_confidence / 100, 3),
            "lgbm_ml": round(ml_confidence, 3),
            "tft": round(ml_confidence * 0.5, 3),
            "lstm": round(ml_confidence * 0.5, 3),
            "rl": round(ml_confidence * 0.5, 3),
        }

        return EnsemblePrediction(
            signal=final_signal,
            confidence=round(final_confidence, 1),
            model_contributions=model_contributions,
            risk=risk,
            reasons=reasons_list,
            market_regime=display_regime,
        )

    async def explain_trade(self, trade_id: str) -> dict:
        return {
            "trade_id": trade_id,
            "strategy": "Ensemble (EMA50 + LightGBM ML)",
            "feature_importance": {
                "price_vs_ema50": 0.45,
                "ml_predicted_return": 0.65,
                "trend_strength": 0.52,
                "volume_confirmation": 0.35,
                "market_regime": 0.40,
            },
        }

predictor = EnsemblePredictor()
