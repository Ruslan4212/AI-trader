"""
ML Trading API - Endpoints for ML-powered trading operations.
"""
from fastapi import APIRouter, HTTPException
from typing import Optional
from pydantic import BaseModel

from app.ml.ml_trading_service import ml_trading_service
from app.ml.production_strategy import strategy as universal_strategy
from app.ml.smc_trading_service import SMCService

smc_service = SMCService()

router = APIRouter(prefix="/api/v1/ml", tags=["ml_trading"])


class AutoTradeConfig(BaseModel):
    enabled: bool
    min_confidence: float = 0.6


@router.get("/status")
async def get_ml_status():
    """Get ML trading service status."""
    return ml_trading_service.get_status()


@router.get("/predict/{symbol}")
async def get_ml_prediction(symbol: str):
    """Get ML prediction for a symbol."""
    symbol = symbol.upper()
    prediction = ml_trading_service.get_trading_signal(symbol)
    if prediction["signal"] == "WAIT" and prediction.get("confidence", 0) == 0:
        raise HTTPException(400, "Insufficient data for prediction")
    return prediction


@router.get("/regime/{symbol}")
async def get_market_regime(symbol: str):
    """Get detected market regime for a symbol."""
    symbol = symbol.upper()
    regime = ml_trading_service.detect_regime(symbol)
    return {
        "symbol": symbol,
        "regime": regime.regime,
        "confidence": round(regime.confidence * 100, 1),
        "adx": round(regime.adx, 2),
        "trend_strength": round(regime.trend_strength, 4),
    }


@router.get("/signals")
async def get_all_ml_signals():
    """Get ML signals for all tracked symbols."""
    signals = {}
    for symbol in ml_trading_service.feature_engine.price_history.keys():
        signals[symbol] = ml_trading_service.get_trading_signal(symbol)
    return signals


@router.post("/auto-trade")
async def configure_auto_trade(config: AutoTradeConfig):
    """Enable/disable automatic trading based on ML signals."""
    ml_trading_service.enable_auto_trading(config.enabled, config.min_confidence)
    return {
        "success": True,
        "auto_trade_enabled": config.enabled,
        "min_confidence": config.min_confidence,
    }


@router.get("/auto-trade/status")
async def get_auto_trade_status():
    """Get auto-trading configuration status."""
    return {
        "enabled": ml_trading_service.auto_trade_enabled,
        "min_confidence": ml_trading_service.min_confidence,
    }


@router.get("/models")
async def list_ml_models():
    """List loaded ML models."""
    status = ml_trading_service.get_status()
    return {
        "models": status["model_names"],
        "count": status["models_loaded"],
    }

# === Universal Strategy (LogisticRegression + adaptive SL) ===

@router.get("/universal/status")
async def get_universal_status():
    """Get universal strategy status."""
    return universal_strategy.status()


@router.get("/universal/predict/{symbol}")
async def get_universal_prediction(symbol: str):
    """Get universal strategy prediction for a symbol."""
    signal = universal_strategy.predict(symbol.upper())
    if signal is None:
        return {"symbol": symbol.upper(), "signal": "WAIT", "reason": "Insufficient data"}
    return {
        "symbol": signal.symbol.upper(),
        "direction": "LONG" if signal.direction == 1 else "SHORT",
        "confidence": round(signal.confidence * 100, 1),
        "entry_price": round(signal.entry_price, 2),
        "sl_adaptive": f"{signal.sl_adaptive*100:.2f}%",
        "regime": signal.regime,
        "adx": round(signal.adx, 1),
        "model": signal.model_version,
        "timestamp": signal.timestamp.isoformat(),
    }


@router.get("/universal/signals")
async def get_universal_signals():
    """Get all universal strategy signals."""
    signals = universal_strategy.get_all_signals()
    return {
        "count": len(signals),
        "signals": [{
            "symbol": s.symbol.upper(),
            "direction": "LONG" if s.direction == 1 else "SHORT",
            "confidence": round(s.confidence * 100, 1),
            "regime": s.regime,
            "adx": round(s.adx, 1),
        } for s in sorted(signals, key=lambda x: x.confidence, reverse=True)]
    }


@router.get("/universal/best")
async def get_universal_best():
    """Get the best universal strategy signal (TOP_K=1)."""
    signal = universal_strategy.get_best_signal()
    if signal is None:
        return {"signal": "WAIT", "reason": "No valid signals"}
    return {
        "symbol": signal.symbol.upper(),
        "direction": "LONG" if signal.direction == 1 else "SHORT",
        "confidence": round(signal.confidence * 100, 1),
        "entry_price": round(signal.entry_price, 2),
        "sl_adaptive": f"{signal.sl_adaptive*100:.2f}%",
        "regime": signal.regime,
        "adx": round(signal.adx, 1),
        "model": signal.model_version,
        "timestamp": signal.timestamp.isoformat(),
    }


# === SMC Strategy (POI_RTO + XGBoost) ===

smc_service = SMCService()

@router.get("/smc/status")
async def get_smc_status():
    return smc_service.status()


@router.get("/smc/predict/{symbol}")
async def get_smc_prediction(symbol: str):
    signal = smc_service.predict(symbol.upper())
    if signal is None:
        return {"symbol": symbol.upper(), "signal": "WAIT", "reason": "Insufficient data"}
    return {
        "symbol": signal.symbol.upper(),
        "direction": "LONG" if signal.direction == 1 else "SHORT",
        "confidence": round(signal.confidence * 100, 1),
        "entry_price": round(signal.entry_price, 2),
        "sl": round(signal.sl_adaptive, 2),
        "model": signal.model_version,
        "timestamp": signal.timestamp.isoformat(),
    }


@router.get("/smc/best")
async def get_smc_best():
    signal = smc_service.get_best_signal()
    if signal is None:
        return {"signal": "WAIT", "reason": "No valid signals"}
    return {
        "symbol": signal.symbol.upper(),
        "direction": "LONG" if signal.direction == 1 else "SHORT",
        "confidence": round(signal.confidence * 100, 1),
        "entry_price": round(signal.entry_price, 2),
        "sl": round(signal.sl_adaptive, 2),
        "model": signal.model_version,
        "timestamp": signal.timestamp.isoformat(),
    }
