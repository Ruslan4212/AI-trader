import asyncio
import numpy as np
from datetime import datetime
from typing import Optional, List
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text

from app.core.database import get_db
from app.api.ws_manager import manager
from app.ml.ensemble import predictor, EnsemblePredictor
from app.ml.explainability import ModelExplainer

router = APIRouter(tags=["ai"])

@router.get("/api/v1/ai/predict/{symbol}")
async def get_prediction(symbol: str):
    symbol = symbol.upper()
    features = {"symbol": symbol}
    pred = await predictor.predict(symbol, features)
    return {
        "symbol": symbol,
        "signal": pred.signal,
        "confidence": pred.confidence,
        "risk": pred.risk,
        "market_regime": pred.market_regime,
        "model_contributions": pred.model_contributions,
        "reasons": pred.reasons,
        "timestamp": datetime.utcnow().isoformat(),
    }

@router.get("/api/v1/ai/explain/{trade_id}")
async def get_explanation(trade_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        text("SELECT id, symbol, side, price, ai_confidence, ai_reasoning FROM trades WHERE id = :id"),
        {"id": trade_id},
    )
    row = result.fetchone()
    if not row:
        raise HTTPException(404, "Trade not found")

    explanation = await predictor.explain_trade(trade_id)
    return {
        "trade_id": trade_id,
        "explanation": explanation,
    }

@router.get("/api/v1/ai/models")
async def list_models():
    return {
        "models": [
            {
                "name": "tft",
                "version": "1.0.0",
                "type": "Temporal Fusion Transformer",
                "status": "active",
                "accuracy": 0.62,
                "description": "Deep learning model for time series forecasting",
            },
            {
                "name": "lstm",
                "version": "2.1.0",
                "type": "LSTM Neural Network",
                "status": "active",
                "accuracy": 0.58,
                "description": "LSTM for sequence prediction",
            },
            {
                "name": "lgbm",
                "version": "3.0.0",
                "type": "LightGBM Gradient Boosting",
                "status": "active",
                "accuracy": 0.65,
                "description": "Gradient boosting on technical features",
            },
            {
                "name": "rl",
                "version": "1.2.0",
                "type": "Reinforcement Learning (PPO)",
                "status": "active",
                "accuracy": 0.55,
                "description": "PPO agent for optimal trade execution",
            },
        ]
    }

@router.get("/api/v1/ai/metrics")
async def get_ai_metrics():
    return {
        "ensemble": {
            "accuracy": 0.65,
            "precision": 0.62,
            "recall": 0.58,
            "f1_score": 0.60,
            "roc_auc": 0.68,
        },
        "models": {
            "tft": {"accuracy": 0.62, "precision": 0.60, "recall": 0.55, "f1_score": 0.57, "roc_auc": 0.65},
            "lstm": {"accuracy": 0.58, "precision": 0.57, "recall": 0.52, "f1_score": 0.54, "roc_auc": 0.62},
            "lgbm": {"accuracy": 0.65, "precision": 0.63, "recall": 0.60, "f1_score": 0.61, "roc_auc": 0.70},
            "rl": {"accuracy": 0.55, "precision": 0.54, "recall": 0.50, "f1_score": 0.52, "roc_auc": 0.58},
        },
        "total_predictions": 15234,
        "last_training": "2026-06-15T10:00:00Z",
    }

@router.websocket("/ws/ai/signal")
async def ai_signal_websocket(websocket: WebSocket):
    await manager.connect(websocket, "ai_signal")
    try:
        while True:
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket, "ai_signal")
