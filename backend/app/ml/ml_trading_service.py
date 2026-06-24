"""
ML Trading Service - Integration of trained LightGBM models for live trading.

Loads pre-trained models from ml_training/models/saved/ and provides
real-time predictions for crypto trading decisions.
"""
import os
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from collections import deque
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Path to models directory - works both in Docker (/app) and local development
MODELS_DIR = Path("/app/ml_training/models/saved")
if not MODELS_DIR.exists():
    # Fallback for local development
    MODELS_DIR = Path(__file__).parent.parent.parent.parent / "ml_training" / "models" / "saved"


@dataclass
class MLPrediction:
    symbol: str
    signal: str  # BUY, SELL, HOLD
    confidence: float
    predicted_return: float
    features: Dict[str, float]
    model_version: str
    timestamp: datetime


@dataclass
class RegimeDetection:
    regime: str  # bull, bear, sideways
    confidence: float
    adx: float
    trend_strength: float


class MLFeatureEngine:
    """Compute features for ML model from price data."""

    def __init__(self, lookback: int = 200):
        self.lookback = lookback
        self.price_history: Dict[str, deque] = {}

    def update(self, symbol: str, price: float, volume: float = 0.0):
        if symbol not in self.price_history:
            self.price_history[symbol] = deque(maxlen=self.lookback)
        self.price_history[symbol].append({
            "price": price,
            "volume": volume,
            "time": datetime.utcnow(),
        })

    def get_features(self, symbol: str) -> Optional[Dict[str, float]]:
        """Compute technical features for ML model."""
        data = self.price_history.get(symbol, [])
        if len(data) < 50:
            return None

        prices = np.array([d["price"] for d in data])
        volumes = np.array([d["volume"] for d in data])

        features = {}

        # Returns
        for w in [1, 3, 5, 10, 20]:
            if len(prices) > w:
                features[f"return_{w}"] = (prices[-1] / prices[-w-1] - 1) if prices[-w-1] != 0 else 0
            else:
                features[f"return_{w}"] = 0

        # Volatility
        if len(prices) > 20:
            log_returns = np.diff(np.log(prices[-21:]))
            features["volatility_20"] = float(np.std(log_returns))
        else:
            features["volatility_20"] = 0

        # RSI
        features["rsi_14"] = self._compute_rsi(prices, 14)

        # MACD
        macd_line, signal_line, histogram = self._compute_macd(prices)
        features["macd_hist"] = histogram

        # Bollinger Bands
        bb_width, pct_b = self._compute_bollinger(prices)
        features["bb_width"] = bb_width
        features["bb_pct_b"] = pct_b

        # EMA ratios
        if len(prices) >= 50:
            ema_12 = pd.Series(prices).ewm(span=12, adjust=False).mean().iloc[-1]
            ema_50 = pd.Series(prices).ewm(span=50, adjust=False).mean().iloc[-1]
            features["close_ema_12"] = prices[-1] / ema_12 if ema_12 != 0 else 1
            features["close_ema_50"] = prices[-1] / ema_50 if ema_50 != 0 else 1
            features["ema_12_50"] = ema_12 / ema_50 if ema_50 != 0 else 1
        else:
            features["close_ema_12"] = 1
            features["close_ema_50"] = 1
            features["ema_12_50"] = 1

        # Volume ratio
        if len(volumes) >= 20 and np.sum(volumes[-20:]) > 0:
            features["volume_ratio"] = volumes[-1] / (np.mean(volumes[-20:]) + 1e-8)
        else:
            features["volume_ratio"] = 1

        # Price position
        if len(prices) >= 20:
            high_20 = np.max(prices[-20:])
            low_20 = np.min(prices[-20:])
            features["price_position"] = (prices[-1] - low_20) / (high_20 - low_20 + 1e-8)
        else:
            features["price_position"] = 0.5

        return features

    def _compute_rsi(self, prices: np.ndarray, period: int = 14) -> float:
        if len(prices) < period + 1:
            return 50.0
        delta = np.diff(prices[-period-1:])
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = np.mean(gain)
        avg_loss = np.mean(loss)
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    def _compute_macd(self, prices: np.ndarray) -> Tuple[float, float, float]:
        if len(prices) < 26:
            return 0, 0, 0
        ema_12 = pd.Series(prices).ewm(span=12, adjust=False).mean()
        ema_26 = pd.Series(prices).ewm(span=26, adjust=False).mean()
        macd_line = ema_12 - ema_26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        histogram = macd_line.iloc[-1] - signal_line.iloc[-1]
        return float(macd_line.iloc[-1]), float(signal_line.iloc[-1]), float(histogram)

    def _compute_bollinger(self, prices: np.ndarray, window: int = 20) -> Tuple[float, float]:
        if len(prices) < window:
            return 0, 0.5
        sma = np.mean(prices[-window:])
        std = np.std(prices[-window:])
        upper = sma + 2 * std
        lower = sma - 2 * std
        width = (upper - lower) / sma if sma != 0 else 0
        pct_b = (prices[-1] - lower) / (upper - lower) if (upper - lower) != 0 else 0.5
        return float(width), float(pct_b)


class MLTradingService:
    """
    ML-powered trading service using pre-trained LightGBM models.
    """

    def __init__(self):
        self.models: Dict[str, any] = {}
        self.feature_engine = MLFeatureEngine(lookback=200)
        self.predictions: Dict[str, MLPrediction] = {}
        self.regime_cache: Dict[str, RegimeDetection] = {}
        self.auto_trade_enabled = True
        self.min_confidence = 0.5
        self.model_version = "crypto_production_v1"
        self._feature_names: List[str] = []

        # Load models on init
        self._load_models()

    def _load_models(self):
        """Load pre-trained ML models."""
        print("[ML] Loading models...")
        
        # Production pickle model (trained with matching features)
        pickle_model_path = Path("/app/app/ml/saved_models/crypto_production_model.pkl")
        if not pickle_model_path.exists():
            pickle_model_path = Path(__file__).parent / "saved_models" / "crypto_production_model.pkl"
        
        print(f"[ML] Looking for model at: {pickle_model_path}")
        print(f"[ML] Path exists: {pickle_model_path.exists()}")
        
        if pickle_model_path.exists():
            try:
                import pickle
                with open(pickle_model_path, "rb") as f:
                    model_data = pickle.load(f)
                self.models["crypto_production"] = model_data
                self._feature_names = model_data.get("feature_names", [])
                print(f"[ML] ✓ Loaded production model")
                print(f"[ML]   Features: {len(self._feature_names)}")
                print(f"[ML]   Training samples: {model_data.get('n_samples', 'unknown')}")
            except Exception as e:
                print(f"[ML] ✗ Failed to load production model: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"[ML] ✗ Production model not found")

        # Legacy lgbm Booster models (for reference)
        model_files = {
            "lgbm_10min": MODELS_DIR / "lgbm_10min_model.txt",
            "lgbm_2023_2025": MODELS_DIR / "lgbm_model_2023_2025.txt",
            "moex_lgbm": MODELS_DIR / "moex_lgbm.txt",
        }

        for name, path in model_files.items():
            if path.exists():
                try:
                    import lightgbm as lgb
                    self.models[name] = lgb.Booster(model_file=str(path))
                    print(f"[ML] ✓ Loaded legacy model: {name}")
                except Exception as e:
                    print(f"[ML] ✗ Legacy model {name} incompatible: {e}")

        if not self.models:
            print("[ML] ✗ No ML models loaded. Using fallback strategy.")
        else:
            print(f"[ML] ✓ Total models loaded: {len(self.models)}")

    def update_price(self, symbol: str, price: float, volume: float = 0.0):
        """Update price data and compute features."""
        self.feature_engine.update(symbol, price, volume)

    def predict(self, symbol: str) -> Optional[MLPrediction]:
        """Generate ML prediction for a symbol."""
        features = self.feature_engine.get_features(symbol)
        if not features:
            return None

        # Get prediction from production model
        predicted_return = 0.0
        model_used = None

        if "crypto_production" in self.models:
            try:
                model_data = self.models["crypto_production"]
                model = model_data["model"]
                feature_names = model_data.get("feature_names", [])
                
                # Build feature array in correct order
                feature_values = [features.get(f, 0.0) for f in feature_names]
                X = np.array(feature_values).reshape(1, -1)
                
                pred = model.predict(X)[0]
                predicted_return = float(pred)
                model_used = "crypto_production_v1"
            except Exception as e:
                logger.debug(f"Production model prediction failed: {e}")

        # Fallback: use heuristic if no model works
        if model_used is None:
            predicted_return = self._heuristic_prediction(features)
            model_used = "heuristic"

        # Convert prediction to signal
        signal = "HOLD"
        confidence = 0.5

        if predicted_return > 0.005:  # > 0.5% expected return
            signal = "BUY"
            confidence = min(0.95, 0.5 + abs(predicted_return) * 10)
        elif predicted_return < -0.005:  # < -0.5% expected return
            signal = "SELL"
            confidence = min(0.95, 0.5 + abs(predicted_return) * 10)
        else:
            confidence = 0.3

        prediction = MLPrediction(
            symbol=symbol,
            signal=signal,
            confidence=confidence,
            predicted_return=predicted_return,
            features=features,
            model_version=model_used,
            timestamp=datetime.utcnow(),
        )

        self.predictions[symbol] = prediction
        return prediction

    def _heuristic_prediction(self, features: Dict[str, float]) -> float:
        """Fallback heuristic prediction when ML model unavailable."""
        score = 0.0

        # RSI signals
        rsi = features.get("rsi_14", 50)
        if rsi < 30:
            score += 0.02  # Oversold, expect bounce
        elif rsi > 70:
            score -= 0.02  # Overbought, expect pullback

        # MACD signal
        macd_hist = features.get("macd_hist", 0)
        score += macd_hist * 0.001

        # Bollinger Bands
        pct_b = features.get("bb_pct_b", 0.5)
        if pct_b < 0.1:
            score += 0.015  # Near lower band
        elif pct_b > 0.9:
            score -= 0.015  # Near upper band

        # Trend (EMA ratios)
        ema_ratio = features.get("ema_12_50", 1)
        if ema_ratio > 1.02:
            score += 0.01  # Uptrend
        elif ema_ratio < 0.98:
            score -= 0.01  # Downtrend

        # Momentum
        ret_5 = features.get("return_5", 0)
        score += ret_5 * 0.5  # Momentum continuation

        return score

    def detect_regime(self, symbol: str) -> RegimeDetection:
        """Detect market regime for a symbol."""
        data = self.feature_engine.price_history.get(symbol, [])
        if len(data) < 50:
            return RegimeDetection("unknown", 0.0, 0.0, 0.0)

        prices = np.array([d["price"] for d in data])

        # Compute ADX-like trend strength
        if len(prices) >= 20:
            returns = np.diff(prices[-20:]) / prices[-20:-1]
            trend_strength = np.abs(np.mean(returns)) * 100
            volatility = np.std(returns)

            # ADX approximation
            adx = trend_strength / (volatility + 1e-8) * 100
        else:
            adx = 0
            trend_strength = 0

        # Determine regime
        if adx > 25:
            # Trending market
            ret_20 = (prices[-1] / prices[-20] - 1) if len(prices) >= 20 else 0
            if ret_20 > 0.05:
                regime = "bull"
            elif ret_20 < -0.05:
                regime = "bear"
            else:
                regime = "sideways"
        else:
            regime = "sideways"

        confidence = min(1.0, adx / 50)

        detection = RegimeDetection(
            regime=regime,
            confidence=confidence,
            adx=adx,
            trend_strength=trend_strength,
        )

        self.regime_cache[symbol] = detection
        return detection

    def get_trading_signal(self, symbol: str) -> Dict:
        """Get combined trading signal from ML + regime detection."""
        prediction = self.predict(symbol)
        regime = self.detect_regime(symbol)

        if prediction is None:
            return {
                "symbol": symbol,
                "signal": "WAIT",
                "confidence": 0,
                "reason": "Insufficient data",
                "regime": regime.regime,
            }

        # Adjust signal based on regime
        signal = prediction.signal
        confidence = prediction.confidence

        # In sideways market, reduce confidence for trend signals
        if regime.regime == "sideways" and signal in ("BUY", "SELL"):
            confidence *= 0.7

        # In strong trend, increase confidence for trend-following signals
        if regime.regime == "bull" and signal == "BUY":
            confidence = min(0.95, confidence * 1.2)
        elif regime.regime == "bear" and signal == "SELL":
            confidence = min(0.95, confidence * 1.2)

        # Generate reason
        reason = f"ML predicts {prediction.predicted_return*100:+.2f}% return ({prediction.model_version})"
        reason += f" | Regime: {regime.regime} (ADX: {regime.adx:.1f})"

        return {
            "symbol": symbol,
            "signal": signal,
            "confidence": round(confidence * 100, 1),
            "predicted_return": round(prediction.predicted_return * 100, 3),
            "reason": reason,
            "regime": regime.regime,
            "regime_confidence": round(regime.confidence * 100, 1),
            "model_version": prediction.model_version,
            "timestamp": prediction.timestamp.isoformat(),
            "auto_trade_ready": confidence >= self.min_confidence and self.auto_trade_enabled,
        }

    def enable_auto_trading(self, enabled: bool, min_confidence: float = 0.6):
        """Enable/disable automatic trading based on ML signals."""
        self.auto_trade_enabled = enabled
        self.min_confidence = min_confidence
        logger.info(f"Auto-trading {'enabled' if enabled else 'disabled'} (min_confidence={min_confidence})")

    def get_status(self) -> Dict:
        """Get ML trading service status."""
        return {
            "models_loaded": len(self.models),
            "model_names": list(self.models.keys()),
            "auto_trade_enabled": self.auto_trade_enabled,
            "min_confidence": self.min_confidence,
            "symbols_tracked": len(self.feature_engine.price_history),
            "predictions_count": len(self.predictions),
            "last_predictions": {
                symbol: {
                    "signal": p.signal,
                    "confidence": round(p.confidence * 100, 1),
                    "predicted_return": round(p.predicted_return * 100, 3),
                    "model": p.model_version,
                }
                for symbol, p in list(self.predictions.items())[-10:]
            },
        }


# Global instance
ml_trading_service = MLTradingService()
