import numpy as np
from typing import Dict, List
import shap

class ModelExplainer:
    @staticmethod
    def generate_shap_values(model, features: np.ndarray, feature_names: List[str]) -> Dict:
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(features)

            explanations = {}
            for i, name in enumerate(feature_names):
                explanations[name] = float(shap_values[0][i])

            sorted_explanations = sorted(
                explanations.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            )

            return {
                "shap_values": explanations,
                "top_features": [
                    {"name": name, "impact": round(float(value), 4)}
                    for name, value in sorted_explanations[:5]
                ],
                "base_value": float(explainer.expected_value),
            }
        except Exception as e:
            return {"error": str(e)}

    @staticmethod
    def generate_natural_language_explanation(
        signal: str,
        confidence: float,
        top_features: List[Dict],
        market_regime: str,
    ) -> List[str]:
        reasons = []

        if signal == "BUY":
            if confidence > 70:
                reasons.append("Сильный сигнал к покупке")
            else:
                reasons.append("Умеренный сигнал к покупке")
        elif signal == "SELL":
            if confidence > 70:
                reasons.append("Сильный сигнал к продаже")
            else:
                reasons.append("Умеренный сигнал к продаже")
        else:
            reasons.append("Рекомендуется удержание позиции")

        for feat in top_features[:3]:
            if feat["impact"] > 0:
                reasons.append(f"Позитивное влияние {feat['name']}: +{abs(feat['impact']):.3f}")
            else:
                reasons.append(f"Негативное влияние {feat['name']}: -{abs(feat['impact']):.3f}")

        regime_names = {
            "trending_up": "Рынок в восходящем тренде",
            "trending_down": "Рынок в нисходящем тренде",
            "mean_reverting": "Рынок в боковике",
            "high_volatility": "Повышенная волатильность",
        }
        reasons.append(f"Режим рынка: {regime_names.get(market_regime, market_regime)}")

        return reasons
