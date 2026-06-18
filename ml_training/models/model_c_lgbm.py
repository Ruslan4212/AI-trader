import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit
import optuna
import mlflow
import shap
import json
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")


class LightGBMTrainer:
    def __init__(self, config: dict):
        self.config = config
        self.model = None
        self.feature_names = []
        self.feature_importance = {}
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              feature_names: list, use_optuna: bool = True) -> Dict:
        self.feature_names = feature_names
        lgbm_cfg = self.config["models"]["lgbm"]
        
        if use_optuna:
            best_params = self._optimize_hyperparams(X_train, y_train, X_val, y_val)
            lgbm_cfg.update(best_params)
        
        train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "num_leaves": lgbm_cfg["num_leaves"],
            "max_depth": lgbm_cfg["max_depth"],
            "learning_rate": lgbm_cfg["learning_rate"],
            "n_estimators": lgbm_cfg["n_estimators"],
            "verbosity": -1,
            "random_state": 42,
        }
        
        mlflow.set_experiment("lgbm_model")
        with mlflow.start_run(run_name="lgbm_training") as run:
            mlflow.log_params(params)
            
            self.model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                callbacks=[
                    lgb.early_stopping(lgbm_cfg["early_stopping_rounds"]),
                    lgb.log_evaluation(50),
                ],
            )
            
            # Feature importance
            importance = self.model.feature_importance(importance_type="gain")
            self.feature_importance = dict(zip(feature_names, importance.tolist()))
            
            # Evaluate
            y_pred = self.model.predict(X_val)
            y_pred_binary = (y_pred > 0.5).astype(int)
            
            metrics = {
                "accuracy": accuracy_score(y_val, y_pred_binary),
                "f1": f1_score(y_val, y_pred_binary),
                "precision": precision_score(y_val, y_pred_binary),
                "recall": recall_score(y_val, y_pred_binary),
                "roc_auc": roc_auc_score(y_val, y_pred),
            }
            mlflow.log_metrics(metrics)
            
            # Log top features
            top_features = sorted(self.feature_importance.items(), key=lambda x: x[1], reverse=True)[:20]
            mlflow.log_params({f"feat_{i}": f"{k}:{v}" for i, (k, v) in enumerate(top_features)})
            
            print(f"LightGBM metrics: {metrics}")
            print(f"Top features: {top_features[:5]}")
        
        return {"run_id": run.info.run_id, **metrics}
    
    def _optimize_hyperparams(self, X_train, y_train, X_val, y_val) -> dict:
        def objective(trial):
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            }
            
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            model = lgb.train(
                {**params, "objective": "binary", "metric": "binary_logloss", "verbosity": -1},
                train_data,
                valid_sets=[val_data],
                num_boost_round=100,
                callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)],
            )
            
            y_pred = model.predict(X_val)
            return -roc_auc_score(y_val, y_pred)
        
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=20, show_progress_bar=False)
        
        print(f"Best LightGBM params: {study.best_params}")
        return study.best_params
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
    
    def explain(self, X: np.ndarray) -> dict:
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X[:1])[0]
        return {
            "shap_values": {name: float(v) for name, v in zip(self.feature_names, shap_values)},
            "base_value": float(explainer.expected_value),
        }
    
    def save(self, path: str):
        self.model.save_model(f"{path}/lgbm_model.txt")
        with open(f"{path}/lgbm_features.json", "w") as f:
            json.dump({"features": self.feature_names, "importance": self.feature_importance}, f)
    
    def load(self, path: str):
        self.model = lgb.Booster(model_file=f"{path}/lgbm_model.txt")
        with open(f"{path}/lgbm_features.json", "r") as f:
            data = json.load(f)
            self.feature_names = data["features"]
            self.feature_importance = data["importance"]
