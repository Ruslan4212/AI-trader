import os, sys, numpy as np, pandas as pd
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.features import compute_technical_indicators, get_feature_columns
from backtest.backtest_engine import BacktestEngine
import yaml
import xgboost as xgb
import optuna
from sklearn.metrics import accuracy_score, roc_auc_score

class XGBoostStrategy:
    def __init__(self, config):
        self.config = config
        self.model = None
        self.feature_cols = get_feature_columns()
        
    def train(self, train_df):
        print("  Computing features...")
        feature_dfs = []
        for symbol in train_df["symbol"].unique():
            sym_df = train_df[train_df["symbol"] == symbol].sort_values("time").copy()
            feat_df = compute_technical_indicators(sym_df)
            feature_dfs.append(feat_df)
        
        features = pd.concat(feature_dfs, ignore_index=True)
        features["target"] = (features.groupby("symbol")["close"].shift(-1) > features["close"]).astype(int)
        features = features.dropna()
        
        X = features[self.feature_cols].values
        y = features["target"].values
        
        val_size = int(len(X) * 0.2)
        X_tr, y_tr = X[:-val_size], y[:-val_size]
        X_val, y_val = X[-val_size:], y[-val_size:]
        
        print(f"  Training samples: {len(X_tr)}, Validation: {len(X_val)}")
        print(f"  Balance: up={y.mean():.1%}")
        
        # Optuna optimization for XGBoost
        def objective(trial):
            params = {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "booster": trial.suggest_categorical("booster", ["gbtree", "dart"]),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.003, 0.03, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "gamma": trial.suggest_float("gamma", 0.0, 1.0),
                "verbosity": 0,
            }
            
            dtrain = xgb.DMatrix(X_tr, label=y_tr)
            dval = xgb.DMatrix(X_val, label=y_val)
            
            model = xgb.train(
                params,
                dtrain,
                num_boost_round=200,
                evals=[(dval, "val")],
                early_stopping_rounds=30,
                verbose_eval=False,
            )
            
            pred = model.predict(dval)
            return -roc_auc_score(y_val, pred)
        
        print("  Running Optuna hyperparameter optimization (50 trials)...")
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=50, show_progress_bar=True)
        
        print(f"  Best params: {study.best_params}")
        print(f"  Best ROC-AUC: {-study.best_value:.4f}")
        
        # Train final model
        best_params = study.best_params
        best_params.update({"objective": "binary:logistic", "verbosity": 0})
        
        dtrain_full = xgb.DMatrix(X_tr, label=y_tr)
        dval_full = xgb.DMatrix(X_val, label=y_val)
        
        self.model = xgb.train(
            best_params,
            dtrain_full,
            num_boost_round=500,
            evals=[(dval_full, "val")],
            early_stopping_rounds=50,
            verbose_eval=False,
        )
        
        # Final evaluation
        train_pred = self.model.predict(xgb.DMatrix(X_tr))
        val_pred = self.model.predict(xgb.DMatrix(X_val))
        print(f"  Final Train ACC: {accuracy_score(y_tr, (train_pred>0.5).astype(int)):.4f}")
        print(f"  Final Val ACC:   {accuracy_score(y_val, (val_pred>0.5).astype(int)):.4f}")
        print(f"  Final Val AUC:   {roc_auc_score(y_val, val_pred):.4f}")
        
        return self.model
    
    def predict(self, test_df):
        feature_dfs = []
        for symbol in test_df["symbol"].unique():
            sym_df = test_df[test_df["symbol"] == symbol].sort_values("time").copy()
            feat_df = compute_technical_indicators(sym_df)
            feature_dfs.append(feat_df)
        
        test_features = pd.concat(feature_dfs, ignore_index=True)
        test_features = test_features.ffill().bfill().fillna(0)
        test_features = test_features.dropna(subset=self.feature_cols).copy()
        
        X = test_features[self.feature_cols].values
        predictions = self.model.predict(xgb.DMatrix(X))
        
        return test_features, predictions
