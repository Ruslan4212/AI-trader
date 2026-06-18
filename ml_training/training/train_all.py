import os
import sys
import numpy as np
import pandas as pd
import yaml
import json
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.moex_loader import load_data, train_val_split
from data.features import prepare_features, create_target, get_feature_columns
from models.model_a_tft import TFTTrainer
from models.model_b_lstm import LSTMTrainer
from models.model_c_lgbm import LightGBMTrainer
from models.model_d_rl import RLAgentTrainer
from backtest.backtest_engine import BacktestEngine


def main():
    # Load config
    with open("configs/train_config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    os.makedirs("models/saved", exist_ok=True)
    
    print("=" * 60)
    print("AI Quant Trading Platform — ML Training Pipeline")
    print("=" * 60)
    
    # 1. Load data
    print("\n[1/6] Loading data...")
    df = load_data(use_synthetic=True)
    print(f"Loaded {len(df)} rows")
    
    # 2. Feature engineering
    print("\n[2/6] Computing features...")
    df = prepare_features(df)
    df = create_target(df, horizon=1)
    df = df.dropna()
    
    feature_cols = get_feature_columns()
    print(f"Features: {len(feature_cols)}")
    
    # 3. Train/Val split
    print("\n[3/6] Splitting data...")
    train_df, val_df = train_val_split(df, val_split=0.2)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")
    
    X_train = train_df[feature_cols].values
    y_train = train_df["target"].values
    X_val = val_df[feature_cols].values
    y_val = val_df["target"].values
    
    # 4. Train models
    results = {}
    
    # Model A: TFT
    print("\n[4/6] Training Model A — Temporal Fusion Transformer...")
    tft_trainer = TFTTrainer(config)
    try:
        tft_result = tft_trainer.train(X_train, y_train, X_val, y_val, feature_cols)
        results["tft"] = tft_result
        tft_trainer.save("models/saved")
        print(f"TFT done: {tft_result}")
    except Exception as e:
        print(f"TFT failed: {e}")
        results["tft"] = {"error": str(e)}
    
    # Model B: LSTM
    print("\n[5/6] Training Model B — LSTM...")
    lstm_trainer = LSTMTrainer(config, model_type="lstm")
    try:
        lstm_result = lstm_trainer.train(X_train, y_train, X_val, y_val)
        results["lstm"] = lstm_result
        lstm_trainer.save("models/saved")
        print(f"LSTM done: {lstm_result}")
    except Exception as e:
        print(f"LSTM failed: {e}")
        results["lstm"] = {"error": str(e)}
    
    # Model C: LightGBM
    print("\n[6/6] Training Model C — LightGBM...")
    lgbm_trainer = LightGBMTrainer(config)
    try:
        lgbm_result = lgbm_trainer.train(X_train, y_train, X_val, y_val, feature_cols)
        results["lgbm"] = lgbm_result
        lgbm_trainer.save("models/saved")
        print(f"LightGBM done: {lgbm_result}")
    except Exception as e:
        print(f"LightGBM failed: {e}")
        results["lgbm"] = {"error": str(e)}
    
    print(f"\nTraining complete! Results saved to models/saved/")
    
    # Save training results
    with open("models/saved/training_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print("\nRun MLFlow UI to view experiments:")
    print("  mlflow ui --port 5000")


if __name__ == "__main__":
    main()
