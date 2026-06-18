import os, sys, numpy as np, pandas as pd
import warnings, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
from data.features import compute_technical_indicators, prepare_features, create_target, get_feature_columns

# 1. Load 10-minute training data
print("Loading 10-minute training data...")
train_df = pd.read_parquet("data/raw/moex_10min_2023_2025.parquet")
print(f"Training data: {len(train_df):,} rows, symbols: {train_df['symbol'].nunique()}")

# 2. Compute features per symbol
print("Computing technical indicators...")
train_features = prepare_features(train_df.copy())

# 3. Create target: predict if next 10-min close will be higher
print("Creating target (horizon=1 candle)...")
train_features = create_target(train_features, horizon=1)

# 4. Drop NaN rows
feature_cols = get_feature_columns()
print(f"Feature columns: {len(feature_cols)}")
train_clean = train_features.dropna(subset=feature_cols + ["target"]).reset_index(drop=True)
print(f"After dropna: {len(train_clean):,} rows")

# 5. Time-based split (last 20% for validation)
train_clean = train_clean.sort_values(["symbol", "time"])
unique_dates = sorted(train_clean["time"].unique())
split_idx = int(len(unique_dates) * 0.8)
val_start_date = unique_dates[split_idx]

train_set = train_clean[train_clean["time"] < val_start_date]
val_set = train_clean[train_clean["time"] >= val_start_date]
print(f"Train: {len(train_set):,} rows ({train_set['time'].min().date()} to {train_set['time'].max().date()})")
print(f"Val: {len(val_set):,} rows ({val_set['time'].min().date()} to {val_set['time'].max().date()})")

# 6. Prepare data
X_train = train_set[feature_cols].values
y_train = train_set["target"].values
X_val = val_set[feature_cols].values
y_val = val_set["target"].values

print(f"X_train: {X_train.shape}, y_train: {y_train.shape}, mean={y_train.mean():.3f}")
print(f"X_val: {X_val.shape}, y_val: {y_val.shape}, mean={y_val.mean():.3f}")

# 7. Train LightGBM with early stopping
print("\nTraining LightGBM...")
lgb_params = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting": "gbdt",
    "num_leaves": 63,
    "max_depth": 10,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbosity": -1,
    "random_state": 42,
    "num_threads": 4,
}

train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_cols)
val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

model = lgb.train(
    lgb_params,
    train_data,
    valid_sets=[train_data, val_data],
    num_boost_round=1000,
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)],
)

# 8. Evaluate
train_pred = model.predict(X_train)
val_pred = model.predict(X_val)

train_auc = roc_auc_score(y_train, train_pred)
val_auc = roc_auc_score(y_val, val_pred)
train_acc = accuracy_score(y_train, (train_pred > 0.5).astype(int))
val_acc = accuracy_score(y_val, (val_pred > 0.5).astype(int))

print(f"\n=== MODEL PERFORMANCE ===")
print(f"Train AUC: {train_auc:.4f} | Train Acc: {train_acc:.4f}")
print(f"Val AUC:   {val_auc:.4f} | Val Acc:   {val_acc:.4f}")

# 9. Feature importance
importance = pd.DataFrame({
    "feature": feature_cols,
    "importance": model.feature_importance(importance_type="gain")
}).sort_values("importance", ascending=False)
print(f"\nTop 10 features:")
for i, row in importance.head(10).iterrows():
    print(f"  {row['feature']:<20} {row['importance']:.4f}")

# 10. Save model
os.makedirs("models/saved", exist_ok=True)
model.save_model("models/saved/lgbm_10min_model.txt")
print(f"\nModel saved to models/saved/lgbm_10min_model.txt")

# Save results
results = {
    "train_auc": round(float(train_auc), 4),
    "val_auc": round(float(val_auc), 4),
    "train_accuracy": round(float(train_acc), 4),
    "val_accuracy": round(float(val_acc), 4),
    "train_rows": len(train_set),
    "val_rows": len(val_set),
    "n_features": len(feature_cols),
    "best_iteration": model.best_iteration,
    "target_mean": float(y_train.mean()),
}

with open("results/lgbm_10min_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"Results saved to results/lgbm_10min_results.json")
