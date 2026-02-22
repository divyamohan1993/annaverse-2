"""
Anomaly Detection - Ana-Verse 2.0 Competition
Complete Solution for Maximum F1 Score & Accuracy
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTETomek
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("ANOMALY DETECTION - ANA-VERSE 2.0")
print("=" * 60)

# Load data
print("\n[1] Loading data...")
train = pd.read_parquet('train.parquet')
test = pd.read_parquet('test.parquet')
sample_sub = pd.read_parquet('sample_submission.parquet')

# Convert target to int (it's stored as string)
train['target'] = train['target'].astype(int)

print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")
target_counts = train['target'].value_counts().sort_index()
print(f"Target distribution:\n{target_counts}")
print(f"Imbalance ratio: {target_counts.iloc[0] / target_counts.iloc[1]:.1f}:1")

# Feature Engineering
print("\n[2] Feature Engineering...")

def create_features(df):
    """Create comprehensive features"""
    df = df.copy()
    sensors = ['X1', 'X2', 'X3', 'X4', 'X5']
    
    # Basic statistics across sensors
    df['sensor_mean'] = df[sensors].mean(axis=1)
    df['sensor_std'] = df[sensors].std(axis=1)
    df['sensor_min'] = df[sensors].min(axis=1)
    df['sensor_max'] = df[sensors].max(axis=1)
    df['sensor_range'] = df['sensor_max'] - df['sensor_min']
    df['sensor_sum'] = df[sensors].sum(axis=1)
    df['sensor_median'] = df[sensors].median(axis=1)
    
    # Coefficient of variation
    df['sensor_cv'] = df['sensor_std'] / (df['sensor_mean'] + 1e-8)
    
    # Ratios between sensors
    df['X1_X2_ratio'] = df['X1'] / (df['X2'] + 1e-8)
    df['X1_X3_ratio'] = df['X1'] / (df['X3'] + 1e-8)
    df['X1_X4_ratio'] = df['X1'] / (df['X4'] + 1e-8)
    df['X1_X5_ratio'] = df['X1'] / (df['X5'] + 1e-8)
    df['X2_X3_ratio'] = df['X2'] / (df['X3'] + 1e-8)
    df['X2_X4_ratio'] = df['X2'] / (df['X4'] + 1e-8)
    df['X2_X5_ratio'] = df['X2'] / (df['X5'] + 1e-8)
    df['X3_X4_ratio'] = df['X3'] / (df['X4'] + 1e-8)
    df['X3_X5_ratio'] = df['X3'] / (df['X5'] + 1e-8)
    df['X4_X5_ratio'] = df['X4'] / (df['X5'] + 1e-8)
    
    # Differences
    df['X1_X2_diff'] = df['X1'] - df['X2']
    df['X1_X5_diff'] = df['X1'] - df['X5']
    df['X2_X5_diff'] = df['X2'] - df['X5']
    df['X3_X4_diff'] = df['X3'] - df['X4']
    
    # Products
    df['X1_X2_prod'] = df['X1'] * df['X2']
    df['X3_X4_prod'] = df['X3'] * df['X4']
    df['X1_X5_prod'] = df['X1'] * df['X5']
    
    # Squared values
    for s in sensors:
        df[f'{s}_sq'] = df[s] ** 2
    
    # Log transforms (with shift for positive values)
    for s in sensors:
        df[f'{s}_log'] = np.log1p(np.abs(df[s]))
    
    # Time-based features
    if 'Date' in df.columns:
        df['hour'] = df['Date'].dt.hour
        df['dayofweek'] = df['Date'].dt.dayofweek
        df['month'] = df['Date'].dt.month
        df['day'] = df['Date'].dt.day
        df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
        df['quarter'] = df['Date'].dt.quarter
        
        # Cyclical encoding for time features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
    
    # Distance from mean for each sensor
    for s in sensors:
        df[f'{s}_dist_mean'] = np.abs(df[s] - df[s].mean())
    
    return df

train_fe = create_features(train)
test_fe = create_features(test)
print(f"Features after engineering: {train_fe.shape[1]}")

# Prepare features
exclude_cols = ['Date', 'target']
feature_cols = [c for c in train_fe.columns if c not in exclude_cols]
print(f"Number of features: {len(feature_cols)}")

X = train_fe[feature_cols].values
y = train_fe['target'].values
X_test = test_fe[feature_cols].values

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
print(f"\nTrain size: {X_train.shape[0]}, Val size: {X_val.shape[0]}")

# Scale features
print("\n[3] Scaling features...")
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Handle class imbalance
print("\n[4] Handling class imbalance with SMOTE...")
smote = SMOTE(random_state=42, sampling_strategy=0.3)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
print(f"After SMOTE: {X_train_resampled.shape[0]} samples")
print(f"Class distribution: {np.bincount(y_train_resampled)}")

# Train models
print("\n[5] Training models...")

# Model 1: LightGBM (fast and effective)
print("  Training LightGBM...")
lgb = LGBMClassifier(
    n_estimators=500,
    max_depth=12,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    verbose=-1,
    n_jobs=-1,
    class_weight='balanced'
)
lgb.fit(X_train_resampled, y_train_resampled)
lgb_pred = lgb.predict(X_val_scaled)
print(f"  LightGBM - F1: {f1_score(y_val, lgb_pred):.4f}, Acc: {accuracy_score(y_val, lgb_pred):.4f}")

# Model 2: XGBoost
print("  Training XGBoost...")
xgb = XGBClassifier(
    n_estimators=500,
    max_depth=10,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss',
    n_jobs=-1,
    scale_pos_weight=50
)
xgb.fit(X_train_resampled, y_train_resampled)
xgb_pred = xgb.predict(X_val_scaled)
print(f"  XGBoost - F1: {f1_score(y_val, xgb_pred):.4f}, Acc: {accuracy_score(y_val, xgb_pred):.4f}")

# Model 3: CatBoost
print("  Training CatBoost...")
cb = CatBoostClassifier(
    iterations=500,
    depth=10,
    learning_rate=0.05,
    l2_leaf_reg=3,
    random_state=42,
    verbose=0,
    auto_class_weights='Balanced'
)
cb.fit(X_train_resampled, y_train_resampled)
cb_pred = cb.predict(X_val_scaled)
print(f"  CatBoost - F1: {f1_score(y_val, cb_pred):.4f}, Acc: {accuracy_score(y_val, cb_pred):.4f}")

# Model 4: Random Forest
print("  Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)
rf.fit(X_train_resampled, y_train_resampled)
rf_pred = rf.predict(X_val_scaled)
print(f"  Random Forest - F1: {f1_score(y_val, rf_pred):.4f}, Acc: {accuracy_score(y_val, rf_pred):.4f}")

# Ensemble: Voting
print("\n[6] Creating Ensemble...")
# Soft voting with probability averaging
lgb_proba = lgb.predict_proba(X_val_scaled)[:, 1]
xgb_proba = xgb.predict_proba(X_val_scaled)[:, 1]
cb_proba = cb.predict_proba(X_val_scaled)[:, 1]
rf_proba = rf.predict_proba(X_val_scaled)[:, 1]

# Weighted ensemble (give more weight to better models)
ensemble_proba = 0.3 * lgb_proba + 0.3 * xgb_proba + 0.25 * cb_proba + 0.15 * rf_proba

# Find optimal threshold
print("\n[7] Finding optimal threshold...")
best_f1 = 0
best_threshold = 0.5
for thresh in np.arange(0.1, 0.9, 0.01):
    preds = (ensemble_proba >= thresh).astype(int)
    f1 = f1_score(y_val, preds)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = thresh

print(f"Best threshold: {best_threshold:.2f}")
ensemble_pred = (ensemble_proba >= best_threshold).astype(int)
print(f"\nEnsemble Performance:")
print(f"  F1 Score: {f1_score(y_val, ensemble_pred):.4f}")
print(f"  Accuracy: {accuracy_score(y_val, ensemble_pred):.4f}")

print("\nClassification Report:")
print(classification_report(y_val, ensemble_pred, target_names=['Normal', 'Anomaly']))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, ensemble_pred))

# Retrain on full data for final submission
print("\n[8] Retraining on FULL data...")
X_full_scaled = scaler.fit_transform(X)
X_test_final = scaler.transform(X_test)

# Apply SMOTE to full data
X_full_resampled, y_full_resampled = smote.fit_resample(X_full_scaled, y)
print(f"Full data after SMOTE: {X_full_resampled.shape[0]} samples")

# Retrain all models
print("  Retraining LightGBM...")
lgb.fit(X_full_resampled, y_full_resampled)

print("  Retraining XGBoost...")
xgb.fit(X_full_resampled, y_full_resampled)

print("  Retraining CatBoost...")
cb.fit(X_full_resampled, y_full_resampled)

print("  Retraining Random Forest...")
rf.fit(X_full_resampled, y_full_resampled)

# Final predictions
print("\n[9] Generating final predictions...")
lgb_test_proba = lgb.predict_proba(X_test_final)[:, 1]
xgb_test_proba = xgb.predict_proba(X_test_final)[:, 1]
cb_test_proba = cb.predict_proba(X_test_final)[:, 1]
rf_test_proba = rf.predict_proba(X_test_final)[:, 1]

final_proba = 0.3 * lgb_test_proba + 0.3 * xgb_test_proba + 0.25 * cb_test_proba + 0.15 * rf_test_proba
final_predictions = (final_proba >= best_threshold).astype(int)

print(f"Prediction distribution: {np.bincount(final_predictions)}")
print(f"Anomaly rate: {final_predictions.mean()*100:.2f}%")

# Create submission
print("\n[10] Creating submission file...")
submission = pd.DataFrame({
    'ID': sample_sub['ID'],
    'target': final_predictions
})
submission.to_parquet('submission.parquet', index=False)
print(f"Submission saved to submission.parquet")
print(f"Submission shape: {submission.shape}")
print(submission.head(10))

print("\n" + "=" * 60)
print("DONE! Submit 'submission.parquet' to the competition.")
print("=" * 60)
