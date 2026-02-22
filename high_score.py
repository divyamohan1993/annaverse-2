"""
High-Performance Anomaly Detection - FIXED
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import f1_score, accuracy_score
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("HIGH-PERFORMANCE ANOMALY DETECTION")
print("="*60)

# Load data
print("\n[1] Loading data...")
train = pd.read_parquet('train.parquet')
test = pd.read_parquet('test.parquet')
train['target'] = train['target'].astype(int)
print(f"Train: {len(train):,}, Test: {len(test):,}")

# Feature Engineering
print("\n[2] Feature Engineering...")

def create_features(df):
    df = df.copy()
    sensors = ['X1', 'X2', 'X3', 'X4', 'X5']
    
    # Basic stats
    df['mean'] = df[sensors].mean(axis=1)
    df['std'] = df[sensors].std(axis=1).fillna(0)
    df['min'] = df[sensors].min(axis=1)
    df['max'] = df[sensors].max(axis=1)
    df['range'] = df['max'] - df['min']
    df['sum'] = df[sensors].sum(axis=1)
    
    # Safe ratios
    for i, s1 in enumerate(sensors):
        for s2 in sensors[i+1:]:
            denom = df[s2].replace(0, 1e-8)
            df[f'{s1}_{s2}_ratio'] = (df[s1] / denom).clip(-100, 100)
            df[f'{s1}_{s2}_diff'] = df[s1] - df[s2]
    
    # Polynomial
    for s in sensors:
        df[f'{s}_sq'] = df[s] ** 2
    
    # Time features
    if 'Date' in df.columns:
        df['hour'] = df['Date'].dt.hour
        df['dayofweek'] = df['Date'].dt.dayofweek
    
    return df

train_fe = create_features(train)
test_fe = create_features(test)

exclude = ['Date', 'target', 'ID']
features = [c for c in train_fe.columns if c not in exclude]
print(f"Total features: {len(features)}")

X = train_fe[features].astype(np.float32).values
y = train_fe['target'].values
X_test = test_fe[features].astype(np.float32).values
test_ids = test['ID'].values

# Clean inf/nan
def clean_data(arr):
    arr = np.nan_to_num(arr, nan=0.0, posinf=1e10, neginf=-1e10)
    arr = np.clip(arr, -1e10, 1e10)
    return arr.astype(np.float32)

X = clean_data(X)
X_test = clean_data(X_test)

# Split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
print(f"Train: {len(X_train):,}, Val: {len(X_val):,}")

# Scaling
print("\n[3] Scaling...")
scaler = RobustScaler()
X_train_s = clean_data(scaler.fit_transform(X_train))
X_val_s = clean_data(scaler.transform(X_val))
X_test_s = clean_data(scaler.transform(X_test))

# SMOTE
print("\n[4] SMOTE resampling...")
smote = SMOTE(random_state=42, sampling_strategy=0.5)
X_res, y_res = smote.fit_resample(X_train_s, y_train)
X_res = clean_data(X_res)
print(f"After SMOTE: {np.bincount(y_res)}")

# Train models
print("\n[5] Training models...")

# LightGBM
print("  Training LightGBM...")
lgb = LGBMClassifier(
    n_estimators=500,
    max_depth=12,
    learning_rate=0.03,
    num_leaves=127,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1,
    n_jobs=-1,
    class_weight='balanced'
)
lgb.fit(X_res, y_res)

# CatBoost
print("  Training CatBoost...")
cb = CatBoostClassifier(
    iterations=500,
    depth=10,
    learning_rate=0.03,
    random_state=42,
    verbose=0,
    auto_class_weights='Balanced'
)
cb.fit(X_res, y_res)

# Evaluate
print("\n[6] Evaluating models...")
models = {'lgb': lgb, 'cb': cb}
for name, model in models.items():
    pred = model.predict(X_val_s)
    f1 = f1_score(y_val, pred)
    acc = accuracy_score(y_val, pred)
    print(f"  {name}: F1={f1:.4f}, Acc={acc:.4f}")

# Ensemble optimization
print("\n[7] Optimizing ensemble...")
probas = {name: model.predict_proba(X_val_s)[:, 1] for name, model in models.items()}

best_f1 = 0
best_w = 0.5
best_t = 0.3

for w in np.arange(0.3, 0.8, 0.05):
    ens_proba = w*probas['lgb'] + (1-w)*probas['cb']
    for t in np.arange(0.1, 0.6, 0.02):
        pred = (ens_proba >= t).astype(int)
        f1 = f1_score(y_val, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_w = w
            best_t = t

print(f"  Best weight (LGB): {best_w:.2f}")
print(f"  Best threshold: {best_t:.2f}")
print(f"  Best validation F1: {best_f1:.4f}")

# Full data retrain
print("\n[8] Retraining on FULL data...")
X_full_s = clean_data(scaler.fit_transform(X))
X_test_final = clean_data(scaler.transform(X_test))

X_full_res, y_full_res = smote.fit_resample(X_full_s, y)
X_full_res = clean_data(X_full_res)

print("  Retraining LightGBM...")
lgb.fit(X_full_res, y_full_res)

print("  Retraining CatBoost...")
cb.fit(X_full_res, y_full_res)

# Final predictions
print("\n[9] Generating predictions...")
lgb_proba = lgb.predict_proba(X_test_final)[:, 1]
cb_proba = cb.predict_proba(X_test_final)[:, 1]
final_proba = best_w*lgb_proba + (1-best_w)*cb_proba
final_predictions = (final_proba >= best_t).astype(int)

print(f"Predictions: Normal={sum(final_predictions==0):,}, Anomaly={sum(final_predictions==1):,}")

# Save
submission = pd.DataFrame({'ID': test_ids, 'target': final_predictions.astype(str)})
submission.to_csv('submission.csv', index=False)
print("\n[10] Saved submission.csv")
print(submission.head(10))
print("\nDONE!")
