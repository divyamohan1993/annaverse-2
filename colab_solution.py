# =============================================================
# COPY THIS ENTIRE CODE INTO GOOGLE COLAB
# =============================================================

# STEP 1: Install packages
!pip install pandas numpy scikit-learn xgboost lightgbm catboost imbalanced-learn pyarrow -q

# STEP 2: Upload or mount data
# Option A: Upload files manually
from google.colab import files
print("Upload train.parquet, test.parquet, sample_submission.parquet")
# uploaded = files.upload()  # Uncomment if uploading manually

# Option B: If using Kaggle
!pip install kaggle -q
!mkdir -p ~/.kaggle
!echo '{"username":"divyamohan1993","key":"YOUR_LEGACY_API_KEY"}' > ~/.kaggle/kaggle.json
!chmod 600 ~/.kaggle/kaggle.json
!kaggle competitions download -c ana-verse-2-0-n

# STEP 3: Main Solution
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# Load data
train = pd.read_parquet('train.parquet')
test = pd.read_parquet('test.parquet')
sample_sub = pd.read_parquet('sample_submission.parquet')
train['target'] = train['target'].astype(int)

print(f"Train: {train.shape}, Test: {test.shape}")

# Feature Engineering
def create_features(df):
    df = df.copy()
    sensors = ['X1', 'X2', 'X3', 'X4', 'X5']
    df['sensor_mean'] = df[sensors].mean(axis=1)
    df['sensor_std'] = df[sensors].std(axis=1)
    df['sensor_min'] = df[sensors].min(axis=1)
    df['sensor_max'] = df[sensors].max(axis=1)
    df['sensor_range'] = df['sensor_max'] - df['sensor_min']
    df['sensor_sum'] = df[sensors].sum(axis=1)
    df['X1_X2_ratio'] = df['X1'] / (df['X2'] + 1e-8)
    df['X1_X5_diff'] = df['X1'] - df['X5']
    df['X2_X4_prod'] = df['X2'] * df['X4']
    for s in sensors:
        df[f'{s}_sq'] = df[s] ** 2
    if 'Date' in df.columns:
        df['hour'] = df['Date'].dt.hour
        df['dayofweek'] = df['Date'].dt.dayofweek
    return df

train_fe = create_features(train)
test_fe = create_features(test)

exclude = ['Date', 'target']
features = [c for c in train_fe.columns if c not in exclude]
X = train_fe[features].values
y = train_fe['target'].values
X_test = test_fe[features].values

# Split and scale
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
scaler = RobustScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)

# SMOTE
smote = SMOTE(random_state=42, sampling_strategy=0.3)
X_res, y_res = smote.fit_resample(X_train_s, y_train)
print(f"After SMOTE: {len(X_res)}")

# Train models
print("Training LightGBM...")
lgb = LGBMClassifier(n_estimators=300, max_depth=10, learning_rate=0.05, verbose=-1, n_jobs=-1, class_weight='balanced')
lgb.fit(X_res, y_res)

print("Training XGBoost...")
xgb = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, use_label_encoder=False, eval_metric='logloss', n_jobs=-1, scale_pos_weight=50)
xgb.fit(X_res, y_res)

print("Training CatBoost...")
cb = CatBoostClassifier(iterations=300, depth=8, learning_rate=0.05, verbose=0, auto_class_weights='Balanced')
cb.fit(X_res, y_res)

# Ensemble
lgb_p = lgb.predict_proba(X_val_s)[:, 1]
xgb_p = xgb.predict_proba(X_val_s)[:, 1]
cb_p = cb.predict_proba(X_val_s)[:, 1]
ens_p = 0.4*lgb_p + 0.35*xgb_p + 0.25*cb_p

# Find best threshold
best_f1, best_t = 0, 0.5
for t in np.arange(0.1, 0.9, 0.01):
    f1 = f1_score(y_val, (ens_p >= t).astype(int))
    if f1 > best_f1:
        best_f1, best_t = f1, t
print(f"Best threshold: {best_t:.2f}, F1: {best_f1:.4f}")

# Final predictions on test
X_full_s = scaler.fit_transform(X)
X_test_s = scaler.transform(X_test)
X_full_res, y_full_res = smote.fit_resample(X_full_s, y)

lgb.fit(X_full_res, y_full_res)
xgb.fit(X_full_res, y_full_res)
cb.fit(X_full_res, y_full_res)

lgb_test = lgb.predict_proba(X_test_s)[:, 1]
xgb_test = xgb.predict_proba(X_test_s)[:, 1]
cb_test = cb.predict_proba(X_test_s)[:, 1]
final_p = 0.4*lgb_test + 0.35*xgb_test + 0.25*cb_test
final_pred = (final_p >= best_t).astype(int)

print(f"Predictions: {np.bincount(final_pred)}")

# Create submission
submission = pd.DataFrame({'ID': sample_sub['ID'], 'target': final_pred})
submission.to_parquet('submission.parquet', index=False)
print("Saved submission.parquet!")

# Download
files.download('submission.parquet')
