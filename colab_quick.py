# ============================================
# STEP 1: RUN THIS CELL FIRST - Upload Files
# ============================================
!pip install pandas numpy scikit-learn xgboost lightgbm catboost imbalanced-learn pyarrow -q

from google.colab import files
print("UPLOAD: train.parquet, test.parquet, sample_submission.parquet")
uploaded = files.upload()

# ============================================
# STEP 2: RUN THIS CELL - Train & Submit
# ============================================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# Load
train = pd.read_parquet('train.parquet')
test = pd.read_parquet('test.parquet')
sample_sub = pd.read_parquet('sample_submission.parquet')
train['target'] = train['target'].astype(int)
print(f"Loaded! Train: {train.shape}")

# Features
sensors = ['X1', 'X2', 'X3', 'X4', 'X5']
for df in [train, test]:
    df['mean'] = df[sensors].mean(axis=1)
    df['std'] = df[sensors].std(axis=1)
    df['range'] = df[sensors].max(axis=1) - df[sensors].min(axis=1)
    df['sum'] = df[sensors].sum(axis=1)

features = sensors + ['mean', 'std', 'range', 'sum']
X, y = train[features].values, train['target'].values
X_test = test[features].values

# Scale + SMOTE
scaler = RobustScaler()
X_s = scaler.fit_transform(X)
X_test_s = scaler.transform(X_test)
smote = SMOTE(random_state=42, sampling_strategy=0.3)
X_res, y_res = smote.fit_resample(X_s, y)
print(f"SMOTE done: {len(X_res)}")

# Train
print("Training LightGBM...")
lgb = LGBMClassifier(n_estimators=200, max_depth=8, verbose=-1, class_weight='balanced')
lgb.fit(X_res, y_res)

print("Training XGBoost...")
xgb = XGBClassifier(n_estimators=200, max_depth=6, use_label_encoder=False, eval_metric='logloss', scale_pos_weight=50)
xgb.fit(X_res, y_res)

# Ensemble predict
lgb_p = lgb.predict_proba(X_test_s)[:, 1]
xgb_p = xgb.predict_proba(X_test_s)[:, 1]
final_p = 0.5*lgb_p + 0.5*xgb_p
predictions = (final_p >= 0.3).astype(int)

print(f"Predictions: Normal={sum(predictions==0)}, Anomaly={sum(predictions==1)}")

# Save
submission = pd.DataFrame({'ID': sample_sub['ID'], 'target': predictions})
submission.to_parquet('submission.parquet', index=False)
print("DONE! Downloading...")
files.download('submission.parquet')
