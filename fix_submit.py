import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

print('Loading data...')
train = pd.read_parquet('train.parquet')
test = pd.read_parquet('test.parquet')
train['target'] = train['target'].astype(int)

# Use test IDs DIRECTLY
test_ids = test['ID'].values
print('Test IDs:', test_ids.min(), 'to', test_ids.max())

# Features
sensors = ['X1', 'X2', 'X3', 'X4', 'X5']
for df in [train, test]:
    df['mean'] = df[sensors].mean(axis=1)
    df['std'] = df[sensors].std(axis=1)
    df['range'] = df[sensors].max(axis=1) - df[sensors].min(axis=1)

features = sensors + ['mean', 'std', 'range']
X = train[features].values
y = train['target'].values
X_test = test[features].values

scaler = RobustScaler()
X_s = scaler.fit_transform(X)
X_test_s = scaler.transform(X_test)
smote = SMOTE(random_state=42, sampling_strategy=0.3)
X_res, y_res = smote.fit_resample(X_s, y)

print('Training...')
lgb = LGBMClassifier(n_estimators=200, max_depth=8, verbose=-1, class_weight='balanced')
lgb.fit(X_res, y_res)
predictions = lgb.predict(X_test_s)

# Create submission with TEST IDs directly
submission = pd.DataFrame({
    'ID': test_ids,
    'target': predictions.astype(str)
})
submission.to_parquet('submission.parquet', index=False)
submission.to_csv('submission.csv', index=False)
print('Saved!')
print(submission.head(10))
