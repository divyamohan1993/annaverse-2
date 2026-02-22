"""
Optimized Anomaly Detection — Ana-Verse 2.0
============================================
Key improvements over previous versions:
  1. Log-transform X3/X4 (values up to 1e38 are exp() of underlying vars)
  2. 60+ engineered features: stats, ratios, interactions, time, z-scores
  3. StratifiedKFold (5-fold) out-of-fold predictions for robust threshold tuning
  4. 3-model ensemble (LightGBM + XGBoost + CatBoost) with optimized weights
  5. Early stopping on each fold to prevent overfitting
  6. Grid search over ensemble weights + threshold jointly
  7. Full-data retrain with calibrated threshold for final submission
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import f1_score, accuracy_score, classification_report
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
import warnings
import time

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─── Configuration ───────────────────────────────────────────
N_FOLDS = 5
SMOTE_RATIO = 0.35          # minority / majority after resampling
EARLY_STOP_ROUNDS = 50      # early stopping patience
# ─────────────────────────────────────────────────────────────


def load_data():
    print("=" * 65)
    print("  OPTIMIZED ANOMALY DETECTION — ANA-VERSE 2.0")
    print("=" * 65)

    print("\n[1/8] Loading data...")
    train = pd.read_parquet("train.parquet")
    test = pd.read_parquet("test.parquet")
    sample_sub = pd.read_parquet("sample_submission.parquet")
    train["target"] = train["target"].astype(int)

    counts = train["target"].value_counts().sort_index()
    print(f"  Train: {len(train):,} rows  |  Test: {len(test):,} rows")
    print(f"  Normal: {counts[0]:,}  |  Anomaly: {counts[1]:,}  ({counts[1]/len(train)*100:.2f}%)")
    return train, test, sample_sub


def engineer_features(df):
    """Build ~60 features from 5 raw sensors + Date."""
    df = df.copy()
    sensors = ["X1", "X2", "X3", "X4", "X5"]

    # ── 1. Log-transform extreme-valued sensors ──────────────
    # X3 & X4 are exp() of some underlying variable (max ~1e38).
    # Taking log recovers the linear scale and massively helps tree splits.
    df["X3_log"] = np.log1p(df["X3"].clip(lower=0))
    df["X4_log"] = np.log1p(df["X4"].clip(lower=0))

    # X5 appears to be ln(integer) — recover the integer
    df["X5_exp"] = np.expm1(df["X5"].clip(lower=0))

    # ── 2. Row-wise statistics across raw sensors ────────────
    raw = df[sensors]
    df["s_mean"] = raw.mean(axis=1)
    df["s_std"] = raw.std(axis=1).fillna(0)
    df["s_min"] = raw.min(axis=1)
    df["s_max"] = raw.max(axis=1)
    df["s_range"] = df["s_max"] - df["s_min"]
    df["s_sum"] = raw.sum(axis=1)
    df["s_median"] = raw.median(axis=1)
    df["s_cv"] = df["s_std"] / (df["s_mean"].abs() + 1e-8)

    # ── 3. Statistics across log-transformed sensors ─────────
    log_cols = ["X1", "X2", "X3_log", "X4_log", "X5"]
    log_raw = df[log_cols]
    df["sl_mean"] = log_raw.mean(axis=1)
    df["sl_std"] = log_raw.std(axis=1).fillna(0)
    df["sl_range"] = log_raw.max(axis=1) - log_raw.min(axis=1)
    df["sl_cv"] = df["sl_std"] / (df["sl_mean"].abs() + 1e-8)

    # ── 4. Pairwise ratios (log-safe sensors) ────────────────
    pairs = [
        ("X1", "X2"), ("X1", "X5"), ("X2", "X5"),
        ("X3_log", "X4_log"), ("X3_log", "X1"), ("X4_log", "X2"),
    ]
    for a, b in pairs:
        denom = df[b].replace(0, 1e-8)
        df[f"{a}_{b}_ratio"] = (df[a] / denom).clip(-100, 100)

    # ── 5. Pairwise differences ──────────────────────────────
    diff_pairs = [
        ("X1", "X2"), ("X1", "X5"), ("X2", "X5"),
        ("X3_log", "X4_log"), ("X3_log", "X1"), ("X4_log", "X2"),
    ]
    for a, b in diff_pairs:
        df[f"{a}_{b}_diff"] = df[a] - df[b]

    # ── 6. Products / interactions ───────────────────────────
    df["X1_X2_prod"] = df["X1"] * df["X2"]
    df["X3l_X4l_prod"] = df["X3_log"] * df["X4_log"]
    df["X1_X5_prod"] = df["X1"] * df["X5"]
    df["X2_X5_prod"] = df["X2"] * df["X5"]

    # ── 7. Polynomial (squared) on key sensors ───────────────
    for s in ["X1", "X2", "X5", "X3_log", "X4_log"]:
        df[f"{s}_sq"] = df[s] ** 2

    # ── 8. Abs-log transforms ────────────────────────────────
    for s in ["X1", "X2", "X5"]:
        df[f"{s}_abslog"] = np.log1p(np.abs(df[s]))

    # ── 9. Time features ────────────────────────────────────
    if "Date" in df.columns:
        dt = df["Date"]
        df["hour"] = dt.dt.hour
        df["dayofweek"] = dt.dt.dayofweek
        df["month"] = dt.dt.month
        df["day"] = dt.dt.day
        df["is_weekend"] = (df["dayofweek"] >= 5).astype(np.int8)
        df["quarter"] = dt.dt.quarter
        # Cyclical encoding
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df


def prepare_data(train, test):
    print("\n[2/8] Feature engineering...")
    train_fe = engineer_features(train)
    test_fe = engineer_features(test)

    exclude = {"Date", "target", "ID"}
    feature_cols = sorted(c for c in train_fe.columns if c not in exclude)
    print(f"  Features: {len(feature_cols)}")

    X = train_fe[feature_cols].astype(np.float32).values
    y = train_fe["target"].values
    X_test = test_fe[feature_cols].astype(np.float32).values

    # Clean inf / nan
    for arr in [X, X_test]:
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=1e10, neginf=-1e10)
        np.clip(arr, -1e10, 1e10, out=arr)

    return X, y, X_test, feature_cols


def get_models():
    """Return dict of model constructors (not yet fitted)."""
    return {
        "lgb": lambda: LGBMClassifier(
            n_estimators=2000,
            max_depth=10,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.3,
            reg_lambda=0.3,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
            class_weight="balanced",
        ),
        "xgb": lambda: XGBClassifier(
            n_estimators=2000,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.3,
            reg_lambda=0.3,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1,
            scale_pos_weight=50,
            tree_method="hist",
        ),
        "cb": lambda: CatBoostClassifier(
            iterations=2000,
            depth=8,
            learning_rate=0.03,
            l2_leaf_reg=5,
            random_state=42,
            verbose=0,
            auto_class_weights="Balanced",
            task_type="CPU",
        ),
    }


def cross_validate(X, y):
    """
    Run Stratified K-Fold.  For each fold:
      - SMOTE the train split
      - Train LGB/XGB/CB with early stopping
      - Collect out-of-fold probabilities
    Returns per-model OOF probability arrays.
    """
    print(f"\n[3/8] {N_FOLDS}-fold cross-validation with early stopping...")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    model_names = ["lgb", "xgb", "cb"]
    oof_probas = {name: np.zeros(len(y), dtype=np.float64) for name in model_names}

    for fold_i, (trn_idx, val_idx) in enumerate(skf.split(X, y), 1):
        t0 = time.time()
        X_trn, X_val = X[trn_idx], X[val_idx]
        y_trn, y_val = y[trn_idx], y[val_idx]

        # Scale
        scaler = RobustScaler()
        X_trn_s = scaler.fit_transform(X_trn).astype(np.float32)
        X_val_s = scaler.transform(X_val).astype(np.float32)

        # SMOTE
        smote = SMOTE(random_state=42, sampling_strategy=SMOTE_RATIO)
        X_res, y_res = smote.fit_resample(X_trn_s, y_trn)

        constructors = get_models()
        for name in model_names:
            model = constructors[name]()
            if name == "lgb":
                model.fit(
                    X_res, y_res,
                    eval_set=[(X_val_s, y_val)],
                    callbacks=[
                        __import__("lightgbm").early_stopping(EARLY_STOP_ROUNDS, verbose=False),
                        __import__("lightgbm").log_evaluation(0),
                    ],
                )
            elif name == "xgb":
                model.fit(
                    X_res, y_res,
                    eval_set=[(X_val_s, y_val)],
                    verbose=False,
                )
                # XGBoost uses early_stopping_rounds via set_params
                model.set_params(early_stopping_rounds=EARLY_STOP_ROUNDS)
                model.fit(
                    X_res, y_res,
                    eval_set=[(X_val_s, y_val)],
                    verbose=False,
                )
            elif name == "cb":
                model.fit(
                    X_res, y_res,
                    eval_set=(X_val_s, y_val),
                    early_stopping_rounds=EARLY_STOP_ROUNDS,
                )

            oof_probas[name][val_idx] = model.predict_proba(X_val_s)[:, 1]

        elapsed = time.time() - t0
        # Quick per-fold report for best single model
        best_fold_f1 = max(
            f1_score(y_val, (oof_probas[n][val_idx] >= 0.3).astype(int))
            for n in model_names
        )
        print(f"  Fold {fold_i}/{N_FOLDS}  ({elapsed:.0f}s)  best single-model F1@0.3: {best_fold_f1:.4f}")

    return oof_probas


def optimize_ensemble(oof_probas, y):
    """Grid search over ensemble weights + threshold to maximize F1."""
    print("\n[4/8] Optimizing ensemble weights & threshold...")
    names = list(oof_probas.keys())
    probas = [oof_probas[n] for n in names]

    best_f1 = 0
    best_weights = None
    best_thresh = 0.5

    # Search weight combinations (step 0.05) and thresholds (step 0.01)
    steps = np.arange(0.0, 1.05, 0.05)
    for w0 in steps:
        for w1 in steps:
            w2 = 1.0 - w0 - w1
            if w2 < -0.01 or w2 > 1.01:
                continue
            w2 = max(w2, 0.0)
            ens = w0 * probas[0] + w1 * probas[1] + w2 * probas[2]
            for t in np.arange(0.05, 0.60, 0.01):
                pred = (ens >= t).astype(int)
                f1 = f1_score(y, pred)
                if f1 > best_f1:
                    best_f1 = f1
                    best_weights = (w0, w1, w2)
                    best_thresh = t

    print(f"  Weights: {names[0]}={best_weights[0]:.2f}, "
          f"{names[1]}={best_weights[1]:.2f}, "
          f"{names[2]}={best_weights[2]:.2f}")
    print(f"  Threshold: {best_thresh:.2f}")
    print(f"  OOF F1: {best_f1:.4f}")

    # Also print per-model OOF performance at the optimized threshold
    for i, n in enumerate(names):
        pred_n = (probas[i] >= best_thresh).astype(int)
        print(f"  {n} solo F1@{best_thresh:.2f}: {f1_score(y, pred_n):.4f}  "
              f"Acc: {accuracy_score(y, pred_n):.4f}")

    # Full ensemble classification report
    ens_final = sum(w * p for w, p in zip(best_weights, probas))
    ens_pred = (ens_final >= best_thresh).astype(int)
    print(f"\n  Ensemble F1: {f1_score(y, ens_pred):.4f}  "
          f"Acc: {accuracy_score(y, ens_pred):.4f}")
    print("\n  Classification Report (OOF):")
    print(classification_report(y, ens_pred, target_names=["Normal", "Anomaly"]))

    return best_weights, best_thresh, best_f1


def train_final_models(X, y):
    """Retrain on ALL data with SMOTE + early-stopping-equivalent n_estimators."""
    print("[5/8] Retraining on FULL data...")
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    smote = SMOTE(random_state=42, sampling_strategy=SMOTE_RATIO)
    X_res, y_res = smote.fit_resample(X_scaled, y)
    print(f"  After SMOTE: {len(X_res):,} samples  (class dist: {np.bincount(y_res)})")

    constructors = get_models()
    # For final training without a val set, use a reasonable n_estimators
    # (slightly less than max to approximate early stopping)
    overrides = {
        "lgb": {"n_estimators": 800},
        "xgb": {"n_estimators": 800, "early_stopping_rounds": None},
        "cb":  {"iterations": 800},
    }

    models = {}
    for name in ["lgb", "xgb", "cb"]:
        print(f"  Training {name}...")
        m = constructors[name]()
        for k, v in overrides[name].items():
            if hasattr(m, k):
                setattr(m, k, v)
            else:
                m.set_params(**{k: v})
        m.fit(X_res, y_res)
        models[name] = m

    return models, scaler


def predict_test(models, scaler, X_test, weights, threshold):
    print("\n[6/8] Generating test predictions...")
    X_test_s = scaler.transform(X_test).astype(np.float32)

    names = list(models.keys())
    probas = [models[n].predict_proba(X_test_s)[:, 1] for n in names]

    ensemble_proba = sum(w * p for w, p in zip(weights, probas))
    predictions = (ensemble_proba >= threshold).astype(int)

    n_anom = predictions.sum()
    print(f"  Normal: {len(predictions) - n_anom:,}  |  Anomaly: {n_anom:,}  "
          f"({n_anom / len(predictions) * 100:.2f}%)")
    return predictions


def save_submission(predictions, test, sample_sub):
    print("\n[7/8] Saving submission...")
    # Use test IDs if available, otherwise match sample_sub format
    if "ID" in test.columns:
        ids = test["ID"].values
    else:
        ids = np.arange(len(predictions))

    submission = pd.DataFrame({"ID": ids, "target": predictions.astype(str)})
    submission.to_parquet("submission.parquet", index=False)
    submission.to_csv("submission.csv", index=False)
    print(f"  Saved submission.parquet & submission.csv ({len(submission):,} rows)")
    print(f"\n  Preview:\n{submission.head(10)}")
    return submission


def main():
    t_start = time.time()

    # Load
    train, test, sample_sub = load_data()

    # Feature engineering
    X, y, X_test, feature_cols = prepare_data(train, test)

    # Cross-validation (OOF predictions)
    oof_probas = cross_validate(X, y)

    # Optimize ensemble
    weights, threshold, oof_f1 = optimize_ensemble(oof_probas, y)

    # Retrain on full data
    models, scaler = train_final_models(X, y)

    # Predict test
    predictions = predict_test(models, scaler, X_test, weights, threshold)

    # Save
    submission = save_submission(predictions, test, sample_sub)

    elapsed = time.time() - t_start
    print(f"\n[8/8] Done in {elapsed / 60:.1f} minutes.")
    print("=" * 65)
    print(f"  OOF F1: {oof_f1:.4f}")
    print(f"  Submit 'submission.parquet' to the competition.")
    print("=" * 65)


if __name__ == "__main__":
    main()
