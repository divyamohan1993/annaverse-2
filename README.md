# Ana-Verse 2.0: Anomaly Detection in Sensor Data

Predict anomalies from sensor readings captured at an energy manufacturing plant.

**Competition:** [Ana-Verse 2.0](https://www.kaggle.com/competitions/ana-verse-2-0-n) | **Metric:** F1 Score

## Problem

The dataset contains 1.6M+ timestamped readings from 5 sensors (X1-X5) in an energy plant. The task is binary classification: detect anomalous readings (class 1) from normal operation (class 0).

Key challenges:
- **Severe class imbalance** — only ~0.86% of samples are anomalies (115:1 ratio)
- **Extreme value ranges** — X3 and X4 reach ~1e38 (exponential scale)
- **No missing values** but significant outliers that may be real anomalies

## Solution

A 3-model ensemble (LightGBM + XGBoost + CatBoost) with 60+ engineered features and joint weight-threshold optimization.

### Key Techniques

1. **Log-transforms** for exponential sensors — X3/X4 are `exp()` of an underlying variable; `log1p()` recovers the linear scale and dramatically improves tree splits

2. **60+ engineered features** across 9 categories:
   - Row-wise statistics (mean, std, min, max, range, median, CV)
   - Log-scale statistics across transformed sensors
   - Pairwise ratios, differences, and products
   - Polynomial features (squared terms)
   - Cyclical time encodings (hour, day-of-week, month)

3. **SMOTE resampling** (0.35 ratio) applied per-fold during cross-validation to avoid data leakage

4. **5-fold Stratified CV** with early stopping — collects out-of-fold probabilities for robust threshold calibration

5. **Joint grid search** over ensemble weights (step 0.05) and classification threshold (step 0.01) to maximize F1

6. **Full-data retrain** with reduced iterations (~800, approximating early-stopped count) for final submission

### Architecture

```
Raw Data (5 sensors + Date)
    |
Feature Engineering (60+ features)
    |
5-Fold Stratified CV
    |-- Per fold: RobustScaler -> SMOTE -> Train LGB/XGB/CB with early stopping
    |-- Collect out-of-fold probabilities
    |
Grid Search: ensemble weights + threshold -> maximize F1
    |
Retrain on full data (SMOTE + reduced iterations)
    |
Weighted ensemble prediction -> apply threshold -> submission
```

## Project Structure

```
.
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── solution.py                 # Main solution script (run locally)
├── exploration.ipynb           # Full EDA, model comparison, visualizations
└── solution_colab.ipynb        # GPU-accelerated notebook for Google Colab
```

## Quick Start

### Run Locally

```bash
pip install -r requirements.txt
```

Place `train.parquet`, `test.parquet`, and `sample_submission.parquet` in the project root, then:

```bash
python solution.py
```

Outputs `submission.parquet` and `submission.csv`.

### Run on Google Colab (recommended for speed)

1. Upload `solution_colab.ipynb` to [Google Colab](https://colab.research.google.com)
2. Set runtime to **T4 GPU** (Runtime > Change runtime type)
3. Run all cells — upload data when prompted
4. Submission files download automatically

The Colab notebook runs XGBoost with `gpu_hist` and CatBoost with GPU acceleration, cutting training time significantly.

## Dataset

| File | Rows | Description |
|------|------|-------------|
| `train.parquet` | 1.6M+ | Sensor readings with binary target labels |
| `test.parquet` | ~410K | Sensor readings without labels |
| `sample_submission.parquet` | — | Expected submission format (ID, target) |

**Columns:** `ID`, `X1`, `X2`, `X3`, `X4`, `X5`, `Date`, `target` (train only)

Download from the [competition page](https://www.kaggle.com/competitions/ana-verse-2-0-n/data).

## Model Configuration

| Model | Key Hyperparameters |
|-------|-------------------|
| LightGBM | 2000 trees, depth 10, lr 0.03, 63 leaves, balanced class weight |
| XGBoost | 2000 trees, depth 8, lr 0.03, scale_pos_weight=50, hist method |
| CatBoost | 2000 iterations, depth 8, lr 0.03, balanced auto weights |

All models use early stopping (patience=50) during cross-validation. Final retrain uses 800 iterations.
