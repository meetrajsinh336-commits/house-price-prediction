"""
Production configuration for the house price prediction system.
Centralizes all paths, hyperparameters, and feature definitions.
"""
from pathlib import Path

# =========================
# Paths
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
MODEL_PATH = MODELS_DIR / "pipeline.joblib"
SUBMISSION_PATH = DATA_DIR / "submission.csv"

# =========================
# Training Configuration
# =========================
RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
TARGET = "SalePrice"

# =========================
# Default Model Hyperparameters
# =========================
XGB_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.01,
    "reg_lambda": 1.0,
    "random_state": RANDOM_SEED,
    "verbosity": 0,
}

RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": 15,
    "min_samples_split": 10,
    "min_samples_leaf": 4,
    "max_features": "sqrt",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# =========================
# Feature Definitions
# =========================
# Columns to drop entirely (leakage, high cardinality, useless)
DROP_COLUMNS = [
    "Id",  # row identifier — not predictive
    "Utilities",  # 99.9% "AllPub" — zero variance
]

# Ordinal quality mappings for transforming text quality ratings to numbers
QUALITY_MAP = {
    "Ex": 5,
    "Gd": 4,
    "TA": 3,
    "Fa": 2,
    "Po": 1,
    "NA": 0,
    "No": 0,
    "Y": 1,
    "N": 0,
    "Mn": 1,
    "Av": 2,
    "GLQ": 5,
    "ALQ": 4,
    "BLQ": 3,
    "Rec": 3,
    "LwQ": 2,
    "Unf": 1,
    "Fin": 3,
    "RFn": 2,
    "Typ": 1,
    "Min1": 2,
    "Min2": 3,
    "Mod": 4,
    "Maj1": 5,
    "Maj2": 6,
    "Sev": 7,
    "Sal": 8,
    "GdPrv": 4,
    "MnPrv": 3,
    "GdWo": 2,
    "MnWw": 1,
}

# Features that should be treated as ordinal (will be mapped, NOT one-hot encoded)
ORDINAL_FEATURES = [
    "OverallQual",
    "OverallCond",
    "ExterQual",
    "ExterCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "HeatingQC",
    "KitchenQual",
    "FireplaceQu",
    "GarageQual",
    "GarageCond",
    "GarageFinish",
    "PavedDrive",
    "PoolQC",
    "Fence",
    "Functional",
]
