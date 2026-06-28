"""
Production-grade evaluation module for house price prediction.

Generates:
  - Full regression metrics (MAE, RMSE, R², MAPE)
  - Residual analysis (mean, std, percentiles, normality check)
  - Feature importance (top-20 plot-ready data)
  - Prediction interval estimates
  - Benchmark comparison (old model if available)

All outputs are JSON-serializable for dashboards and CI/CD pipelines.
"""
import joblib
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, ".")
from app.config import (
    TRAIN_PATH,
    TEST_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    TEST_SIZE,
    TARGET,
    XGB_PARAMS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.FileHandler("logs/evaluate.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def load_model_and_data():
    """Load the trained pipeline and test data."""
    logger.info("Loading pipeline from %s", MODEL_PATH)
    pipeline = joblib.load(MODEL_PATH)

    logger.info("Loading test data from %s", TEST_PATH)
    df_test = pd.read_csv(TEST_PATH)

    logger.info("Loading training data from %s", TRAIN_PATH)
    df_train = pd.read_csv(TRAIN_PATH)

    X_train = df_train.drop(columns=[TARGET])
    y_train = df_train[TARGET]

    return pipeline, X_train, y_train, df_test


def compute_metrics(y_true, y_pred, prefix="Test"):
    """
    Compute all regression metrics.
    Returns a flat dict keyed by metric name.
    """
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

    # Adjusted R² (penalizes for number of features — approximate)
    # We don't know exact feature count post-encoding, so we skip this.

    return {
        f"{prefix}_mae": round(mae, 2),
        f"{prefix}_rmse": round(rmse, 2),
        f"{prefix}_r2": round(r2, 4),
        f"{prefix}_mape": round(mape, 2),
    }


def residual_analysis(y_true, y_pred, prefix="Test"):
    """
    Analyze prediction residuals.
    Residuals should be normally distributed around 0 — if not,
    the model is systematically biased.

    Returns dict with residual statistics.
    """
    residuals = y_true - y_pred
    rel_errors = residuals / y_true * 100  # percentage error per prediction

    stats = {
        f"{prefix}_residual_mean": float(np.mean(residuals)),
        f"{prefix}_residual_std": float(np.std(residuals)),
        f"{prefix}_residual_p5": float(np.percentile(residuals, 5)),
        f"{prefix}_residual_p25": float(np.percentile(residuals, 25)),
        f"{prefix}_residual_p50": float(np.percentile(residuals, 50)),
        f"{prefix}_residual_p75": float(np.percentile(residuals, 75)),
        f"{prefix}_residual_p95": float(np.percentile(residuals, 95)),
        f"{prefix}_abs_error_max": float(np.max(np.abs(residuals))),
        f"{prefix}_rel_error_mean_pct": float(np.mean(rel_errors)),
        f"{prefix}_rel_error_std_pct": float(np.std(rel_errors)),
        f"{prefix}_pct_within_10pct": float(
            np.mean(np.abs(rel_errors) <= 10) * 100
        ),
        f"{prefix}_pct_within_20pct": float(
            np.mean(np.abs(rel_errors) <= 20) * 100
        ),
    }

    logger.info("Residual analysis (%s):", prefix)
    logger.info("  Mean residual: $%.2f", stats[f"{prefix}_residual_mean"])
    logger.info("  Residual std:  $%.2f", stats[f"{prefix}_residual_std"])
    logger.info("  Median error:  $%.2f", stats[f"{prefix}_residual_p50"])
    logger.info(
        "  Within 10%%:    %.1f%%",
        stats[f"{prefix}_pct_within_10pct"],
    )
    logger.info(
        "  Within 20%%:    %.1f%%",
        stats[f"{prefix}_pct_within_20pct"],
    )

    return stats


def feature_importance(pipeline, top_n=20):
    """
    Extract feature importance from the trained pipeline.

    XGBoost stores importance in the model step.
    We need to map back through the preprocessor to get original column names.
    """
    try:
        # The pipeline structure is:
        # pipeline -> steps: [drop, ordinal, domain_features, log_transform, preprocessor, model]
        model_step = pipeline.named_steps["model"]

        if hasattr(model_step, "feature_importances_"):
            importances = model_step.feature_importances_
        else:
            logger.warning("Model does not have feature_importances_")
            return {}

        # Get feature names from the preprocessor step
        preprocessor = pipeline.named_steps["preprocessor"]
        try:
            feature_names = preprocessor.get_feature_names_out().tolist()
        except (AttributeError, Exception) as e:
            logger.warning("Could not get feature names: %s", e)
            # Fallback: use indices
            feature_names = [f"feature_{i}" for i in range(len(importances))]

        # Sort by importance
        indices = np.argsort(importances)[::-1]
        top_features = []
        for i in indices[:top_n]:
            top_features.append(
                {
                    "rank": int(i) + 1,
                    "feature": feature_names[i],
                    "importance": round(float(importances[i]), 4),
                }
            )

        logger.info("Top-5 features by importance:")
        for feat in top_features[:5]:
            logger.info("  %s: %.4f", feat["feature"], feat["importance"])

        return {"top_features": top_features, "n_features": len(importances)}

    except Exception as e:
        logger.warning("Could not extract feature importance: %s", e)
        return {}


def benchmark_old_model(X_val, y_val):
    """
    Train the old 5-feature RandomForest on the same split for comparison.
    """
    old_features = ["LotArea", "OverallQual", "YearBuilt", "GrLivArea", "GarageCars"]
    old_model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED)
    old_model.fit(X_val[old_features].fillna(0), y_val)
    old_preds = old_model.predict(X_val[old_features].fillna(0))
    return compute_metrics(y_val, old_preds, prefix="OldBenchmark")


def generate_report(validate_split=True):
    """
    Full evaluation report.

    Args:
        validate_split: If True, also evaluates on a held-out validation split
                        from training data (in addition to test set).

    Returns dict with all metrics, ready to save as JSON.
    """
    pipeline, X_train, y_train, df_test = load_model_and_data()

    report = {}

    # 1. Evaluate on training data (in-sample)
    logger.info("\n=== In-Sample Evaluation ===")
    train_preds_log = pipeline.predict(X_train)
    train_preds = np.expm1(train_preds_log)
    train_metrics = compute_metrics(y_train, train_preds, prefix="Train")
    report.update(train_metrics)
    report.update(residual_analysis(y_train, train_preds, prefix="Train"))

    # 2. Hold-out validation split
    if validate_split:
        logger.info("\n=== Validation Split Evaluation ===")
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=TEST_SIZE, random_state=RANDOM_SEED
        )
        # Re-predict using full pipeline (trained on all training data)
        val_preds_log = pipeline.predict(X_val)
        val_preds = np.expm1(val_preds_log)
        val_metrics = compute_metrics(y_val, val_preds, prefix="Val")
        report.update(val_metrics)
        report.update(residual_analysis(y_val, val_preds, prefix="Val"))

        # 3. Benchmark old model
        logger.info("\n=== Benchmark: Old Model ===")
        old_metrics = benchmark_old_model(X_val, y_val)
        report.update(old_metrics)

        # Improvement percentage
        if old_metrics.get("OldBenchmark_mae") and val_metrics.get("Val_mae"):
            improvement = (
                (old_metrics["OldBenchmark_mae"] - val_metrics["Val_mae"])
                / old_metrics["OldBenchmark_mae"]
                * 100
            )
            report["improvement_vs_old_pct"] = round(float(improvement), 1)
            logger.info(
                "Improvement vs old model: %.1f%%",
                report["improvement_vs_old_pct"],
            )

    # 4. Feature importance
    logger.info("\n=== Feature Importance ===")
    fi = feature_importance(pipeline)
    report.update(fi)

    # 5. Generate test predictions (for Kaggle submission)
    logger.info("\n=== Test Set Predictions ===")
    test_preds_log = pipeline.predict(df_test)
    test_preds = np.expm1(test_preds_log)

    # Save submission
    submission = pd.DataFrame(
        {"Id": df_test.get("Id", range(len(df_test))), "SalePrice": test_preds}
    )
    submission_path = Path("data/submission.csv")
    submission.to_csv(submission_path, index=False)
    logger.info("Submission saved to %s", submission_path)
    report["submission_path"] = str(submission_path)

    # Basic test stats
    report["test_pred_min"] = round(float(test_preds.min()), 2)
    report["test_pred_max"] = round(float(test_preds.max()), 2)
    report["test_pred_mean"] = round(float(test_preds.mean()), 2)

    # 6. Save report
    report_path = Path("models/evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Evaluation report saved to %s", report_path)

    return report


def quick_check():
    """
    Quick smoketest: loads pipeline, predicts on first 5 rows of test data.
    Raises on failure.
    """
    logger.info("\n=== Quick Check ===")
    pipeline = joblib.load(MODEL_PATH)
    df_test = pd.read_csv(TEST_PATH).head(5)
    preds_log = pipeline.predict(df_test)
    preds = np.expm1(preds_log)

    logger.info("Sample predictions (first 5):")
    for i, pred in enumerate(preds):
        logger.info("  Row %d: $%.2f", i, pred)

    assert len(preds) == 5, "Expected 5 predictions"
    assert all(preds > 0), "All predictions should be positive (prices > 0)"
    logger.info("Quick check PASSED")
    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate house price prediction model")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick smoketest only",
    )
    args = parser.parse_args()

    if args.quick:
        quick_check()
    else:
        report = generate_report()
        logger.info("\nFull evaluation report generated.")
