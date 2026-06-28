"""
Prediction service — encapsulates model loading and inference logic.

WHY a service layer:
  - Separates business logic from API routing (testable independently)
  - Handles model loading, logging, and error wrapping once
  - Makes batch prediction a single function call
"""
import joblib
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from app.config import MODEL_PATH

logger = logging.getLogger(__name__)


class PredictionService:
    """
    Singleton-like service that loads the trained pipeline and provides
    prediction methods.

    WHY not a global module variable:
      - Allows for dependency injection in tests
      - Cleaner lifecycle management (reload without restart)
    """

    def __init__(self, model_path: Path = MODEL_PATH):
        self.model_path = model_path
        self._pipeline = None
        self._loaded = False

    def load_model(self) -> bool:
        """Load the trained pipeline from disk. Returns True on success."""
        try:
            logger.info("Loading pipeline from %s", self.model_path)
            self._pipeline = joblib.load(self.model_path)
            self._loaded = True
            logger.info("Pipeline loaded successfully")
            return True
        except FileNotFoundError:
            logger.error("Pipeline not found at %s", self.model_path)
            self._loaded = False
            return False
        except Exception as e:
            logger.error("Failed to load pipeline: %s", e)
            self._loaded = False
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def predict_from_dict(self, data: dict) -> float:
        """
        Predict house price from a dictionary of features.

        Args:
            data: Dict with feature names as keys (matches training columns).
                  Missing keys will be filled with defaults.

        Returns:
            Predicted price in USD.

        Raises:
            RuntimeError: If model not loaded.
            ValueError: If required columns are missing.
        """
        if not self._loaded or self._pipeline is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Convert dict to DataFrame (single row)
        df = pd.DataFrame([data])

        # Predict in log-space and exponentiate back
        pred_log = self._pipeline.predict(df)[0]
        price = float(np.expm1(pred_log))

        # Sanity check: price should be positive and reasonable
        if price < 1000 or price > 10_000_000:
            logger.warning("Predicted price $%.0f seems unusual", price)

        return price

    def predict_batch(self, records: list[dict]) -> list[float]:
        """
        Predict prices for a batch of houses.

        Args:
            records: List of dicts, each with feature names as keys.

        Returns:
            List of predicted prices in USD.
        """
        if not self._loaded or self._pipeline is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        df = pd.DataFrame(records)
        preds_log = self._pipeline.predict(df)
        prices = [float(np.expm1(p)) for p in preds_log]

        return prices

    def reload(self) -> bool:
        """Force-reload the model from disk. Useful for hot-swapping."""
        self._loaded = False
        self._pipeline = None
        return self.load_model()


# Global singleton instance
prediction_service = PredictionService()
