"""
Feature engineering module for house price prediction.

All transformers are sklearn-compatible so they can be used inside a Pipeline.
Each transformer is a single-responsibility class with fit/transform.
"""
import logging

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


class OrdinalMapper(BaseEstimator, TransformerMixin):
    """
    Maps ordinal categorical columns to integers using a predefined quality map.
    Unknown categories become -1 (detected at transform time, not silently zeroed).

    WHY: Ordinal features like "ExterQual" (Ex, Gd, TA, Fa, Po) have a clear
    ordering that one-hot encoding destroys. Mapping preserves the ordinal signal.
    """

    def __init__(self, columns, mapping):
        self.columns = columns
        self.mapping = mapping

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            if col in X.columns:
                X[col] = X[col].map(self.mapping).fillna(-1).astype(np.int8)
        return X


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Creates domain-specific features from existing columns.

    Features added:
      - TotalSF:       TotalBsmtSF + 1stFlrSF + 2ndFlrSF (total square footage)
      - HouseAge:      YrSold - YearBuilt (age at sale time)
      - RemodAge:      YrSold - YearRemodAdd (years since remodel)
      - TotalBath:     FullBath + 0.5*HalfBath + BsmtFullBath + 0.5*BsmtHalfBath
      - QualityRatio:  OverallQual / OverallCond (quality per unit of condition)
      - PorchArea:     OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch
      - HasBasement:   binary (1 if TotalBsmtSF > 0)
      - HasFireplace:  binary (1 if Fireplaces > 0)
      - HasGarage:     binary (1 if GarageArea > 0)
      - HasPool:       binary (1 if PoolArea > 0)
      - TotalArea:     GrLivArea + TotalBsmtSF + GarageArea + WoodDeckSF + PorchArea

    WHY: These composite features capture interactions that raw features miss.
    For example, a large house with a small lot is different from a small house
    with a large lot — TotalSF captures the overall scale.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        bsmt_sf = X.get("TotalBsmtSF", 0)
        first_sf = X.get("1stFlrSF", 0)
        second_sf = X.get("2ndFlrSF", 0)
        X["TotalSF"] = (
            bsmt_sf.fillna(0) + first_sf.fillna(0) + second_sf.fillna(0)
        )

        yr_sold = X.get("YrSold", 0)
        yr_built = X.get("YearBuilt", 0)
        X["HouseAge"] = yr_sold - yr_built
        X["HouseAge"] = X["HouseAge"].clip(lower=0)

        yr_remod = X.get("YearRemodAdd", 0)
        X["RemodAge"] = yr_sold - yr_remod
        X["RemodAge"] = X["RemodAge"].clip(lower=0)

        X["TotalBath"] = (
            X.get("FullBath", 0).fillna(0)
            + 0.5 * X.get("HalfBath", 0).fillna(0)
            + X.get("BsmtFullBath", 0).fillna(0)
            + 0.5 * X.get("BsmtHalfBath", 0).fillna(0)
        )

        qual = X.get("OverallQual", 5)
        cond = X.get("OverallCond", 5)
        X["QualityRatio"] = qual / cond

        X["PorchArea"] = (
            X.get("OpenPorchSF", 0).fillna(0)
            + X.get("EnclosedPorch", 0).fillna(0)
            + X.get("3SsnPorch", 0).fillna(0)
            + X.get("ScreenPorch", 0).fillna(0)
        )

        X["HasBasement"] = (X.get("TotalBsmtSF", 0).fillna(0) > 0).astype(np.int8)
        X["HasFireplace"] = (X.get("Fireplaces", 0).fillna(0) > 0).astype(np.int8)
        X["HasGarage"] = (X.get("GarageArea", 0).fillna(0) > 0).astype(np.int8)
        X["HasPool"] = (X.get("PoolArea", 0).fillna(0) > 0).astype(np.int8)

        X["TotalPropertyArea"] = (
            X.get("GrLivArea", 0).fillna(0)
            + bsmt_sf.fillna(0)
            + X.get("GarageArea", 0).fillna(0)
            + X.get("WoodDeckSF", 0).fillna(0)
            + X["PorchArea"]
        )

        return X


class DropColumns(BaseEstimator, TransformerMixin):
    """
    Drops specified columns from the DataFrame.

    WHY: Some columns add noise rather than signal (e.g., Id, near-zero-variance).
    Removing them before encoding reduces dimensionality and overfitting risk.
    """

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        existing = [c for c in self.columns if c in X.columns]
        self.to_drop_ = existing
        return self

    def transform(self, X):
        return X.drop(columns=self.to_drop_, errors="ignore")


class LogTransform(BaseEstimator, TransformerMixin):
    """
    Applies log1p transformation to specified numeric columns.

    WHY: Real estate prices (and many house features like LotArea) follow
    a right-skewed distribution. Log transform makes them more normal,
    which helps tree-based models split more evenly and reduces the impact
    of extreme outliers.
    """

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            if col in X.columns:
                # Must convert to float first to handle NaN/mixed types
                vals = pd.to_numeric(X[col], errors="coerce")
                X[col] = np.log1p(vals.clip(lower=0).fillna(0))
        return X


class TypeAwarePreprocessor(BaseEstimator, TransformerMixin):
    """
    Detects numeric and categorical columns at fit time, then applies
    appropriate imputation/scaling/encoding.

    WHY a custom step instead of fixed ColumnTransformer:
      The feature engineering steps (DomainFeatureEngineer) create new columns
      dynamically, so we cannot know column names or types at pipeline definition
      time. This step discovers them at fit time.

    Strategy for encoding:
      - Numeric: median imputation + standard scaling
      - Categorical: most_frequent imputation + OneHot with rare-grouping
    """

    def __init__(self):
        self.transformer_ = None
        self.numeric_cols_ = []
        self.categorical_cols_ = []

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        self.numeric_cols_ = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols_ = X.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        logger.info(
            "Preprocessing: %d numeric, %d categorical columns",
            len(self.numeric_cols_),
            len(self.categorical_cols_),
        )
        logger.debug(
            "Numeric (%d): %s", len(self.numeric_cols_), self.numeric_cols_[:10]
        )
        logger.debug(
            "Categorical (%d): %s",
            len(self.categorical_cols_),
            self.categorical_cols_[:10],
        )

        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=0.01,
                        sparse_output=False,
                    ),
                ),
            ]
        )

        transformers = []
        if self.numeric_cols_:
            transformers.append(("num", numeric_transformer, self.numeric_cols_))
        if self.categorical_cols_:
            transformers.append(
                ("cat", categorical_transformer, self.categorical_cols_)
            )

        self.transformer_ = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self.transformer_.fit(X, y)
        return self

    def transform(self, X):
        return self.transformer_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.transformer_.get_feature_names_out()
