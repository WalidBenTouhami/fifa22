"""Reusable preprocessing transformers and baseline estimators for DS_LAB."""

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


def normalize_categorical(values: Any) -> np.ndarray:
    """Convert supported missing category markers to the imputer's NaN marker."""
    array = np.asarray(values, dtype=object)
    return np.where(pd.isna(array), np.nan, array)


def build_preprocessing(
    numeric: Sequence[str],
    categorical: Sequence[str] = (),
) -> Any:
    """Build a ColumnTransformer for numeric and optional categorical features."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        numeric_pipeline = Pipeline([
            ("imputation", SimpleImputer(strategy="median")),
            ("standardisation", StandardScaler()),
        ])
        transformers.append(("numerique", numeric_pipeline, list(numeric)))

    if categorical:
        categorical_pipeline = Pipeline([
            ("types", FunctionTransformer(normalize_categorical)),
            ("imputation", SimpleImputer(strategy="most_frequent")),
            ("encodage", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categoriel", categorical_pipeline, list(categorical)))

    if not transformers:
        raise ValueError("At least one numeric or categorical feature is required.")

    return ColumnTransformer(transformers)


class CategoryMedianRegressor(RegressorMixin, BaseEstimator):
    """Predict the median for the observed category, falling back to the global median."""

    def __init__(self, category: str = "Product_Category"):
        self.category = category

    def fit(self, X: pd.DataFrame, y: Any):
        """Learn category medians from the training rows only."""
        values = pd.Series(np.asarray(y), index=X.index)
        self.medians_ = values.groupby(X[self.category], observed=True).median()
        self.global_median_ = float(values.median())
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Apply the trained medians, including for missing and unseen categories."""
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self, "medians_")
        return X[self.category].map(self.medians_).astype(float).fillna(self.global_median_).to_numpy()
