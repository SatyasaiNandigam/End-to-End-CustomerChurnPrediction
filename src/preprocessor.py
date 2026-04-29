import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from .config import (
    CATEGORICAL_COLS_INT,
    NUMERICAL_COLS_MEAN,
    NUMERICAL_COLS_MEDIAN,
    NUMERICAL_COLS_MODE,
    NUMERICAL_COLS_ORDER_COUNT,
)


def remove_inconsistent_rows(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.Series, int]:
    """Drop rows where Tenure=0 but DaySinceLastOrder>0 (logically impossible new customers)."""
    mask = (X["Tenure"] == 0) & (X["DaySinceLastOrder"] > 0)
    n_removed = int(mask.sum())
    if n_removed:
        bad_idx = X[mask].index
        X = X.drop(bad_idx)
        y = y.drop(bad_idx)
    return X, y, n_removed


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = (
        X.select_dtypes(include=["object", "category"]).columns.tolist()
        + [c for c in CATEGORICAL_COLS_INT if c in X.columns]
    )
    all_numerical_cols = X.select_dtypes(include=np.number).columns.tolist()

    handled = set(
        NUMERICAL_COLS_MEDIAN
        + NUMERICAL_COLS_MEAN
        + NUMERICAL_COLS_MODE
        + NUMERICAL_COLS_ORDER_COUNT
        + CATEGORICAL_COLS_INT
    )
    remaining_numerical = [c for c in all_numerical_cols if c not in handled]

    return ColumnTransformer(
        transformers=[
            (
                "num_median",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                NUMERICAL_COLS_MEDIAN,
            ),
            (
                "num_mean",
                Pipeline([("imputer", SimpleImputer(strategy="mean"))]),
                NUMERICAL_COLS_MEAN,
            ),
            (
                "num_mode",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]),
                NUMERICAL_COLS_MODE,
            ),
            (
                "num_order_count",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="mean")),
                    ("rounder", FunctionTransformer(np.round)),
                ]),
                NUMERICAL_COLS_ORDER_COUNT,
            ),
            (
                "num_remaining",
                Pipeline([("imputer", SimpleImputer(strategy="mean"))]),
                remaining_numerical,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                categorical_cols,
            ),
        ],
        remainder="passthrough",
    )
