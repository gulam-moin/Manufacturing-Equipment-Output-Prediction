"""Pre-processing shared by training, the FastAPI service and the Streamlit app.

Keeping it in one module means the model sees identically prepared data
at training time and at prediction time.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw rows into the model's feature frame.

    * Timestamp -> Hour (docs step 1). Month is not used: the data covers
      only 1 Jan - 11 Feb 2023, so a Month coefficient could not generalise.
    * Temperature_Pressure_Ratio and Total_Cycle_Time are computed when
      they are missing from the input.
    """
    out = df.copy()
    if "Timestamp" in out.columns:
        ts = pd.to_datetime(out["Timestamp"], format="%d-%m-%Y %H:%M")
        out["Hour"] = ts.dt.hour
        out = out.drop(columns="Timestamp")

    if "Temperature_Pressure_Ratio" not in out.columns:
        out["Temperature_Pressure_Ratio"] = (out["Injection_Temperature"] / out["Injection_Pressure"]).round(3)
    if "Total_Cycle_Time" not in out.columns:
        out["Total_Cycle_Time"] = out["Cycle_Time"] + out["Cooling_Time"]

    out[NUMERIC_FEATURES] = out[NUMERIC_FEATURES].astype(float)
    out[CATEGORICAL_FEATURES] = out[CATEGORICAL_FEATURES].astype(object)
    return out[MODEL_FEATURES]


class IQRCapper(BaseEstimator, TransformerMixin):
    """Cap numeric values to [Q1 - k*IQR, Q3 + k*IQR] learned on training data.

    Capping (instead of dropping rows) keeps all 1000 records and handles
    extreme values arriving at prediction time the same way as in training.
    NaNs pass through untouched and are imputed later in the pipeline.
    """

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        iqr = q3 - q1
        self.lower_ = (q1 - self.factor * iqr).to_numpy()
        self.upper_ = (q3 + self.factor * iqr).to_numpy()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        return X.clip(self.lower_, self.upper_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def iqr_outlier_counts(df: pd.DataFrame, factor: float = 1.5) -> pd.Series:
    """Number of values outside the IQR fences, per column (used in the EDA)."""
    q1, q3 = df.quantile(0.25), df.quantile(0.75)
    iqr = q3 - q1
    return ((df < q1 - factor * iqr) | (df > q3 + factor * iqr)).sum()
