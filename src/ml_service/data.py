"""Data loading, schema definition and validation.

The demo uses the Wisconsin Diagnostic Breast Cancer dataset that ships with
scikit-learn, so training is fully reproducible offline. Swapping in another
tabular dataset only requires changing `load_dataset`.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

TARGET = "malignant"  # 1 = malignant (the class we must not miss), 0 = benign


def _snake(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def load_dataset() -> pd.DataFrame:
    """Return features plus a binary `malignant` target column."""
    bunch = load_breast_cancer(as_frame=True)
    features = bunch.data.rename(columns=_snake)
    # sklearn encodes malignant as 0; flip so the positive class is the one we care about.
    target = (bunch.target == 0).astype(int).rename(TARGET)
    return pd.concat([features, target], axis=1)


def feature_names(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != TARGET]


class DataValidationError(ValueError):
    pass


def validate(df: pd.DataFrame) -> None:
    """Fail fast on data problems before any training happens."""
    problems: list[str] = []
    if TARGET not in df.columns:
        problems.append(f"missing target column '{TARGET}'")
    feats = feature_names(df)
    if not feats:
        problems.append("no feature columns")
    non_numeric = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        problems.append(f"non-numeric features: {non_numeric}")
    if df.isna().any().any():
        problems.append(f"null values in: {df.columns[df.isna().any()].tolist()}")
    numeric = [c for c in feats if c not in non_numeric]
    if numeric and not np.isfinite(df[numeric].to_numpy()).all():
        problems.append("non-finite feature values")
    if numeric and (df[numeric] < 0).any().any():
        problems.append("negative measurements (all features are physical sizes/ratios)")
    if TARGET in df.columns and not set(df[TARGET].unique()) <= {0, 1}:
        problems.append("target is not binary 0/1")
    if len(df) < 100:
        problems.append(f"too few rows ({len(df)})")
    if problems:
        raise DataValidationError("; ".join(problems))


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """Stable hash of the training data, stored with the model for lineage."""
    hashed = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def split(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60/20/20 split into train / validation / test."""
    train, temp = train_test_split(df, test_size=0.4, stratify=df[TARGET], random_state=seed)
    val, test = train_test_split(temp, test_size=0.5, stratify=temp[TARGET], random_state=seed)
    return train, val, test
