"""Loading, encoding and train/test alignment."""
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import (CATEGORICAL_FEATURES, DATA_DIR, GROUP_COL, ID_COL, TARGET)
from .features import create_features

# Identifiers and raw columns removed before modelling
DROP_COLUMNS = [ID_COL, "src_ip", "dest_ip", GROUP_COL, "length"]


@dataclass
class Datasets:
    X_raw: pd.DataFrame       # string categoricals (CatBoost)
    X: pd.DataFrame           # one-hot encoded (all other models)
    y: pd.Series
    groups: pd.Series         # second_frame, used for group-aware CV
    X_test_raw: pd.DataFrame
    X_test: pd.DataFrame
    test_ids: pd.Series


def load_data(data_dir: Path = DATA_DIR):
    """Read train_data.csv (labelled) and test_data.csv (unlabelled)."""
    train = pd.read_csv(Path(data_dir) / "train_data.csv")
    test = pd.read_csv(Path(data_dir) / "test_data.csv")
    train = train.drop(columns=[ID_COL], errors="ignore")
    return train, test


def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """XGBoost/LightGBM reject names containing [ ] < , : " (frequent in `info`).
    Deterministic, so train and test get identical names."""
    seen, new_cols = {}, []
    for c in df.columns:
        c2 = re.sub(r"[^0-9a-zA-Z_]+", "_", str(c))
        if c2 in seen:
            seen[c2] += 1
            c2 = f"{c2}_{seen[c2]}"
        else:
            seen[c2] = 0
        new_cols.append(c2)
    out = df.copy()
    out.columns = new_cols
    return out


def one_hot(df: pd.DataFrame, cat_cols=CATEGORICAL_FEATURES) -> pd.DataFrame:
    cats = [c for c in cat_cols if c in df.columns]
    return pd.get_dummies(df, columns=cats, dtype=int)


def encode_features(df: pd.DataFrame, cat_cols=CATEGORICAL_FEATURES) -> pd.DataFrame:
    """One-hot + column-name sanitising (used for ablation subsets too)."""
    return sanitize_columns(one_hot(df, cat_cols))


def build_datasets(train_raw: pd.DataFrame, test_raw: pd.DataFrame) -> Datasets:
    train_f = create_features(train_raw)
    test_f = create_features(test_raw)

    groups = train_f[GROUP_COL].copy()
    test_ids = test_f[ID_COL].copy() if ID_COL in test_f else pd.Series(test_f.index)

    train_f = train_f.drop(columns=DROP_COLUMNS, errors="ignore")
    test_f = test_f.drop(columns=DROP_COLUMNS, errors="ignore")

    y = train_f[TARGET].copy()
    X_raw = train_f.drop(columns=[TARGET])
    X_test_raw = test_f.copy()
    assert list(X_raw.columns) == list(X_test_raw.columns), set(X_raw.columns) ^ set(X_test_raw.columns)

    for col in CATEGORICAL_FEATURES:
        X_raw[col] = X_raw[col].fillna("Unknown").astype(str)
        X_test_raw[col] = X_test_raw[col].fillna("Unknown").astype(str)

    X = one_hot(X_raw)
    X_test = one_hot(X_test_raw).reindex(columns=X.columns, fill_value=0)
    X, X_test = sanitize_columns(X), sanitize_columns(X_test)
    assert X.columns.equals(X_test.columns)

    return Datasets(X_raw, X, y, groups, X_test_raw, X_test, test_ids)
