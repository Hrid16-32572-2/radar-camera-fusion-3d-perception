from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "depth_m"


def load_fusion_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fusion table not found: {path}")
    frame = pd.read_csv(path)
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Expected target column `{TARGET_COLUMN}` in fusion table.")
    return frame


def split_modalities(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    y = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    keep = y.notna() & (y > 0)
    frame = frame.loc[keep].copy()
    y = y.loc[keep]

    camera_columns = [column for column in frame.columns if column.startswith("camera_")]
    radar_columns = [column for column in frame.columns if column.startswith("radar_")]
    shared_columns = [column for column in ["category_name"] if column in frame.columns]
    if not camera_columns:
        raise ValueError("No camera feature columns found. Expected columns with `camera_` prefix.")
    if not radar_columns:
        raise ValueError("No radar feature columns found. Expected columns with `radar_` prefix.")

    camera_x = frame[camera_columns + shared_columns]
    radar_x = frame[radar_columns]
    fusion_x = frame[camera_columns + radar_columns + shared_columns]
    return camera_x, radar_x, fusion_x, y


def build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = [column for column in x.columns if pd.api.types.is_numeric_dtype(x[column])]
    categorical_columns = [column for column in x.columns if column not in numeric_columns]

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )

