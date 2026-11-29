from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..utils.paths import features_dir


@dataclass
class Dataset:
    df: pd.DataFrame
    X: np.ndarray
    y: np.ndarray
    classes: list[str]
    feature_cols: list[str]
    fold: np.ndarray
    subset: np.ndarray
    is_aug: np.ndarray
    rec: np.ndarray

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def train_mask(self) -> np.ndarray:
        # Semua baris train (asli + augmentasi)
        return self.subset == "train"

    @property
    def test_mask(self) -> np.ndarray:
        # Semua baris test (asli + augmentasi)
        return (self.subset == "test") & (~self.is_aug)


def load_dataset(cfg: dict, search: bool = False) -> Dataset:
    fdir = features_dir(cfg, search)
    pq = fdir / "features.parquet"
    if not pq.exists():
        raise FileNotFoundError(f"{pq} tidak ada. Jalankan stage `extract` dulu.")
    df = pd.read_parquet(pq)
    feature_cols = json.loads((fdir / "feature_names.json").read_text(encoding="utf-8"))
    classes = sorted(df["species"].astype(str).unique().tolist())
    cmap = {c: i for i, c in enumerate(classes)}
    X = np.nan_to_num(df[feature_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return Dataset(
        df=df, X=X,
        y=df["species"].astype(str).map(cmap).to_numpy(dtype=np.int64),
        classes=classes, feature_cols=feature_cols,
        fold=df["fold"].to_numpy(dtype=np.int64),
        subset=df["subset"].astype(str).to_numpy(),
        is_aug=df["is_aug"].to_numpy(dtype=bool),
        rec=df["recording_id"].astype(str).to_numpy(),
    )
