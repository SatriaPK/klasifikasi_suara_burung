"""Pembuat model berdasarkan config.model.mode."""
from __future__ import annotations

from .hybrid import HybridModel
from .knn import KNNModel
from .xgb import XGBModel


def build_model(cfg: dict, n_classes: int, final_n_estimators: int | None = None):
    m = cfg["model"]
    mode = m["mode"]
    seed, n_jobs = int(cfg["seed"]), int(cfg.get("n_jobs", -1))
    if mode == "knn":
        return KNNModel(m["knn"], m.get("scaler", "standard"), m.get("pca"), n_classes, n_jobs)
    if mode == "xgboost":
        return XGBModel(m["xgboost"], n_classes, seed, n_jobs, final_n_estimators)
    if mode == "hybrid":
        return HybridModel(m, n_classes, seed, n_jobs, final_n_estimators)
    raise ValueError(f"model.mode harus salah satu dari hybrid | knn | xgboost, bukan '{mode}'")
