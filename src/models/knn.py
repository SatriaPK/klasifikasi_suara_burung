from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _make_preproc(scaler: str, pca: dict | None) -> list:
    steps = []
    if scaler == "standard":
        steps.append(("scaler", StandardScaler()))
    if pca and pca.get("enabled"):
        steps.append(("pca", PCA(n_components=pca.get("n_components", 0.95), svd_solver="full", random_state=0)))
    return steps

# Klasifikasi KNN
class KNNModel:

    def __init__(self, knn_cfg: dict, scaler: str, pca: dict | None, n_classes: int, n_jobs: int = -1):
        self.knn_cfg, self.scaler, self.pca = knn_cfg, scaler, pca
        self.n_classes, self.n_jobs = n_classes, n_jobs
        self.best_iteration_ = None

    def fit(self, X, y, folds=None, X_val=None, y_val=None):
        k = min(int(self.knn_cfg.get("k", 5)), len(X))
        steps = _make_preproc(self.scaler, self.pca)
        steps.append(("knn", KNeighborsClassifier(
            n_neighbors=k, metric=self.knn_cfg.get("metric", "euclidean"),
            weights=self.knn_cfg.get("weights", "distance"), n_jobs=self.n_jobs)))
        self.pipe_ = Pipeline(steps).fit(X, y)
        self.classes_ = self.pipe_.classes_
        return self

    def predict_proba(self, X) -> np.ndarray:
        p = self.pipe_.predict_proba(X)
        out = np.zeros((len(X), self.n_classes), dtype=np.float64)
        out[:, self.classes_] = p
        return out

# Funsi untuk menghasilkan fitur KNN (probabilitas kelas + jarak tetangga) untuk stacking di model hybrid.
class KNNFeatureGenerator:

    def __init__(self, knn_cfg: dict, flags: dict, n_classes: int, scaler: str = "standard",
                 pca: dict | None = None, n_jobs: int = -1):
        self.k = int(knn_cfg.get("k", 5))
        self.metric = knn_cfg.get("metric", "euclidean")
        self.weights = knn_cfg.get("weights", "distance")
        self.flags, self.n_classes, self.scaler, self.pca, self.n_jobs = flags, n_classes, scaler, pca, n_jobs

    # nama fitur deterministik (tidak bergantung data)
    def feature_names(self) -> list[str]:
        C, f, names = self.n_classes, self.flags, []
        if f.get("class_proba", True):
            names += [f"knn_proba_{c}" for c in range(C)]
        if f.get("neighbor_dist_nearest", False):
            names.append("knn_dist_nearest")
        if f.get("neighbor_dist_mean", False):
            names.append("knn_dist_mean")
        if f.get("neighbor_dist_per_class", False):
            names += [f"knn_dist_class_{c}" for c in range(C)]
        return names

    def fit(self, X, y):
        self.pre_ = Pipeline(_make_preproc(self.scaler, self.pca)) if (self.scaler == "standard" or (self.pca and self.pca.get("enabled"))) else None
        Z = self.pre_.fit_transform(X) if self.pre_ is not None else np.asarray(X)
        self.y_ = np.asarray(y)
        self.nn_ = NearestNeighbors(n_neighbors=min(self.k, len(Z)), metric=self.metric, n_jobs=self.n_jobs).fit(Z)
        self.class_nn_ = {}
        if self.flags.get("neighbor_dist_per_class", False):
            for c in np.unique(self.y_):
                self.class_nn_[int(c)] = NearestNeighbors(n_neighbors=1, metric=self.metric, n_jobs=self.n_jobs).fit(Z[self.y_ == c])
        return self

    def transform(self, X) -> np.ndarray:
        Z = self.pre_.transform(X) if self.pre_ is not None else np.asarray(X)
        dist, idx = self.nn_.kneighbors(Z)
        lab = self.y_[idx]
        w = 1.0 / (dist + 1e-9) if self.weights == "distance" else np.ones_like(dist)
        C = self.n_classes
        cols = []
        if self.flags.get("class_proba", True):
            proba = np.stack([(w * (lab == c)).sum(axis=1) for c in range(C)], axis=1)
            proba = proba / np.clip(proba.sum(axis=1, keepdims=True), 1e-12, None)
            cols.append(proba)
        if self.flags.get("neighbor_dist_nearest", False):
            cols.append(dist[:, :1])
        if self.flags.get("neighbor_dist_mean", False):
            cols.append(dist.mean(axis=1, keepdims=True))
        if self.flags.get("neighbor_dist_per_class", False):
            fill = dist.max(axis=1)
            per = np.empty((len(Z), C))
            for c in range(C):
                if c in self.class_nn_:
                    per[:, c] = self.class_nn_[c].kneighbors(Z)[0][:, 0]
                else:  # kelas tidak ada di data latih fold ini
                    per[:, c] = fill
            cols.append(per)
        if not cols:
            raise ValueError("Tidak ada fitur KNN yang diaktifkan di model.hybrid.knn_features")
        return np.hstack(cols).astype(np.float32)
