from __future__ import annotations

import numpy as np

from .knn import KNNFeatureGenerator
from .xgb import XGBModel


def make_oof_knn_features(X, y, folds, gen_factory) -> np.ndarray:
    uniq = np.unique(folds)
    if len(uniq) < 2:
        raise ValueError("Hybrid butuh minimal 2 fold berbeda pada data latih untuk fitur out-of-fold")
    K = None
    for g in uniq:
        m = folds == g
        gen = gen_factory().fit(X[~m], y[~m])
        Kg = gen.transform(X[m])
        if K is None:
            K = np.zeros((len(X), Kg.shape[1]), dtype=np.float32)
        K[m] = Kg
    return K


class HybridModel:
    def __init__(self, cfg_model: dict, n_classes: int, seed: int, n_jobs: int = -1, final_n_estimators: int | None = None):
        self.cfg_model, self.n_classes, self.n_jobs = cfg_model, n_classes, n_jobs
        self.xgb_ = XGBModel(cfg_model["xgboost"], n_classes, seed, n_jobs, final_n_estimators)
        self.best_iteration_ = None

    def _gen(self) -> KNNFeatureGenerator:
        m = self.cfg_model
        return KNNFeatureGenerator(
            m["knn"], m["hybrid"]["knn_features"], self.n_classes,
            scaler=m.get("scaler", "standard"), pca=m.get("pca"), n_jobs=self.n_jobs,
        )

    def fit(self, X, y, folds=None, X_val=None, y_val=None):
        if folds is None:
            raise ValueError("HybridModel.fit membutuhkan `folds` (untuk fitur KNN out-of-fold)")
        K_oof = make_oof_knn_features(X, y, folds, self._gen)
        self.knn_gen_ = self._gen().fit(X, y)  # untuk data baru: dilatih pada SELURUH data latih
        # sanity check kebocoran: akurasi KNN out-of-fold pada train (bandingkan dengan akurasi KNN pada test)
        self.knn_oof_acc_ = None
        if self.cfg_model["hybrid"]["knn_features"].get("class_proba", True):
            self.knn_oof_acc_ = float(np.mean(K_oof[:, : self.n_classes].argmax(axis=1) == y))
        Xa = np.hstack([X, K_oof])
        Xv = None
        if X_val is not None and len(X_val):
            Xv = np.hstack([X_val, self.knn_gen_.transform(X_val)])
        self.xgb_.fit(Xa, y, X_val=Xv, y_val=y_val)
        self.best_iteration_ = self.xgb_.best_iteration_
        self.n_acoustic_ = X.shape[1]
        self.knn_feature_names_ = self.knn_gen_.feature_names()
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.xgb_.predict_proba(np.hstack([X, self.knn_gen_.transform(X)]))
