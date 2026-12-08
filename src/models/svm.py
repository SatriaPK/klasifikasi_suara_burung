from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .knn import _make_preproc


# Klasifikasi SVM kernel RBF dengan normalisasi StandardScaler (Suwita dkk., 2026).
# Probabilitas kelas dari Platt scaling (kalibrasi sigmoid, CV internal 5-fold) dipakai untuk late fusion dan ROC.
class SVMModel:

    def __init__(self, svm_cfg: dict, scaler: str, pca: dict | None, n_classes: int, seed: int):
        self.svm_cfg, self.scaler, self.pca = svm_cfg, scaler, pca
        self.n_classes, self.seed = n_classes, seed
        self.best_iteration_ = None

    def fit(self, X, y, folds=None, X_val=None, y_val=None):
        c = self.svm_cfg
        gamma = c.get("gamma", "scale")
        steps = _make_preproc(self.scaler, self.pca)
        svc = SVC(kernel=c.get("kernel", "rbf"), C=float(c.get("C", 1.0)),
                  gamma=gamma if isinstance(gamma, str) else float(gamma),
                  class_weight=c.get("class_weight"), cache_size=float(c.get("cache_size_mb", 1000)),
                  random_state=self.seed)
        steps.append(("svm", CalibratedClassifierCV(svc, method="sigmoid", cv=int(c.get("calibration_cv", 5)),
                                                    ensemble=False)))
        self.pipe_ = Pipeline(steps).fit(X, y)
        self.classes_ = self.pipe_.classes_
        return self

    def predict_proba(self, X) -> np.ndarray:
        p = self.pipe_.predict_proba(X)
        out = np.zeros((len(X), self.n_classes), dtype=np.float64)
        out[:, self.classes_] = p
        return out
