from __future__ import annotations

import numpy as np
from sklearn.utils.class_weight import compute_sample_weight


class XGBModel:
    def __init__(self, params: dict, n_classes: int, seed: int, n_jobs: int = -1, final_n_estimators: int | None = None):
        p = dict(params)
        self.early_stopping_rounds = p.pop("early_stopping_rounds", None)
        self.class_weight = p.pop("class_weight", None)
        self.params = p
        self.n_classes, self.seed, self.n_jobs = n_classes, seed, n_jobs
        self.final_n_estimators = final_n_estimators
        self.best_iteration_ = None

    def fit(self, X, y, folds=None, X_val=None, y_val=None):
        from xgboost import XGBClassifier

        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError("XGBoost butuh minimal 2 kelas pada data latih")
        y_enc = np.searchsorted(classes, y)

        params = dict(self.params)
        
        # Setup device untuk XGBoost
        try:
            from ..utils.device import get_device
            device = get_device()
            if device.is_cuda():
                params.setdefault("tree_method", "gpu_hist")
                params.setdefault("gpu_id", device.cuda_device_id)
                params.setdefault("predictor", "gpu_predictor")
            else:
                params.setdefault("tree_method", "hist")
        except (ImportError, RuntimeError):
            # Fallback jika device belum disetup
            params.setdefault("tree_method", "hist")
        
        params.update(random_state=self.seed, n_jobs=self.n_jobs, verbosity=0)

        eval_set = None
        if self.final_n_estimators is not None:  # model final: tanpa early stopping
            params["n_estimators"] = int(self.final_n_estimators)
        elif self.early_stopping_rounds and X_val is not None and len(X_val):
            m = np.isin(y_val, classes)
            if m.sum() > 0:
                params["early_stopping_rounds"] = int(self.early_stopping_rounds)
                eval_set = [(X_val[m], np.searchsorted(classes, y_val[m]))]

        sw = compute_sample_weight("balanced", y_enc) if self.class_weight == "balanced" else None
        self.model_ = XGBClassifier(**params)
        kw = {"eval_set": eval_set, "verbose": False} if eval_set is not None else {"verbose": False}
        self.model_.fit(X, y_enc, sample_weight=sw, **kw)
        self.classes_ = classes
        if eval_set is not None:
            self.best_iteration_ = int(self.model_.best_iteration) + 1
        else:
            self.best_iteration_ = int(params.get("n_estimators", 100))
        return self

    def predict_proba(self, X) -> np.ndarray:
        p = self.model_.predict_proba(X)
        out = np.zeros((len(X), self.n_classes), dtype=np.float64)
        out[:, self.classes_] = p
        return out

    def feature_importances(self) -> np.ndarray:
        return self.model_.feature_importances_
