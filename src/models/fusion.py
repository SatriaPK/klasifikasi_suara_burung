from __future__ import annotations

import copy

import numpy as np


def class_based_late_fusion(probas: list[np.ndarray], tie_eps: float = 1e-3) -> np.ndarray:
    """Class-based late fusion (Xie dkk., 2019, pers. 2-3).

    Setiap model i memprediksi label V_i(x) dengan probabilitas posterior W_i. Skor kelas k adalah
    jumlah posterior dari model-model yang memprediksi k:  Score_k = sum_{i: V_i(x)=k} W_ik.
    Label akhir = argmax_k Score_k.

    Agar keluaran bisa dipakai sebagai "probabilitas" (agregasi per rekaman, log-loss, ROC-AUC), skor
    dinormalisasi agar berjumlah 1. Rata-rata posterior semua model ditambahkan dengan bobot sangat kecil
    (`tie_eps`) hanya sebagai pemecah seri dan pengurut kelas yang skornya 0; argmax tidak berubah
    kecuali bila ada skor yang seri.
    """
    P = np.stack(probas)                                   # (M, N, C)
    M, N, C = P.shape
    pred = P.argmax(axis=2)                                # (M, N)  V_i(x)
    W = np.take_along_axis(P, pred[..., None], axis=2)[..., 0]  # (M, N)  posterior label terprediksi
    S = np.zeros((N, C))
    rows = np.arange(N)
    for i in range(M):
        np.add.at(S, (rows, pred[i]), W[i])
    S = S + tie_eps * P.mean(axis=0)
    return S / S.sum(axis=1, keepdims=True)


class LateFusionModel:
    """Melatih beberapa model secara terpisah (default KNN, XGBoost, SVM) lalu menggabungkan
    keputusan mereka dengan class-based late fusion. Tidak ada bobot yang dilatih."""

    def __init__(self, cfg: dict, n_classes: int, final_n_estimators: int | None = None):
        from .factory import build_model

        self.n_classes = n_classes
        fcfg = cfg["model"].get("fusion", {})
        self.member_names = list(fcfg.get("members", ["knn", "xgboost", "svm"]))
        self.tie_eps = float(fcfg.get("tie_eps", 1e-3))
        self.members_ = {}
        for name in self.member_names:
            c = copy.deepcopy(cfg)
            c["model"]["mode"] = name
            fn = final_n_estimators if name == "xgboost" else None
            self.members_[name] = build_model(c, n_classes, final_n_estimators=fn)
        self.best_iteration_ = None

    @classmethod
    def from_fitted(cls, members: dict, n_classes: int, tie_eps: float = 1e-3) -> "LateFusionModel":
        obj = cls.__new__(cls)
        obj.n_classes, obj.tie_eps = n_classes, tie_eps
        obj.member_names, obj.members_ = list(members), dict(members)
        obj.best_iteration_ = getattr(members.get("xgboost"), "best_iteration_", None)
        return obj

    @property
    def xgb_(self):  # dipakai evaluate.py untuk feature importance
        return self.members_.get("xgboost")

    def fit(self, X, y, folds=None, X_val=None, y_val=None):
        for m in self.members_.values():
            m.fit(X, y, folds=folds, X_val=X_val, y_val=y_val)
        x = self.members_.get("xgboost")
        self.best_iteration_ = getattr(x, "best_iteration_", None) if x is not None else None
        return self

    def member_probas(self, X) -> dict[str, np.ndarray]:
        return {n: m.predict_proba(X) for n, m in self.members_.items()}

    def predict_proba(self, X) -> np.ndarray:
        return class_based_late_fusion(list(self.member_probas(X).values()), self.tie_eps)
