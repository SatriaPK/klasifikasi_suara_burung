from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, log_loss, precision_score,
                             recall_score, roc_auc_score)


# Fungsi untuk menggabungkan prediksi segmen menjadi prediksi per recording (untuk level evaluasi recording).
def aggregate_by_recording(proba: np.ndarray, rec: np.ndarray, y: np.ndarray, method: str = "mean_proba"):
    ids = np.unique(rec)
    C = proba.shape[1]
    P = np.zeros((len(ids), C))
    Y = np.zeros(len(ids), dtype=np.int64)
    for i, r in enumerate(ids):
        m = rec == r
        mean = proba[m].mean(axis=0)
        if method == "majority_vote":
            votes = np.bincount(proba[m].argmax(axis=1), minlength=C).astype(float)
            P[i] = votes / votes.sum() + 1e-6 * mean  # seri dipecah dengan rata-rata probabilitas
            P[i] /= P[i].sum()
        elif method == "mean_proba":
            P[i] = mean
        else:
            raise ValueError("recording_aggregation harus mean_proba | majority_vote")
        Y[i] = np.bincount(y[m]).argmax()
    return ids, Y, P


def topk_accuracy(y: np.ndarray, proba: np.ndarray, k: int) -> float:
    k = min(k, proba.shape[1])
    top = np.argsort(-proba, axis=1)[:, :k]
    return float(np.mean([y[i] in top[i] for i in range(len(y))]))


def compute_metrics(y: np.ndarray, proba: np.ndarray, topk: list[int] | None = None) -> dict:
    pred = proba.argmax(axis=1)
    labels = np.unique(y)
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        # balanced accuracy = rata-rata recall per kelas (Xie dkk., 2019, pers. 4)
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y, pred, labels=labels, average="weighted", zero_division=0)),
        "macro_recall": float(recall_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_recall": float(recall_score(y, pred, labels=labels, average="weighted", zero_division=0)),
    }
    # ROC-AUC one-vs-rest (Suwita dkk., 2026, Gbr. 7): macro dan micro
    try:
        C = proba.shape[1]
        if len(labels) == C and C > 2:
            Y = np.eye(C)[y]
            out["roc_auc_macro"] = float(roc_auc_score(Y, proba, average="macro"))
            out["roc_auc_micro"] = float(roc_auc_score(Y, proba, average="micro"))
        elif C == 2 and len(labels) == 2:
            out["roc_auc_macro"] = out["roc_auc_micro"] = float(roc_auc_score(y, proba[:, 1]))
    except Exception:
        pass
    for k in topk or []:
        if k < proba.shape[1]:
            out[f"top{k}_accuracy"] = topk_accuracy(y, proba, k)
    try:
        p = np.clip(proba, 1e-12, 1.0)
        out["log_loss"] = float(log_loss(y, p / p.sum(axis=1, keepdims=True), labels=list(range(proba.shape[1]))))
    except Exception:
        pass
    return out


def metric_value(name: str, y: np.ndarray, proba: np.ndarray, rec: np.ndarray, level: str, aggregation: str = "mean_proba") -> float:
    if level == "recording":
        _, y, proba = aggregate_by_recording(proba, rec, y, aggregation)
    elif level != "segment":
        raise ValueError("level harus segment | recording")
    m = compute_metrics(y, proba)
    if name not in m:
        raise ValueError(f"Metrik '{name}' tidak dikenal. Tersedia: {sorted(m)}")
    return m[name]
