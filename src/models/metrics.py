from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss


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
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
    }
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
