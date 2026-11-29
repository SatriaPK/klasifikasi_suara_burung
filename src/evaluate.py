from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from .models.dataset import load_dataset
from .models.metrics import aggregate_by_recording, compute_metrics
from .utils.config import path_from
from .utils.logging import get_logger

log = get_logger("evaluate")


def find_run(cfg: dict, run: str | None) -> Path:
    exp = path_from(cfg, "experiments_dir")
    if run:
        p = Path(run)
        p = p if p.is_absolute() or p.exists() else exp / run
    else:
        f = exp / "latest_run.txt"
        if not f.exists():
            raise FileNotFoundError("Belum ada model. Jalankan --stage train dulu.")
        p = exp / f.read_text(encoding="utf-8").strip()
    if not (p / "model.joblib").exists():
        raise FileNotFoundError(f"model.joblib tidak ada di {p}")
    return p


def _plot_cm(cm: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    n = len(labels)
    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    size = max(5.0, 0.45 * n + 3)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=8); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya"); ax.set_title(title)
    if n <= 20:
        for i in range(n):
            for j in range(n):
                if cm[i, j]:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _report(y, proba, classes, level, run_dir, topk) -> dict:
    labels = list(range(len(classes)))
    pred = proba.argmax(axis=1)
    m = compute_metrics(y, proba, topk)
    rep = classification_report(y, pred, labels=labels, target_names=classes, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(run_dir / f"report_{level}.csv")
    cm = confusion_matrix(y, pred, labels=labels)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(run_dir / f"confusion_{level}.csv")
    _plot_cm(cm, classes, f"Confusion matrix ({level}-level)", run_dir / f"confusion_{level}.png")
    off = [(classes[i], classes[j], int(cm[i, j])) for i in labels for j in labels if i != j and cm[i, j] > 0]
    m["top_confusions"] = sorted(off, key=lambda t: -t[2])[:10]
    return m


def run(cfg: dict, run: str | None = None) -> None:
    # Setup device (CUDA/CPU) untuk evaluasi
    from .utils.device import setup_device
    setup_device(cfg)
    
    run_dir = find_run(cfg, run)
    bundle = joblib.load(run_dir / "model.joblib")
    model, classes = bundle["model"], bundle["classes"]
    ds = load_dataset(cfg)
    if ds.classes != classes:
        raise RuntimeError("Daftar kelas pada fitur berbeda dengan model. Pastikan extract & train memakai data/config yang sama.")
    te = ds.test_mask
    if te.sum() == 0:
        raise RuntimeError("Tidak ada data test di cache fitur.")
    log.info("Evaluasi %s pada TEST SET: %d segmen, %d rekaman", run_dir.name, int(te.sum()), len(np.unique(ds.rec[te])))

    t0 = time.time()
    proba = model.predict_proba(ds.X[te])
    pred_s = time.time() - t0
    y, rec = ds.y[te], ds.rec[te]
    topk = list(cfg.get("evaluation", {}).get("topk", [3, 5]))
    agg = cfg.get("evaluation", {}).get("recording_aggregation", "mean_proba")

    metrics = {"run": run_dir.name, "mode": bundle["mode"], "variant": bundle["variant"],
               "predict_seconds_per_1000_segments": round(pred_s / max(len(y), 1) * 1000, 3)}
    metrics["segment"] = _report(y, proba, classes, "segment", run_dir, topk)
    _, y_r, p_r = aggregate_by_recording(proba, rec, y, agg)
    metrics["recording"] = _report(y_r, p_r, classes, "recording", run_dir, topk)
    metrics["recording_aggregation"] = agg

    # sanity check kebocoran: akurasi KNN out-of-fold (train) harus mendekati akurasi KNN pada test
    if bundle["mode"] == "hybrid" and bundle.get("knn_oof_acc") is not None:
        knn_test = model.knn_gen_.transform(ds.X[te])[:, : ds.n_classes]
        knn_test_acc = float(np.mean(knn_test.argmax(axis=1) == y))
        gap = bundle["knn_oof_acc"] - knn_test_acc
        metrics["sanity_knn"] = {"oof_train_acc": bundle["knn_oof_acc"], "test_acc": knn_test_acc, "gap": gap}
        log.info("Sanity KNN: akurasi out-of-fold train=%.3f vs test=%.3f (selisih %.3f)", bundle["knn_oof_acc"], knn_test_acc, gap)
        if gap > 0.10:
            log.warning("OOF train jauh lebih tinggi daripada test (>0.10). Curigai kebocoran (cek split/group) atau domain shift.")

    # feature importance (XGBoost / hybrid)
    xgb = getattr(model, "xgb_", model if bundle["mode"] == "xgboost" else None)
    if xgb is not None and hasattr(xgb, "feature_importances"):
        names = list(bundle["feature_cols"])
        if bundle["mode"] == "hybrid":
            names += model.knn_feature_names_
        imp = pd.Series(xgb.feature_importances(), index=names).sort_values(ascending=False)
        imp.to_csv(run_dir / "feature_importance.csv", header=["importance"])

    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    for lvl in ("segment", "recording"):
        m = metrics[lvl]
        log.info("[%s] n=%d | akurasi=%.4f | macro-F1=%.4f | weighted-F1=%.4f%s", lvl, m["n"], m["accuracy"], m["macro_f1"], m["weighted_f1"],
                 "".join(f" | top{k}={m[f'top{k}_accuracy']:.4f}" for k in topk if f"top{k}_accuracy" in m))
    log.info("Hasil lengkap: %s", run_dir)
