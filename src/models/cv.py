from __future__ import annotations

import time

import numpy as np

from ..utils.logging import get_logger
from .dataset import Dataset
from .factory import build_model
from .metrics import compute_metrics, metric_value

log = get_logger("cv")


def run_cv(cfg: dict, ds: Dataset, metric: str = "macro_f1", level: str = "segment", verbose: bool = True) -> dict:
    agg = cfg.get("evaluation", {}).get("recording_aggregation", "mean_proba")
    fold_ids = sorted(int(f) for f in set(ds.fold[ds.train_mask & ~ds.is_aug]) if f >= 0)
    if len(fold_ids) < 2:
        raise RuntimeError("Butuh minimal 2 fold pada data train (cek split.n_folds)")
    if cfg["model"]["mode"] == "hybrid" and len(fold_ids) < 3:
        raise RuntimeError("Mode hybrid butuh split.n_folds >= 3 (fold dalam untuk fitur KNN out-of-fold)")

    scores, best_iters, fold_metrics = [], [], []
    t0 = time.time()
    for f in fold_ids:
        val = ds.train_mask & ~ds.is_aug & (ds.fold == f)
        tr = ds.train_mask & (ds.fold != f)
        model = build_model(cfg, ds.n_classes)
        model.fit(ds.X[tr], ds.y[tr], folds=ds.fold[tr], X_val=ds.X[val], y_val=ds.y[val])
        proba = model.predict_proba(ds.X[val])
        s = metric_value(metric, ds.y[val], proba, ds.rec[val], level, agg)
        scores.append(s)
        fold_metrics.append(compute_metrics(ds.y[val], proba))
        if getattr(model, "best_iteration_", None):
            best_iters.append(int(model.best_iteration_))
        if verbose:
            log.info("  fold %d | %s (%s) = %.4f | train=%d val=%d", f, metric, level, s, int(tr.sum()), int(val.sum()))
    res = {
        "scores": [float(s) for s in scores],
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "best_iterations": best_iters,
        "n_estimators_final": int(np.median(best_iters)) if best_iters else None,
        "fold_metrics": fold_metrics,
        "seconds": round(time.time() - t0, 1),
    }
    if verbose:
        log.info("CV %s (%s): %.4f ± %.4f (%d fold, %.0f detik)", metric, level, res["mean"], res["std"], len(scores), res["seconds"])
    return res
