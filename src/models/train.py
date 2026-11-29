from __future__ import annotations

import json
import platform
import time
from datetime import datetime
from importlib import metadata

import joblib
import yaml

from ..utils.config import path_from, public_cfg
from ..utils.device import setup_device
from ..utils.logging import get_logger
from ..utils.paths import resolve_bandpass
from ..utils.seed import set_seed
from .cv import run_cv
from .dataset import load_dataset
from .factory import build_model
from .params import apply_tuned, apply_variant

log = get_logger("train")

_PKGS = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "librosa", "soundfile", "noisereduce", "optuna", "joblib", "pyarrow"]


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for p in _PKGS:
        try:
            out[p] = metadata.version(p)
        except Exception:
            out[p] = None
    return out


def run(cfg: dict) -> None:
    cfg, variant = apply_variant(cfg, cfg.get("train", {}).get("variant"))
    cfg = apply_tuned(cfg)
    set_seed(int(cfg["seed"]))
    
    # Setup device (CUDA/CPU)
    device = setup_device(cfg)
    
    mode = cfg["model"]["mode"]
    ds = load_dataset(cfg)
    n_tr, n_aug = int((ds.train_mask & ~ds.is_aug).sum()), int((ds.train_mask & ds.is_aug).sum())
    log.info("Mode=%s | varian=%s | %d kelas | train=%d segmen asli + %d augmentasi | %d fitur akustik",
             mode, variant, ds.n_classes, n_tr, n_aug, ds.X.shape[1])

    cv_res, final_n = None, None
    tcfg = cfg.get("train", {})
    if tcfg.get("cv", True):
        log.info("Cross-validation (Stratified GroupKFold) di data train ...")
        cv_res = run_cv(cfg, ds, cfg.get("tuning", {}).get("metric", "macro_f1"), "segment")
        final_n = cv_res["n_estimators_final"]
        if final_n:
            log.info("n_estimators final XGBoost = median iterasi terbaik CV = %d", final_n)

    log.info("Melatih model final pada seluruh data train ...")
    model = build_model(cfg, ds.n_classes, final_n_estimators=final_n)
    t0 = time.time()
    model.fit(ds.X[ds.train_mask], ds.y[ds.train_mask], folds=ds.fold[ds.train_mask])
    fit_s = round(time.time() - t0, 1)
    log.info("Selesai dilatih (%.1f detik)", fit_s)

    run_dir = path_from(cfg, "experiments_dir") / f"{datetime.now():%Y-%m-%d_%H%M%S}_{mode}_{variant}"
    run_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model, "mode": mode, "variant": variant, "classes": ds.classes, "feature_cols": ds.feature_cols,
        "config": public_cfg(cfg), "bandpass": resolve_bandpass(cfg),
        "knn_oof_acc": getattr(model, "knn_oof_acc_", None),
        "device": str(device),
    }
    joblib.dump(bundle, run_dir / "model.joblib", compress=3)
    (run_dir / "config_snapshot.yaml").write_text(yaml.safe_dump(public_cfg(cfg), sort_keys=False, allow_unicode=True), encoding="utf-8")
    (run_dir / "train_info.json").write_text(json.dumps({
        "mode": mode, "variant": variant, "seed": cfg["seed"], "fit_seconds": fit_s,
        "n_train_segments": n_tr, "n_aug_segments": n_aug, "classes": ds.classes,
        "cv": cv_res, "knn_oof_acc": bundle["knn_oof_acc"], "device": str(device), "versions": _versions(),
    }, indent=2), encoding="utf-8")
    (path_from(cfg, "experiments_dir") / "latest_run.txt").write_text(run_dir.name, encoding="utf-8")
    log.info("Run tersimpan: %s", run_dir)
