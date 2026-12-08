from __future__ import annotations

import json
from pathlib import Path

from ..utils.config import apply_overrides, path_from
from ..utils.logging import get_logger
from .cv import run_cv
from .dataset import load_dataset
from .params import tuned_params_file

log = get_logger("tune")


# Komponen model yang parameternya di-tune untuk tiap mode.
def _parts(mode: str) -> list[str]:
    return {"hybrid": ["knn", "xgboost"], "fusion": ["knn", "xgboost", "svm"]}.get(mode, [mode])


def _suggest(trial, name: str, spec: dict):
    t = spec["type"]
    if t == "int":
        return trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
    if t == "float":
        return trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False)))
    if t == "categorical":
        return trial.suggest_categorical(name, list(spec["choices"]))
    raise ValueError(f"Tipe parameter tuning tidak dikenal: {t}")


def run(cfg: dict) -> None:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    # Setup device (CUDA/CPU)
    from ..utils.device import setup_device
    setup_device(cfg)
    
    tcfg = cfg["tuning"]
    mode = cfg["model"]["mode"]
    parts = _parts(mode)
    space = {}
    for p in parts:
        space.update(tcfg["space"].get(p, {}))
    if not space:
        raise ValueError(f"tuning.space tidak punya parameter untuk mode '{mode}'")

    ds = load_dataset(cfg)
    metric, level = tcfg.get("metric", "macro_f1"), tcfg.get("level", "segment")
    log.info("Tuning mode=%s | %d trial | metrik=%s (%s) | parameter: %s", mode, tcfg["n_trials"], metric, level, list(space))

    def objective(trial):
        ov = {name: _suggest(trial, name, spec) for name, spec in space.items()}
        res = run_cv(apply_overrides(cfg, ov), ds, metric, level, verbose=False)
        log.info("  trial %d: %.4f ± %.4f | %s", trial.number, res["mean"], res["std"], ov)
        return res["mean"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=int(cfg["seed"])))
    study.optimize(objective, n_trials=int(tcfg["n_trials"]))

    f = tuned_params_file(cfg)
    data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    entry = {"params": study.best_params, "cv_score": study.best_value, "metric": metric, "level": level,
             "n_trials": int(tcfg["n_trials"])}
    for p in parts:
        data[p] = {**entry, "params": {k: v for k, v in study.best_params.items() if k in tcfg["space"].get(p, {})}}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data, indent=2), encoding="utf-8")
    log.info("Terbaik: %.4f | %s", study.best_value, study.best_params)
    log.info("Disimpan: %s (dipakai otomatis jika train.use_tuned_params: true)", f)
