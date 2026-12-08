from __future__ import annotations

import json
from pathlib import Path

from ..utils.config import apply_overrides, path_from
from ..utils.logging import get_logger

log = get_logger("params")


# Komponen model yang parameternya di-tune untuk tiap mode.
def _parts(mode: str) -> list[str]:
    return {"hybrid": ["knn", "xgboost"], "fusion": ["knn", "xgboost", "svm"]}.get(mode, [mode])


def tuned_params_file(cfg: dict) -> Path:
    return path_from(cfg, "experiments_dir") / "tuned_params.json"


def ablation_best_file(cfg: dict) -> Path:
    return path_from(cfg, "experiments_dir") / "ablation" / "ablation_best.json"


# Fungsi untuk menerapkan parameter hasil tuning (jika ada) ke config model yang aktif.
def apply_tuned(cfg: dict) -> dict:
    if not cfg.get("train", {}).get("use_tuned_params", True):
        return cfg
    f = tuned_params_file(cfg)
    if not f.exists():
        return cfg
    data = json.loads(f.read_text(encoding="utf-8"))
    mode = cfg["model"]["mode"]
    ov = {}
    for part in _parts(mode):
        ov.update(data.get(part, {}).get("params", {}))
    if ov:
        log.info("Memakai parameter hasil tuning (%s): %s", f.name, ov)
    return apply_overrides(cfg, ov)


# Fungsi untuk menerapkan varian dari ablation.variants ke config model yang aktif.
def apply_variant(cfg: dict, name: str | None) -> tuple[dict, str]:
    if not name:
        return cfg, "default"
    if name == "auto":
        f = ablation_best_file(cfg)
        if not f.exists():
            raise FileNotFoundError(f"train.variant: auto, tetapi {f} belum ada. Jalankan --stage ablation dulu.")
        name = json.loads(f.read_text(encoding="utf-8"))["best_variant"]
    for v in cfg.get("ablation", {}).get("variants", []):
        if v["name"] == name:
            out = apply_overrides(cfg, v.get("overrides"))
            out["model"]["mode"] = v["mode"]
            return out, name
    raise ValueError(f"Varian '{name}' tidak ada di ablation.variants")
