from __future__ import annotations

import json
import math

import pandas as pd

from ..features import build_features
from ..models.cv import run_cv
from ..models.dataset import load_dataset
from ..utils.config import apply_overrides
from ..utils.logging import get_logger
from ..utils.paths import best_bandpass_file
from . import preprocess

log = get_logger("tune_preprocess")


def _cand_cfg(cfg: dict, cand: dict | None) -> dict:
    ov = {"preprocess.bandpass.search.enabled": False}
    if cand is None:
        ov["preprocess.bandpass.enabled"] = False
    else:
        ov.update({"preprocess.bandpass.enabled": True,
                   "preprocess.bandpass.low_hz": cand.get("low_hz"),
                   "preprocess.bandpass.high_hz": cand.get("high_hz")})
    return apply_overrides(cfg, ov)


def _width(c: dict | None) -> float:
    return math.inf if c is None else float((c.get("high_hz") or 1e9) - (c.get("low_hz") or 0))


def run(cfg: dict, force: bool = False) -> None:
    scfg = cfg["preprocess"]["bandpass"]["search"]
    cands = scfg["candidates"]
    metric, level = scfg.get("metric", "macro_f1"), scfg.get("level", "segment")
    sr = int(cfg["preprocess"]["sample_rate"])
    eval_cfg = apply_overrides(cfg, {"model.mode": scfg.get("eval_model", "xgboost")})

    rows = []
    for cand in cands:
        label = "none" if cand is None else f"{cand.get('low_hz')}-{cand.get('high_hz')}"
        if cand and cand.get("high_hz") and cand["high_hz"] >= sr / 2:
            log.warning("Kandidat %s: high_hz >= Nyquist (%s Hz) pada sample_rate=%s -> batas atas akan diabaikan", label, sr / 2, sr)
        log.info("=== Kandidat band-pass: %s ===", label)
        c = _cand_cfg(eval_cfg, cand)
        preprocess.run(c, search=True, force=force)
        build_features.run(c, search=True, force=force)
        ds = load_dataset(c, search=True)
        res = run_cv(c, ds, metric, level, verbose=False)
        log.info("  %s: %s = %.4f ± %.4f", label, metric, res["mean"], res["std"])
        rows.append({"candidate": label, "low_hz": None if cand is None else cand.get("low_hz"),
                     "high_hz": None if cand is None else cand.get("high_hz"), "enabled": cand is not None,
                     "mean": res["mean"], "std": res["std"], "scores": res["scores"], "width": _width(cand)})

    best = max(rows, key=lambda r: r["mean"])
    tol = float(scfg.get("tolerance", 0.0))
    near = [r for r in rows if r["mean"] >= best["mean"] - tol]
    chosen = max(near, key=lambda r: (r["width"], r["mean"]))  # selisih kecil -> rentang paling lebar (konservatif)

    out = best_bandpass_file(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in r.items() if k != "scores"} for r in rows]).to_csv(out.parent / "bandpass_search.csv", index=False)
    out.write_text(json.dumps({
        "enabled": chosen["enabled"], "low_hz": chosen["low_hz"], "high_hz": chosen["high_hz"],
        "candidate": chosen["candidate"], "metric": metric, "level": level, "cv_mean": chosen["mean"],
        "cv_std": chosen["std"], "all": [{k: v for k, v in r.items() if k != "width"} for r in rows],
    }, indent=2), encoding="utf-8")
    log.info("Skor tertinggi: %s (%.4f) | Terpilih: %s (%.4f) | disimpan: %s", best["candidate"], best["mean"], chosen["candidate"], chosen["mean"], out)
    log.info("Selanjutnya jalankan --stage preprocess,augment,extract memakai band-pass terpilih.")
