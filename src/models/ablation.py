from __future__ import annotations

import json

import pandas as pd

from ..utils.config import apply_overrides, path_from
from ..utils.logging import get_logger
from .cv import run_cv
from .dataset import load_dataset
from .params import apply_tuned

log = get_logger("ablation")


def run(cfg: dict) -> None:
    # Setup device (CUDA/CPU)
    from ..utils.device import setup_device
    setup_device(cfg)
    
    acfg = cfg["ablation"]
    metric, level = acfg.get("metric", "macro_f1"), acfg.get("level", "segment")
    ds = load_dataset(cfg)
    out_dir = path_from(cfg, "experiments_dir") / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, results = [], {}
    for v in acfg["variants"]:
        c = apply_overrides(cfg, v.get("overrides"))
        c["model"]["mode"] = v["mode"]
        c = apply_tuned(c)
        log.info("Varian '%s' (mode=%s)", v["name"], v["mode"])
        res = run_cv(c, ds, metric, level, verbose=False)
        log.info("  -> %s = %.4f ± %.4f", metric, res["mean"], res["std"])
        results[v["name"]] = res
        row = {"variant": v["name"], "mode": v["mode"], f"{metric}_mean": res["mean"], f"{metric}_std": res["std"],
               "final_candidate": bool(v.get("final_candidate", False)), "seconds": res["seconds"]}
        row.update({f"fold{i}": s for i, s in enumerate(res["scores"])})
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "ablation_results.csv", index=False)
    log.info("Hasil ablation:\n%s", table[["variant", f"{metric}_mean", f"{metric}_std"]].to_string(index=False))

    cands = [v for v in acfg["variants"] if v.get("final_candidate")] or list(acfg["variants"])
    best = max(cands, key=lambda v: results[v["name"]]["mean"])
    thr = results[best["name"]]["mean"] - float(acfg.get("tolerance_std", 1.0)) * results[best["name"]]["std"]
    chosen = next(v for v in cands if results[v["name"]]["mean"] >= thr)  # paling sederhana yang masih setara
    (out_dir / "ablation_best.json").write_text(json.dumps({
        "best_variant": chosen["name"], "top_scoring_variant": best["name"], "metric": metric, "level": level,
        "threshold": thr, "scores": {k: {"mean": r["mean"], "std": r["std"]} for k, r in results.items()},
    }, indent=2), encoding="utf-8")
    log.info("Skor tertinggi: %s | Varian terpilih (paling sederhana yang setara): %s", best["name"], chosen["name"])
    log.info("Untuk memakainya: set train.variant: auto (atau nama varian) di config lalu --stage train")
