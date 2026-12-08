#!/usr/bin/env python
"""Entry point pipeline klasifikasi suara burung (KNN, XGBoost, SVM, late fusion).

Contoh:
  python run_pipeline.py --stage all
  python run_pipeline.py --stage preprocess,augment,extract
  python run_pipeline.py --stage train --set model.mode=knn
  python run_pipeline.py --stage predict --input rekaman_baru.wav
  python run_pipeline.py --config config/config_10sp_B.yaml --stage manifest,split,preprocess,augment,extract,repeated_eval
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

log = get_logger("pipeline")

STAGES = ["manifest", "split", "tune_preprocess", "preprocess", "augment", "extract", "tune", "ablation", "train", "evaluate", "repeated_eval", "predict"]


def _stage_fn(name: str, cfg: dict, args) -> None:
    if name == "manifest":
        from src.data import manifest
        manifest.run(cfg, force=args.force)
    elif name == "split":
        from src.data import split
        split.run(cfg, force=args.force)
    elif name == "tune_preprocess":
        from src.data import tune_preprocess
        if not cfg["preprocess"]["bandpass"].get("search", {}).get("enabled"):
            log.info("tune_preprocess dilewati (preprocess.bandpass.search.enabled: false)")
            return
        tune_preprocess.run(cfg, force=args.force)
    elif name == "preprocess":
        from src.data import preprocess
        preprocess.run(cfg, force=args.force)
    elif name == "augment":
        from src.data import augment
        augment.run(cfg, force=args.force)
    elif name == "extract":
        from src.features import build_features
        build_features.run(cfg, force=args.force)
    elif name == "tune":
        from src.models import tune
        tune.run(cfg)
    elif name == "ablation":
        from src.models import ablation
        ablation.run(cfg)
    elif name == "train":
        from src.models import train
        train.run(cfg)
    elif name == "repeated_eval":
        from src.models import repeated_eval
        repeated_eval.run(cfg, force=args.force)
    elif name == "evaluate":
        import src.evaluate as ev
        ev.run(cfg, run=args.run)
    elif name == "predict":
        from src import predict
        if not args.input:
            raise SystemExit("--stage predict membutuhkan --input <file.wav|folder>")
        df = predict.run(cfg, args.input, run=args.run)
        print(df.to_string(index=False))
    else:
        raise SystemExit(f"Stage tidak dikenal: {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/config.yaml", help="path config YAML")
    ap.add_argument("--stage", default="all", help=f"satu atau beberapa (pisah koma) dari: all,{','.join(STAGES)}")
    ap.add_argument("--set", action="append", default=[], metavar="KUNCI=NILAI", help="timpa config, mis. --set model.mode=knn")
    ap.add_argument("--force", action="store_true", help="abaikan cache dan hitung ulang")
    ap.add_argument("--run", default=None, help="nama folder run di experiments/ (default: terbaru), untuk evaluate/predict")
    ap.add_argument("--input", nargs="+", default=None, help="file/folder .wav untuk --stage predict")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    set_seed(int(cfg["seed"]))
    stages = [s.strip() for s in args.stage.split(",") if s.strip()]
    if "all" in stages:
        stages = ["manifest", "split", "tune_preprocess", "preprocess", "augment", "extract"]
        if cfg.get("tuning", {}).get("enabled"):
            stages.append("tune")
        if cfg.get("ablation", {}).get("enabled"):
            stages.append("ablation")
        stages += ["train", "evaluate"]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise SystemExit(f"Stage tidak dikenal: {bad}. Pilihan: all,{','.join(STAGES)}")

    log.info("Config: %s | stage: %s", cfg["_config_path"], " -> ".join(stages))
    for s in stages:
        t0 = time.time()
        log.info("######## STAGE: %s ########", s)
        _stage_fn(s, cfg, args)
        log.info("######## %s selesai (%.1f detik) ########", s, time.time() - t0)


if __name__ == "__main__":
    main()
