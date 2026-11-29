from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data.preprocess import signal_to_segments
from .evaluate import find_run
from .features.extractors import extract_features
from .utils.audio_io import load_audio
from .utils.logging import get_logger

log = get_logger("predict")


def run(cfg: dict, inputs: list[str], run: str | None = None, topn: int = 3) -> pd.DataFrame:
    # Setup device (CUDA/CPU) untuk prediksi
    from .utils.device import setup_device
    setup_device(cfg)
    
    bundle = joblib.load(find_run(cfg, run) / "model.joblib")
    mcfg, model, classes = bundle["config"], bundle["model"], bundle["classes"]
    files: list[Path] = []
    for i in inputs:
        p = Path(i)
        files += sorted(p.rglob("*.wav")) if p.is_dir() else [p]
    rows = []
    for f in files:
        y, sr0 = load_audio(f, mono=bool(mcfg["preprocess"].get("mono", True)))
        segs, sr = signal_to_segments(y, sr0, mcfg["preprocess"], bundle["bandpass"])
        if not segs:
            log.warning("%s: tidak ada segmen bersuara", f)
            continue
        X = np.vstack([extract_features(s, sr, mcfg["features"])[1] for _, s in segs])
        proba = model.predict_proba(np.nan_to_num(X)).mean(axis=0)
        order = np.argsort(-proba)[:topn]
        row = {"file": str(f), "n_segments": len(segs)}
        for r, j in enumerate(order, 1):
            row[f"top{r}"], row[f"top{r}_prob"] = classes[j], round(float(proba[j]), 4)
        rows.append(row)
        log.info("%s -> %s (%.2f)", f.name, row["top1"], row["top1_prob"])
    return pd.DataFrame(rows)
