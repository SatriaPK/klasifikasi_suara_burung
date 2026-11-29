from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..utils.audio_io import load_audio
from ..utils.cache import is_fresh, read_stamp, write_stamp
from ..utils.config import config_hash
from ..utils.logging import get_logger
from ..utils.paths import features_dir, processed_dir
from .extractors import extract_features

log = get_logger("features")


def _one(path: str, fcfg: dict) -> np.ndarray:
    y, sr = load_audio(path, mono=True)
    _, vec = extract_features(y, sr, fcfg)
    return vec


def run(cfg: dict, search: bool = False, force: bool = False) -> None:
    pdir = processed_dir(cfg, search)
    fdir = features_dir(cfg, search)
    seg_csv = pdir / "segments.csv"
    if not seg_csv.exists():
        raise FileNotFoundError(f"{seg_csv} tidak ada. Jalankan stage `preprocess` dulu.")

    seg = pd.read_csv(seg_csv)
    aug_csv = pdir / "segments_aug.csv"
    use_aug = (not search) and bool(cfg.get("augmentation", {}).get("enabled")) and aug_csv.exists()
    if (not search) and cfg.get("augmentation", {}).get("enabled") and not aug_csv.exists():
        log.warning("augmentation.enabled=true tetapi segments_aug.csv belum ada -> fitur dibuat tanpa augmentasi. Jalankan stage `augment`.")
    if use_aug:
        aug = pd.read_csv(aug_csv)
        seg = pd.concat([seg, aug], ignore_index=True)
    if "aug_of" not in seg.columns:
        seg["aug_of"] = ""
    if "aug_methods" not in seg.columns:
        seg["aug_methods"] = ""

    h = config_hash({
        "features": cfg["features"], "sr": cfg["preprocess"]["sample_rate"],
        "pre_hash": read_stamp(pdir).get("hash"),
        "aug_hash": read_stamp(pdir / "aug").get("hash") if use_aug else None,
    })
    if not force and is_fresh(fdir, h, ["features.parquet", "feature_names.json"]):
        log.info("Ekstraksi fitur dilewati (cache valid): %s", fdir)
        return

    root = Path(cfg["_root"])
    paths = [str(root / p) if not Path(p).is_absolute() else p for p in seg["seg_path"]]
    log.info("Ekstraksi fitur dari %d segmen (%d augmentasi) -> %s", len(seg), int(seg["is_aug"].sum()), fdir)
    vecs = Parallel(n_jobs=int(cfg.get("n_jobs", -1)))(delayed(_one)(p, cfg["features"]) for p in paths)
    X = np.vstack(vecs).astype(np.float32)

    from .extractors import feature_names
    names = feature_names(cfg["features"], int(cfg["preprocess"]["sample_rate"]))
    if len(names) != X.shape[1]:
        raise RuntimeError(f"Jumlah nama fitur ({len(names)}) != dimensi fitur ({X.shape[1]})")

    fdir.mkdir(parents=True, exist_ok=True)
    meta = seg[["seg_path", "species", "recording_id", "group", "subset", "fold", "is_aug", "aug_of", "aug_methods"]].reset_index(drop=True)
    feats = pd.DataFrame(X, columns=names)
    pd.concat([meta, feats], axis=1).to_parquet(fdir / "features.parquet", index=False)
    (fdir / "feature_names.json").write_text(json.dumps(names), encoding="utf-8")
    write_stamp(fdir, h, n_rows=len(meta), n_features=len(names))
    log.info("Fitur tersimpan: %d baris x %d fitur", X.shape[0], X.shape[1])
