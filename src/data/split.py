from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ..utils.config import path_from
from ..utils.logging import get_logger

log = get_logger("split")


def run(cfg: dict, force: bool = False) -> None:
    scfg = cfg["split"]
    seed = int(cfg["seed"])
    man_path = path_from(cfg, "manifest")
    if not man_path.exists():
        raise FileNotFoundError(f"Manifest tidak ada: {man_path}. Jalankan stage `manifest` dulu.")
    df = pd.read_csv(man_path)

    gcol = scfg.get("group_by", "recording_id")
    if gcol not in df.columns:
        raise ValueError(f"split.group_by='{gcol}' tetapi kolom itu tidak ada di manifest. Kolom tersedia: {list(df.columns)}")
    df["group"] = df[gcol].fillna(df["recording_id"]).astype(str)

    # buang spesies dengan grup terlalu sedikit
    n_groups = df.groupby("species")["group"].nunique()
    min_g = int(scfg.get("min_groups_per_species", 6))
    drop = n_groups[n_groups < min_g].index.tolist()
    if drop:
        log.warning("Spesies DIBUANG karena grup < %d: %s", min_g, ", ".join(f"{s}({n_groups[s]})" for s in drop))
        df = df[~df["species"].isin(drop)].reset_index(drop=True)
    if df["species"].nunique() < 2:
        raise RuntimeError("Kurang dari 2 spesies tersisa setelah filter. Tambah data atau turunkan split.min_groups_per_species.")

    # --- train / test (di level group) ---
    n_test_splits = max(2, int(round(1.0 / float(scfg.get("test_size", 0.2)))))
    sgkf = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=seed)
    tr_idx, te_idx = next(sgkf.split(df, df["species"], df["group"]))
    df["subset"] = "train"
    df.loc[df.index[te_idx], "subset"] = "test"
    df["fold"] = -1

    # --- fold CV di dalam train ---
    train = df[df["subset"] == "train"]
    n_folds = int(scfg.get("n_folds", 5))
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (_, val_idx) in enumerate(cv.split(train, train["species"], train["group"])):
        df.loc[train.index[val_idx], "fold"] = f

    # --- pemeriksaan ---
    g_tr = set(df.loc[df.subset == "train", "group"])
    g_te = set(df.loc[df.subset == "test", "group"])
    overlap = g_tr & g_te
    if overlap:
        raise RuntimeError(f"Group bocor antara train dan test: {sorted(overlap)[:5]}")
    missing_test = sorted(set(df.species) - set(df.loc[df.subset == "test", "species"]))
    if missing_test:
        log.warning("Spesies tanpa data test: %s (tambah data atau perbesar test_size)", missing_test)

    tab = df.pivot_table(index="species", columns="subset", values="file_path", aggfunc="count", fill_value=0)
    log.info("Jumlah file per spesies dan subset:\n%s", tab.to_string())
    log.info("Group (%s): train=%d, test=%d, tanpa overlap.", gcol, len(g_tr), len(g_te))

    out = path_from(cfg, "split")
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["file_path", "species", "recording_id", "group", "subset", "fold"]
    cols += [c for c in df.columns if c not in cols]
    df[cols].to_csv(out, index=False)
    log.info("Split ditulis: %s", out)
