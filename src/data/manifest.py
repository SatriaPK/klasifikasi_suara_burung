from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import soundfile as sf

from ..utils.config import abs_path, path_from, rel_path
from ..utils.logging import get_logger

log = get_logger("manifest")


def _recording_id(stem: str, regex: str | None) -> str:
    if not regex:
        return stem
    m = re.match(regex, stem)
    if not m or not m.groups():
        log.warning("recording_id_regex tidak cocok untuk '%s'; memakai nama file apa adanya", stem)
        return stem
    return m.group(1)


def build_manifest(cfg: dict) -> pd.DataFrame:
    mcfg = cfg.get("manifest", {})
    raw = path_from(cfg, "raw_dir")
    if not raw.exists():
        raise FileNotFoundError(
            f"Folder data mentah tidak ditemukan: {raw}\n"
            "Susun data sebagai data/raw/<nama_spesies>/*.wav (lihat README)."
        )
    exts = {e.lower() for e in mcfg.get("extensions", [".wav"])}
    # file yang dikecualikan (mis. duplikat lintas spesies), format "<spesies>/<nama_file>"
    exclude = {str(e).replace("\\", "/") for e in (mcfg.get("exclude_files") or [])}
    rows, skipped = [], []
    for sp_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
        for f in sorted(sp_dir.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in exts:
                continue
            if f"{sp_dir.name}/{f.name}" in exclude:
                skipped.append(f"{sp_dir.name}/{f.name}")
                continue
            try:
                info = sf.info(str(f))
            except Exception as e:  # file korup
                log.warning("Lewati file tidak terbaca: %s (%s)", f, e)
                continue
            rows.append({
                "file_path": rel_path(cfg, f),
                "species": sp_dir.name,
                "recording_id": _recording_id(f.stem, mcfg.get("recording_id_regex")),
                "duration_s": round(info.duration, 3),
                "samplerate": info.samplerate,
                "file_name": f.name,
            })
    if skipped:
        log.info("%d file dikecualikan lewat manifest.exclude_files: %s", len(skipped), ", ".join(skipped))
    missing = exclude - set(skipped)
    if missing:
        log.warning("exclude_files tidak ditemukan di data: %s", ", ".join(sorted(missing)))
    if not rows:
        raise RuntimeError(f"Tidak ada file audio ({sorted(exts)}) di {raw}")
    df = pd.DataFrame(rows)

    meta_path = mcfg.get("metadata_csv")
    if meta_path:
        mp = abs_path(cfg, meta_path)
        if mp.exists():
            meta = pd.read_csv(mp)
            if "file_name" not in meta.columns:
                raise ValueError(f"{mp} harus punya kolom 'file_name'")
            extra = [c for c in meta.columns if c not in df.columns or c == "file_name"]
            df = df.merge(meta[extra].drop_duplicates("file_name"), on="file_name", how="left")
        else:
            log.warning("metadata_csv tidak ditemukan: %s (diabaikan)", mp)
    return df.drop(columns=["file_name"])


def summarize(df: pd.DataFrame, min_rec: int) -> None:
    s = df.groupby("species").agg(
        files=("file_path", "count"),
        recordings=("recording_id", "nunique"),
        total_min=("duration_s", lambda x: round(x.sum() / 60, 2)),
    )
    log.info("Ringkasan data (%d spesies, %d file):\n%s", len(s), len(df), s.to_string())
    small = s[s["recordings"] < min_rec]
    if len(small):
        log.warning("Spesies dengan < %d rekaman: %s", min_rec, ", ".join(small.index))
    if s["recordings"].max() > 5 * max(s["recordings"].min(), 1):
        log.warning("Ketimpangan kelas besar (maks/min > 5x). Pertimbangkan class_weight dan laporkan macro-F1.")
    short = df[df["duration_s"] < 1.0]
    if len(short):
        log.warning("%d file berdurasi < 1 detik (kemungkinan terbuang saat segmentasi)", len(short))


def run(cfg: dict, force: bool = False) -> Path:
    out = path_from(cfg, "manifest")
    if out.exists() and not force:
        log.info("Manifest sudah ada, dipakai apa adanya: %s (gunakan --force untuk membuat ulang)", out)
        return out
    df = build_manifest(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("Manifest ditulis: %s", out)
    summarize(df, int(cfg.get("manifest", {}).get("min_recordings_per_species", 5)))
    return out
