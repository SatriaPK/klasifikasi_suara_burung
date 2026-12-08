from __future__ import annotations

import re
import shutil
import warnings

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..utils.audio_io import load_audio, resample, save_audio
from ..utils.cache import is_fresh, write_stamp
from ..utils.config import abs_path, config_hash, file_md5, path_from, rel_path
from ..utils.dsp import bandpass
from ..utils.logging import get_logger
from ..utils.paths import processed_dir, resolve_bandpass

log = get_logger("preprocess")


# Fungsi mengurangi noise pada sinyal audio menggunakan algoritma noisereduce.
def reduce_noise(y: np.ndarray, sr: int, p: dict) -> np.ndarray:
    try:
        import noisereduce as nr
    except ImportError:  # pragma: no cover
        warnings.warn("noisereduce tidak terpasang; reduksi noise dilewati")
        return y
    out = nr.reduce_noise(y=y, sr=sr, stationary=bool(p.get("stationary", True)),
                          prop_decrease=float(p.get("prop_decrease", 0.8)))
    return np.asarray(out, dtype=np.float32)


# Fungsi menghapus bagian diam dari sinyal audio.
def remove_silence(y: np.ndarray, sr: int, top_db: float) -> np.ndarray:
    if len(y) < 2048:
        return y
    intervals = librosa.effects.split(y, top_db=top_db, frame_length=2048, hop_length=512)
    if len(intervals) == 0:
        return y[:0]
    return np.concatenate([y[s:e] for s, e in intervals]).astype(np.float32)


# Fungsi memperpanjang sinyal pendek menjadi L sampel.
# "zero": tambah nol di akhir. "repeat": ulangi sinyal dari awal (Xie dkk., 2019).
def pad_to(y: np.ndarray, L: int, mode: str = "zero") -> np.ndarray:
    if len(y) >= L or len(y) == 0:
        return y
    if mode == "repeat":
        return np.resize(y, L).astype(np.float32)
    return np.pad(y, (0, L - len(y)))


# Fungsi membagi sinyal audio menjadi segmen-segmen dengan panjang tetap dan tumpang tindih tertentu.
# length_s null/0 = tanpa segmentasi: seluruh rekaman menjadi satu sampel (Suwita dkk., 2026).
def segment_audio(y: np.ndarray, sr: int, length_s: float | None, overlap: float, min_last_ratio: float,
                  pad_mode: str = "zero") -> list[tuple[float, np.ndarray]]:
    if not length_s:
        return [(0.0, y)]
    L = int(round(length_s * sr))
    hop = max(1, int(round(L * (1.0 - overlap))))
    n = len(y)
    if n < L:
        if n >= min_last_ratio * L:
            return [(0.0, pad_to(y, L, pad_mode))]
        return []
    starts = list(range(0, n - L + 1, hop))
    segs = [(s / sr, y[s:s + L]) for s in starts]
    leftover = n - (starts[-1] + L)
    if leftover >= 0.25 * L:  # ekor cukup panjang -> window terakhir diselaraskan ke akhir sinyal
        segs.append(((n - L) / sr, y[n - L:n]))
    return segs


# Fungsi menormalkan sinyal audio ke puncak atau RMS tertentu.
def normalize(y: np.ndarray, method: str = "peak", target_rms: float = 0.1) -> np.ndarray:
    if method == "rms":
        rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
        return np.clip(y * (target_rms / rms), -1.0, 1.0).astype(np.float32)
    peak = float(np.max(np.abs(y))) + 1e-9
    return (y / peak).astype(np.float32)



# Pipeline satu sinyal (dipakai juga oleh predict.py)
def signal_to_segments(y: np.ndarray, sr0: int, pre: dict, bp: dict) -> tuple[list[tuple[float, np.ndarray]], int]:
    sr = int(pre["sample_rate"])
    y = resample(y, sr0, sr)
    if bp["enabled"]:
        y = bandpass(y, sr, bp.get("low_hz"), bp.get("high_hz"), bp.get("order", 4))
    nr_cfg = pre.get("noise_reduction", {})
    if nr_cfg.get("enabled"):
        y = reduce_noise(y, sr, nr_cfg)
    sil = pre.get("silence_removal", {})
    if sil.get("enabled"):
        y = remove_silence(y, sr, float(sil.get("top_db", 30)))
    if len(y) == 0:
        return [], sr
    # buang rekaman yang setelah trim hening lebih pendek dari batas (Suwita dkk.: < 0,5 detik)
    if len(y) < float(pre.get("min_duration_s", 0.0)) * sr:
        return [], sr

    sg = pre["segment"]
    pad_mode = sg.get("pad_mode", "zero")
    length_s = sg.get("length_s")
    segs = segment_audio(y, sr, float(length_s) if length_s else None, float(sg.get("overlap", 0.0)),
                         float(sg.get("min_last_ratio", 0.5)), pad_mode)
    # durasi minimum per sampel; sinyal pendek diperpanjang (Xie dkk.: diulang hingga 2 detik)
    min_len = int(round(float(sg.get("min_length_s") or 0.0) * sr))
    if min_len:
        segs = [(t, pad_to(s, min_len, pad_mode)) for t, s in segs]
    file_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    ratio = float(sg.get("min_energy_ratio", 0.0))
    segs = [(t, s) for t, s in segs if float(np.sqrt(np.mean(s ** 2))) >= ratio * file_rms]

    nm = pre.get("normalize", {})
    if nm.get("enabled"):
        segs = [(t, normalize(s, nm.get("method", "peak"), float(nm.get("target_rms", 0.1)))) for t, s in segs]
    return segs, sr


def _safe(s: str) -> str:
    return re.sub(r"[^\w\-.]", "_", str(s))


def _process_one(row: dict, pre: dict, bp: dict, out_dir: str, root: str) -> tuple[list[dict], str | None]:
    from pathlib import Path
    try:
        src = Path(row["file_path"])
        src = src if src.is_absolute() else Path(root) / src
        y, sr0 = load_audio(src, mono=bool(pre.get("mono", True)))
        segs, sr = signal_to_segments(y, sr0, pre, bp)
        recs = []
        for i, (t, seg) in enumerate(segs):
            name = f"{_safe(row['recording_id'])}__seg{i:03d}.wav"
            dst = Path(out_dir) / _safe(row["species"]) / name
            save_audio(dst, seg, sr)
            try:
                rel = dst.resolve().relative_to(Path(root).resolve()).as_posix()
            except ValueError:
                rel = str(dst)
            recs.append({
                "seg_path": rel, "species": row["species"], "recording_id": row["recording_id"],
                "group": row["group"], "subset": row["subset"], "fold": int(row["fold"]),
                "is_aug": False, "start_s": round(float(t), 3), "source_file": row["file_path"],
            })
        return recs, None
    except Exception as e:  # satu file bermasalah tidak boleh menghentikan semuanya
        return [], f"{row.get('file_path')}: {e!r}"


def preprocess_hash(cfg: dict, search: bool) -> str:
    pre = {k: v for k, v in cfg["preprocess"].items() if k != "bandpass"}
    return config_hash({
        "pre": pre, "bandpass": resolve_bandpass(cfg), "split_md5": file_md5(path_from(cfg, "split")),
        "search": search,
    })


def run(cfg: dict, search: bool = False, force: bool = False) -> None:
    split_path = path_from(cfg, "split")
    if not split_path.exists():
        raise FileNotFoundError(f"{split_path} tidak ada. Jalankan stage `split` dulu.")
    out = processed_dir(cfg, search)
    h = preprocess_hash(cfg, search)
    if not force and is_fresh(out, h, ["segments.csv"]):
        log.info("Preprocessing dilewati (cache valid): %s", out)
        return

    df = pd.read_csv(split_path)
    if search:  # pencarian band-pass hanya menyentuh data train
        df = df[df["subset"] == "train"]
    bp = resolve_bandpass(cfg)
    log.info("Preprocessing %d file -> %s | band-pass: %s", len(df), out,
             f"{bp['low_hz']}-{bp['high_hz']} Hz" if bp["enabled"] else "nonaktif")

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    pre = cfg["preprocess"]
    rows = df.to_dict("records")
    results = Parallel(n_jobs=int(cfg.get("n_jobs", -1)))(
        delayed(_process_one)(r, pre, bp, str(out), cfg["_root"]) for r in rows
    )
    records, errors = [], []
    for recs, err in results:
        records += recs
        if err:
            errors.append(err)
    for e in errors[:10]:
        log.warning("Gagal diproses: %s", e)
    if not records:
        raise RuntimeError("Tidak ada segmen yang dihasilkan. Periksa data dan pengaturan preprocess.")

    seg = pd.DataFrame(records)
    seg.to_csv(out / "segments.csv", index=False)
    write_stamp(out, h, n_segments=len(seg))
    tab = seg.pivot_table(index="species", columns="subset", values="seg_path", aggfunc="count", fill_value=0)
    log.info("Segmen per spesies/subset:\n%s", tab.to_string())
    if errors:
        log.warning("%d file gagal diproses (lihat peringatan di atas)", len(errors))
