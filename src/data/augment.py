from __future__ import annotations

import warnings
import zlib
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import fftconvolve

from ..utils.audio_io import load_audio, resample, save_audio
from ..utils.cache import is_fresh, read_stamp, write_stamp
from ..utils.config import abs_path, config_hash, path_from
from ..utils.dsp import bandpass, bandstop
from ..utils.logging import get_logger
from ..utils.paths import processed_dir

log = get_logger("augment")

AUGMENTATIONS: dict[str, Callable] = {}


def register(name: str):
    def deco(fn):
        AUGMENTATIONS[name] = fn
        return fn
    return deco


def _uniform(rng, rng_range):
    lo, hi = rng_range
    return float(rng.uniform(lo, hi))


# Fungsi menambahkan noise Gaussian ke sinyal audio.
@register("gaussian_noise")
def gaussian_noise(y, sr, rng, snr_db=(10, 30), **_):
    snr = _uniform(rng, snr_db)
    p_sig = float(np.mean(y ** 2)) + 1e-12
    p_noise = p_sig / (10 ** (snr / 10))
    return y + rng.normal(0.0, np.sqrt(p_noise), size=y.shape).astype(np.float32)


# Fungsi menambahkan noise latar belakang dari file audio eksternal.
@register("background_noise")
def background_noise(y, sr, rng, snr_db=(5, 20), noise_files=(), **_):
    if not noise_files:
        return y
    f = noise_files[int(rng.integers(len(noise_files)))]
    n, sr_n = load_audio(f, mono=True)
    n = resample(n, sr_n, sr)
    if len(n) < len(y):
        n = np.tile(n, int(np.ceil(len(y) / max(len(n), 1))))
    start = int(rng.integers(0, len(n) - len(y) + 1))
    n = n[start:start + len(y)]
    snr = _uniform(rng, snr_db)
    p_sig = float(np.mean(y ** 2)) + 1e-12
    p_n = float(np.mean(n ** 2)) + 1e-12
    scale = np.sqrt(p_sig / (10 ** (snr / 10)) / p_n)
    return y + (n * scale).astype(np.float32)


# Fungsi menggeser sinyal audio secara temporal.
@register("time_shift")
def time_shift(y, sr, rng, max_shift_s=0.5, **_):
    shift = int(rng.uniform(-max_shift_s, max_shift_s) * sr)
    if shift == 0 or abs(shift) >= len(y):
        return y
    out = np.zeros_like(y)
    if shift > 0:
        out[shift:] = y[:-shift]
    else:
        out[:shift] = y[-shift:]
    return out


# Fungsi mengubah nada sinyal audio.
@register("pitch_shift")
def pitch_shift(y, sr, rng, semitones=(-1.0, 1.0), **_):
    with warnings.catch_warnings():  # peringatan numba internal librosa (phase vocoder)
        warnings.simplefilter("ignore", RuntimeWarning)
        out = librosa.effects.pitch_shift(y, sr=sr, n_steps=_uniform(rng, semitones))
    return out.astype(np.float32)


# Fungsi mengubah kecepatan sinyal audio.
@register("time_stretch")
def time_stretch(y, sr, rng, rate=(0.9, 1.1), **_):
    with warnings.catch_warnings():  # peringatan numba internal librosa (tidak memengaruhi hasil)
        warnings.simplefilter("ignore", RuntimeWarning)
        out = librosa.effects.time_stretch(y, rate=_uniform(rng, rate))
    return librosa.util.fix_length(out, size=len(y)).astype(np.float32)


# Fungsi mengubah gain sinyal audio.
@register("gain")
def gain(y, sr, rng, db=(-6, 6), **_):
    return (y * 10 ** (_uniform(rng, db) / 20)).astype(np.float32)


# Fungsi menerapkan filter bandpass acak pada sinyal audio.
@register("random_bandpass")
def random_bandpass(y, sr, rng, low_hz=(200, 1000), high_hz=(6000, 10000), **_):
    lo, hi = _uniform(rng, low_hz), _uniform(rng, high_hz)
    return bandpass(y, sr, lo, hi)


# Fungsi menerapkan filter bandstop acak pada sinyal audio.
@register("reverb")
def reverb(y, sr, rng, rt60_s=(0.1, 0.6), wet=(0.2, 0.5), **_):
    rt60 = _uniform(rng, rt60_s)
    n = max(int(rt60 * sr), 8)
    t = np.arange(n) / sr
    ir = rng.normal(size=n) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
    w = _uniform(rng, wet)
    wet_sig = fftconvolve(y, ir)[: len(y)]
    return ((1 - w) * y + w * wet_sig).astype(np.float32)


# Fungsi menerapkan masking waktu pada sinyal audio.
@register("time_masking")
def time_masking(y, sr, rng, n_masks=1, max_mask_s=0.3, **_):
    y = y.copy()
    for _i in range(int(n_masks)):
        w = int(rng.uniform(0, max_mask_s) * sr)
        if w <= 0 or w >= len(y):
            continue
        s = int(rng.integers(0, len(y) - w))
        y[s:s + w] = 0.0
    return y


# Fungsi menerapkan masking frekuensi pada sinyal audio.
@register("freq_masking")
def freq_masking(y, sr, rng, center_hz=(500, 9000), width_hz=(100, 800), **_):
    c, w = _uniform(rng, center_hz), _uniform(rng, width_hz)
    return bandstop(y, sr, c - w / 2, c + w / 2)


# ----------------------------------------------------------------------------
def _augment_one(row: dict, k: int, methods: list[tuple[str, dict]], seed: int, out_dir: str, root: str,
                 only: str | None = None) -> dict | None:
    root_p = Path(root)
    src = Path(row["seg_path"])
    src = src if src.is_absolute() else root_p / src
    y, sr = load_audio(src, mono=True)
    rng = np.random.default_rng([seed, zlib.crc32(row["seg_path"].encode()), k])

    applied = []
    if only is not None:  # strategi per_method: salinan ke-k = tepat satu metode (Suwita dkk., 2026)
        params = dict(methods)[only]
        y = AUGMENTATIONS[only](y, sr, rng, **{kk: v for kk, v in params.items() if kk not in ("enabled", "p")})
        applied.append(only)
    for name, params in ([] if only is not None else methods):
        p = float(params.get("p", 1.0))
        if rng.random() < p:
            y = AUGMENTATIONS[name](y, sr, rng, **{kk: v for kk, v in params.items() if kk not in ("enabled", "p")})
            applied.append(name)
    if not applied:  # pastikan tiap salinan benar-benar berbeda dari aslinya
        name, params = methods[int(rng.integers(len(methods)))]
        y = AUGMENTATIONS[name](y, sr, rng, **{kk: v for kk, v in params.items() if kk not in ("enabled", "p")})
        applied.append(name)

    y = np.nan_to_num(y).astype(np.float32)
    peak = float(np.max(np.abs(y)))
    if peak > 1.0:
        y = y / peak

    stem = Path(row["seg_path"]).stem
    dst = Path(out_dir) / Path(row["seg_path"]).parent.name / f"{stem}__aug{k}.wav"
    save_audio(dst, y, sr)
    try:
        rel = dst.resolve().relative_to(root_p.resolve()).as_posix()
    except ValueError:
        rel = str(dst)
    return {
        "seg_path": rel, "species": row["species"], "recording_id": row["recording_id"],
        "group": row["group"], "subset": row["subset"], "fold": int(row["fold"]), "is_aug": True,
        "start_s": row["start_s"], "source_file": row["source_file"],
        "aug_of": row["seg_path"], "aug_methods": "|".join(applied),
    }


def run(cfg: dict, force: bool = False) -> None:
    acfg = cfg.get("augmentation", {})
    if not acfg.get("enabled"):
        log.info("Augmentasi dinonaktifkan (augmentation.enabled: false) -> dilewati")
        return
    pdir = processed_dir(cfg)
    seg_path = pdir / "segments.csv"
    if not seg_path.exists():
        raise FileNotFoundError(f"{seg_path} tidak ada. Jalankan stage `preprocess` dulu.")

    methods: list[tuple[str, dict]] = []
    for name, params in (acfg.get("methods") or {}).items():
        if not params or not params.get("enabled", False):
            continue
        if name not in AUGMENTATIONS:
            raise ValueError(f"Augmentasi '{name}' tidak dikenal. Tersedia: {sorted(AUGMENTATIONS)}")
        params = dict(params)
        if name == "background_noise":
            nd = abs_path(cfg, params.get("noise_dir", "data/noise"))
            files = sorted(str(p) for p in nd.rglob("*.wav")) if nd.exists() else []
            if not files:
                log.warning("background_noise aktif tapi tidak ada .wav di %s -> metode dilewati", nd)
                continue
            params["noise_files"] = files
        methods.append((name, params))
    if not methods:
        log.warning("Tidak ada metode augmentasi yang aktif -> dilewati")
        return

    strategy = acfg.get("strategy", "random")  # random | per_method
    if strategy not in ("random", "per_method"):
        raise ValueError("augmentation.strategy harus random | per_method")
    copies = len(methods) if strategy == "per_method" else int(acfg.get("copies_per_segment", 1))
    pre_hash = read_stamp(pdir).get("hash")
    h = config_hash({"aug": {k: v for k, v in acfg.items()}, "pre_hash": pre_hash, "seed": cfg["seed"]})
    out = pdir / "aug"
    if not force and is_fresh(pdir / "aug", h, ["../segments_aug.csv"]):
        log.info("Augmentasi dilewati (cache valid)")
        return

    seg = pd.read_csv(seg_path)
    # subsets: [train] (default) atau [train, test]. Untuk evaluasi berulang (repeated_eval) semua segmen
    # diaugmentasi sekali; salinan augmentasi baris test TIDAK PERNAH dipakai untuk evaluasi maupun training
    # pada pengulangan di mana rekaman induknya berada di test.
    subsets = list(acfg.get("subsets", ["train"]))
    train = seg[(seg["subset"].isin(subsets)) & (~seg["is_aug"])]
    log.info("Augmentasi (%s): %d segmen (%s) x %d salinan | metode: %s", strategy, len(train), subsets, copies,
             [m for m, _ in methods])

    import shutil
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    rows = train.to_dict("records")
    results = Parallel(n_jobs=int(cfg.get("n_jobs", -1)))(
        delayed(_augment_one)(r, k, methods, int(cfg["seed"]), str(out), cfg["_root"],
                              methods[k][0] if strategy == "per_method" else None)
        for r in rows for k in range(copies)
    )
    aug = pd.DataFrame([r for r in results if r])
    aug.to_csv(pdir / "segments_aug.csv", index=False)
    write_stamp(out, h, n_aug=len(aug))
    log.info("Selesai: %d segmen augmentasi", len(aug))
