#!/usr/bin/env python
"""(Opsional) Profil spektrum per spesies dari data TRAIN, untuk mengusulkan kandidat band-pass global.

Hasilnya hanya saran: isi sendiri nilai global / daftar kandidat di config.yaml. Band-pass tetap SATU
nilai untuk semua spesies (spesies test tidak diketahui saat inferensi).

  python analysis/spectrum_profile.py --config config/config.yaml --lo 0.01 --hi 0.99
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils.audio_io import load_audio, resample  # noqa: E402
from src.utils.config import abs_path, load_config, path_from  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--lo", type=float, default=0.01, help="kuantil energi kumulatif bawah")
    ap.add_argument("--hi", type=float, default=0.99, help="kuantil energi kumulatif atas")
    ap.add_argument("--max-files", type=int, default=30, help="maks file per spesies")
    a = ap.parse_args()
    cfg = load_config(a.config)
    sr = int(cfg["preprocess"]["sample_rate"])
    df = pd.read_csv(path_from(cfg, "split"))
    df = df[df["subset"] == "train"]
    rows = []
    for sp, g in df.groupby("species"):
        acc = None
        for p in g["file_path"].head(a.max_files):
            y, sr0 = load_audio(abs_path(cfg, p))
            y = resample(y, sr0, sr)
            f = np.abs(np.fft.rfft(y[: sr * 30])) ** 2
            f = f / (f.sum() + 1e-12)
            n = min(len(f), len(acc)) if acc is not None else len(f)
            acc = f[:n] if acc is None else acc[:n] + f[:n]
        freqs = np.linspace(0, sr / 2, len(acc))
        c = np.cumsum(acc) / acc.sum()
        rows.append({"species": sp, "low_hz": float(freqs[np.searchsorted(c, a.lo)]), "high_hz": float(freqs[np.searchsorted(c, a.hi)])})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    print(f"\nSaran rentang global yang mencakup semua spesies: low_hz~{t.low_hz.min():.0f}, high_hz~{t.high_hz.max():.0f}")
    print("(bulatkan ke nilai wajar, lalu uji beberapa kandidat lewat preprocess.bandpass.search)")


if __name__ == "__main__":
    main()
