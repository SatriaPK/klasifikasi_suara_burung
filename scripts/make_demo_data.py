#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def chirp_train(sr, dur, f0, rate, sweep, rng):
    t = np.arange(int(sr * dur)) / sr
    y = np.zeros_like(t)
    period = 1.0 / rate
    for start in np.arange(0.1, dur - 0.1, period * rng.uniform(0.9, 1.1)):
        n = int(0.12 * sr)
        i0 = int(start * sr)
        if i0 + n > len(y):
            break
        tt = np.arange(n) / sr
        f = f0 * rng.uniform(0.97, 1.03) + sweep * tt / 0.12
        ph = 2 * np.pi * np.cumsum(f) / sr
        y[i0:i0 + n] += np.sin(ph) * np.hanning(n) + 0.4 * np.sin(2 * ph) * np.hanning(n)
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--species", type=int, default=5)
    ap.add_argument("--recordings", type=int, default=12)
    ap.add_argument("--sr", type=int, default=22050)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = (ROOT / a.out) if not Path(a.out).is_absolute() else Path(a.out)
    rows = []
    for s in range(a.species):
        name = f"species_{chr(65 + s)}"
        f0, rate, sweep = 1500 + 900 * s, 3 + 1.5 * s, (-1) ** s * (300 + 120 * s)
        for r in range(a.recordings):
            dur = rng.uniform(8, 14)
            y = chirp_train(a.sr, dur, f0, rate, sweep, rng)
            y = y / (np.max(np.abs(y)) + 1e-9) * rng.uniform(0.3, 0.9)
            y += rng.normal(0, rng.uniform(0.005, 0.04), size=y.shape)
            y += 0.05 * np.sin(2 * np.pi * 60 * np.arange(len(y)) / a.sr)  # dengung 60 Hz
            fn = f"XC{s:02d}{r:03d}.wav"
            d = out / "raw" / name
            d.mkdir(parents=True, exist_ok=True)
            sf.write(str(d / fn), y.astype(np.float32), a.sr)
            rows.append({"file_name": fn, "recordist": f"recordist_{rng.integers(0, 6)}", "location": "synthetic", "license": "CC0"})
    pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)
    print(f"OK: {a.species} spesies x {a.recordings} rekaman -> {out}")


if __name__ == "__main__":
    sys.exit(main())
