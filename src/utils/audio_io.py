from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

# Fungsi untuk membaca file audio (wav, flac, dll) dan mengembalikan sinyal mono dan sample rate.
def load_audio(path: str | Path, mono: bool = True) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1) if mono else y[:, 0]
    return np.ascontiguousarray(y, dtype=np.float32), int(sr)


# Fungsi untuk mengubah sample rate sinyal audio.
def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return y
    return np.ascontiguousarray(librosa.resample(y, orig_sr=sr_in, target_sr=sr_out), dtype=np.float32)


# Fungsi untuk menyimpan sinyal audio ke file wav.
def save_audio(path: str | Path, y: np.ndarray, sr: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(y, -1.0, 1.0), sr, subtype="PCM_16")
