from __future__ import annotations

from typing import Callable

import librosa
import numpy as np
from scipy import stats as sps

EXTRACTORS: dict[str, Callable] = {}
RESERVED_KEYS = {"stft", "aggregation", "pre_emphasis"}


def register(name: str):
    def deco(fn):
        EXTRACTORS[name] = fn
        return fn
    return deco


# Cache STFT / mel agar tidak dihitung berulang antar grup fitur.
class Ctx:

    def __init__(self, y: np.ndarray, sr: int, n_fft: int, hop: int):
        self.y, self.sr, self.n_fft, self.hop = y, sr, n_fft, hop
        self._S = None
        self._mel: dict[int, np.ndarray] = {}
        self._hp: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def S(self) -> np.ndarray:
        if self._S is None:
            self._S = np.abs(librosa.stft(self.y, n_fft=self.n_fft, hop_length=self.hop))
        return self._S

    def mel(self, n_mels: int) -> np.ndarray:
        if n_mels not in self._mel:
            self._mel[n_mels] = librosa.feature.melspectrogram(S=self.S ** 2, sr=self.sr, n_mels=n_mels)
        return self._mel[n_mels]

    # Harmonic-percussive source separation pada spektrogram magnitudo (Xie dkk., 2019)
    @property
    def HP(self) -> tuple[np.ndarray, np.ndarray]:
        if self._hp is None:
            self._hp = librosa.decompose.hpss(self.S)
        return self._hp


def _delta(M: np.ndarray, order: int) -> np.ndarray:
    T = M.shape[1]
    width = min(9, T if T % 2 == 1 else T - 1)
    if width < 3:
        return np.zeros_like(M)
    return librosa.feature.delta(M, order=order, width=width)


@register("mfcc")
def mfcc(ctx: Ctx, p: dict):
    n = int(p.get("n_mfcc", 20))
    M = librosa.feature.mfcc(S=librosa.power_to_db(ctx.mel(int(p.get("n_mels", 64)))), sr=ctx.sr, n_mfcc=n)
    rows, names = [M], [f"mfcc{i}" for i in range(n)]
    if p.get("delta", True):
        rows.append(_delta(M, 1))
        names += [f"dmfcc{i}" for i in range(n)]
    if p.get("delta2", False):
        rows.append(_delta(M, 2))
        names += [f"ddmfcc{i}" for i in range(n)]
    return names, np.vstack(rows)


@register("spectral")
def spectral(ctx: Ctx, p: dict):
    S, sr = ctx.S, ctx.sr
    rows, names = [], []
    if p.get("centroid", True):
        rows.append(librosa.feature.spectral_centroid(S=S, sr=sr)); names.append("centroid")
    if p.get("bandwidth", True):
        rows.append(librosa.feature.spectral_bandwidth(S=S, sr=sr)); names.append("bandwidth")
    if p.get("rolloff", True):
        rows.append(librosa.feature.spectral_rolloff(S=S, sr=sr)); names.append("rolloff")
    if p.get("contrast", True):
        fmin = 200.0
        n_bands = min(int(p.get("n_bands", 6)), int(np.floor(np.log2(0.999 * (sr / 2) / fmin))))
        C = librosa.feature.spectral_contrast(S=S, sr=sr, fmin=fmin, n_bands=n_bands)
        rows.append(C); names += [f"contrast{i}" for i in range(C.shape[0])]
    if p.get("flatness", True):
        rows.append(librosa.feature.spectral_flatness(S=S)); names.append("flatness")
    return names, np.vstack(rows)


@register("temporal")
def temporal(ctx: Ctx, p: dict):
    rows, names = [], []
    if p.get("zcr", True):
        z = librosa.feature.zero_crossing_rate(ctx.y, frame_length=ctx.n_fft, hop_length=ctx.hop)
        rows.append(z); names.append("zcr")
    if p.get("rms", True):
        rows.append(librosa.feature.rms(S=ctx.S, frame_length=ctx.n_fft)); names.append("rms")
    T = min(r.shape[1] for r in rows)
    return names, np.vstack([r[:, :T] for r in rows])


@register("chroma")
def chroma(ctx: Ctx, p: dict):
    C = librosa.feature.chroma_stft(S=ctx.S ** 2, sr=ctx.sr)
    return [f"chroma{i}" for i in range(C.shape[0])], C


@register("mel_stats")
def mel_stats(ctx: Ctx, p: dict):
    n = int(p.get("n_mels", 32))
    M = librosa.power_to_db(ctx.mel(n))
    return [f"mel{i}" for i in range(n)], M


# Log-mel spectrogram dari komponen harmonik dan perkusif (Xie dkk., 2019, Gbr. 3).
@register("hpss_mel")
def hpss_mel(ctx: Ctx, p: dict):
    n = int(p.get("n_mels", 40))
    H, P = ctx.HP
    rows, names = [], []
    if p.get("harmonic", True):
        rows.append(librosa.power_to_db(librosa.feature.melspectrogram(S=H ** 2, sr=ctx.sr, n_mels=n)))
        names += [f"hmel{i}" for i in range(n)]
    if p.get("percussive", True):
        rows.append(librosa.power_to_db(librosa.feature.melspectrogram(S=P ** 2, sr=ctx.sr, n_mels=n)))
        names += [f"pmel{i}" for i in range(n)]
    return names, np.vstack(rows)


_STATS = {
    "mean": lambda M: M.mean(axis=1),
    "std": lambda M: M.std(axis=1),
    "min": lambda M: M.min(axis=1),
    "max": lambda M: M.max(axis=1),
    "skew": lambda M: sps.skew(M, axis=1),
    "kurtosis": lambda M: sps.kurtosis(M, axis=1),
}


def aggregate(M: np.ndarray, stats: list[str]) -> np.ndarray:
    cols = []
    for s in stats:
        if s not in _STATS:
            raise ValueError(f"Statistik agregasi '{s}' tidak dikenal. Tersedia: {sorted(_STATS)}")
        cols.append(np.nan_to_num(_STATS[s](M), nan=0.0, posinf=0.0, neginf=0.0))
    return np.stack(cols, axis=1).ravel()  # urutan: fitur-mayor, statistik-minor


def active_groups(fcfg: dict) -> list[tuple[str, dict]]:
    out = []
    for name, params in fcfg.items():
        if name in RESERVED_KEYS or not isinstance(params, dict) or not params.get("enabled", False):
            continue
        if name not in EXTRACTORS:
            raise ValueError(f"Grup fitur '{name}' tidak dikenal. Tersedia: {sorted(EXTRACTORS)}")
        out.append((name, params))
    if not out:
        raise ValueError("Tidak ada grup fitur yang aktif di config.features")
    return out


def feature_names(fcfg: dict, sr: int) -> list[str]:
    """Nama fitur diturunkan dari sinyal dummy (agar selalu konsisten dengan extract_features)."""
    names, _ = extract_features(np.random.default_rng(0).normal(size=sr * 2).astype(np.float32) * 0.1, sr, fcfg)
    return names


def extract_features(y: np.ndarray, sr: int, fcfg: dict) -> tuple[list[str], np.ndarray]:
    stft = fcfg.get("stft", {})
    pe = fcfg.get("pre_emphasis")  # koefisien pre-emphasis, mis. 0.97 (Xie dkk., 2019); null = tidak dipakai
    if pe:
        y = librosa.effects.preemphasis(y, coef=float(pe)).astype(np.float32)
    ctx = Ctx(y, sr, int(stft.get("n_fft", 2048)), int(stft.get("hop_length", 512)))
    stats = list(fcfg.get("aggregation", ["mean", "std"]))
    all_names, vecs = [], []
    for name, params in active_groups(fcfg):
        row_names, M = EXTRACTORS[name](ctx, params)
        vecs.append(aggregate(M, stats))
        all_names += [f"{name}.{r}.{s}" for r in row_names for s in stats]
    return all_names, np.concatenate(vecs).astype(np.float32)
