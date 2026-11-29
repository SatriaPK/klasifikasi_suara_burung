from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .logging import get_logger

log = get_logger("dsp")


# Fungsi untuk menerapkan filter band-pass Butterworth zero-phase pada sinyal audio.
def bandpass(y: np.ndarray, sr: int, low_hz: float | None, high_hz: float | None, order: int = 4) -> np.ndarray:
    if len(y) < 64:
        return y
    nyq = sr / 2.0
    low = float(low_hz) if low_hz and low_hz > 0 else None
    high = float(high_hz) if high_hz else None
    if high is not None and high >= nyq:
        log.warning("high_hz=%s >= Nyquist (%s Hz) pada sr=%s; batas atas diabaikan (naikkan sample_rate jika perlu)", high, nyq, sr)
        high = None
    if low is not None and low >= nyq:
        return y
    if low is not None and high is not None and low >= high:
        return y
    if low is not None and high is not None:
        sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    elif low is not None:
        sos = butter(order, low / nyq, btype="highpass", output="sos")
    elif high is not None:
        sos = butter(order, high / nyq, btype="lowpass", output="sos")
    else:
        return y
    return sosfiltfilt(sos, y).astype(np.float32)


# Fungsi untuk menerapkan filter band-stop (notch lebar) pada sinyal audio.
def bandstop(y: np.ndarray, sr: int, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    if len(y) < 64:
        return y
    nyq = sr / 2.0
    low = max(float(low_hz), 20.0)
    high = min(float(high_hz), nyq * 0.99)
    if low >= high:
        return y
    sos = butter(order, [low / nyq, high / nyq], btype="bandstop", output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)
