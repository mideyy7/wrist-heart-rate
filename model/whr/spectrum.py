"""Power at each whole heart rate from 30 to 240 bpm."""

from __future__ import annotations

import numpy as np

from . import config

BPM = np.arange(config.BPM_MIN, config.BPM_MAX + 1)


def _basis(size: int, rate_hz: float) -> np.ndarray:
    taper = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size)
    phase = 2j * np.pi * np.arange(size)[:, None] * (BPM / 60.0 / rate_hz)
    return (taper[:, None] * np.exp(-phase)).astype(np.complex64)


def power(cut: np.ndarray, rate_hz: float) -> np.ndarray:
    """(windows, samples) -> (windows, bpm bins). The mean is removed first."""
    cut = cut - cut.mean(axis=1, keepdims=True)
    return np.abs(cut.astype(np.float32) @ _basis(cut.shape[1], rate_hz)) ** 2


def strongest(p: np.ndarray) -> np.ndarray:
    return BPM[np.argmax(p, axis=1)].astype(np.float64)
