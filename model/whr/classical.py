"""The classical pipeline stage by stage, built from the C++ parts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _dsp, config
from .prepare import Aligned
from .windows import windows

KEEP = int(config.COMMON_HZ / config.SLOW_HZ)


@dataclass(frozen=True)
class Slow:
    """Filtered signals at 16 Hz."""

    light: np.ndarray
    motion: np.ndarray


def filtered(a: Aligned) -> Slow:
    band = lambda x: _dsp.band_pass(x, config.COMMON_HZ)[::KEEP]
    return Slow(band(a.light), np.stack([band(a.motion[:, i]) for i in range(3)], 1))


def evidence(signal: np.ndarray, count: int) -> np.ndarray:
    return _dsp.power(windows(signal, config.SLOW_HZ)[:count], config.SLOW_HZ)


def step_rate(motion: np.ndarray, count: int) -> np.ndarray:
    """Strongest movement frequency in bpm, over all three axes."""
    total = sum(evidence(motion[:, i], count) for i in range(3))
    return config.BPM_MIN + np.argmax(total, axis=1).astype(float)


def movement_level(motion: np.ndarray, count: int) -> np.ndarray:
    """RMS of the filtered acceleration in g."""
    cut = windows(motion, config.SLOW_HZ)[:count]
    return np.sqrt((cut**2).sum(axis=2).mean(axis=1))
