"""Cut recordings into the 8 s windows, every 2 s, that the ECG labels use."""

from __future__ import annotations

import numpy as np

from . import config


def window_count(n_samples: int, rate_hz: float) -> int:
    size, step = int(config.WINDOW_S * rate_hz), int(config.STEP_S * rate_hz)
    return max(0, (n_samples - size) // step + 1)


def windows(x: np.ndarray, rate_hz: float) -> np.ndarray:
    """View of shape (windows, samples, ...) without copying."""
    size, step = int(config.WINDOW_S * rate_hz), int(config.STEP_S * rate_hz)
    view = np.lib.stride_tricks.sliding_window_view(x, size, axis=0)[::step]
    return np.moveaxis(view, -1, 1)


def window_activity(activity: np.ndarray, count: int) -> np.ndarray:
    """Activity of a window, or 0 (transition) if it changes inside the window."""
    cut = windows(activity, 4.0)[:count]
    same = (cut == cut[:, :1]).all(axis=1)
    out = np.where(same, cut[:, 0], 0).astype(np.int8)
    return np.pad(out, (0, count - len(out)))
