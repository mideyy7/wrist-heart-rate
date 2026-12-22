"""Aligned signals and labels for one person, ready for any pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config, dataset
from .align import align
from .windows import window_activity, window_count


@dataclass(frozen=True)
class Aligned:
    subject: int
    light: np.ndarray
    motion: np.ndarray
    ok: np.ndarray
    truth: np.ndarray
    activity: np.ndarray


def load_aligned(subject: int, rate_hz: float = config.COMMON_HZ) -> Aligned:
    rec = dataset.load(subject)
    light_t = np.arange(len(rec.light)) / config.LIGHT_HZ
    motion_t = np.arange(len(rec.motion)) / config.MOTION_HZ
    _, light, motion, light_ok, motion_ok = align(light_t, rec.light, motion_t, rec.motion, rate_hz)
    count = min(window_count(len(light), rate_hz), len(rec.heart_rate))
    return Aligned(
        subject,
        light,
        motion,
        light_ok & motion_ok,
        rec.heart_rate[:count].astype(np.float64),
        window_activity(rec.activity, count),
    )
