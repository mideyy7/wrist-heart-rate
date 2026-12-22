"""Put two sensors with different rates on one clock, marking gaps."""

from __future__ import annotations

import numpy as np


def to_grid(times, values, grid, max_gap_s):
    """Linearly interpolate onto `grid`.

    Returns (resampled, valid). A grid point is valid only if the samples on
    both sides of it are no further apart than `max_gap_s`. Invalid points hold
    the last known value so filters do not see a jump, but they stay marked.
    """
    times = np.asarray(times, np.float64)
    grid = np.asarray(grid, np.float64)
    values = np.asarray(values, np.float64)
    if len(times) < 2:
        raise ValueError("need at least two samples")

    right = np.searchsorted(times, grid, side="left")
    inside = (grid >= times[0]) & (grid <= times[-1])
    right = np.clip(right, 1, len(times) - 1)
    left = right - 1
    span = times[right] - times[left]
    weight = np.clip((grid - times[left]) / span, 0.0, 1.0)
    on_sample = (grid == times[left]) | (grid == times[right])
    valid = inside & ((span <= max_gap_s) | on_sample)

    if values.ndim == 2:
        weight = weight[:, None]
        mask = valid[:, None]
    else:
        mask = valid
    mixed = values[left] * (1 - weight) + values[right] * weight
    held = np.where(grid >= times[-1], len(times) - 1, left)
    return np.where(mask, mixed, values[held]), valid


def align(light_t, light, motion_t, motion, rate_hz, max_missing=2.5):
    """Resample both sensors to `rate_hz` over the time they share.

    A gap is more than `max_missing` sample periods without data.
    """
    start = max(light_t[0], motion_t[0])
    stop = min(light_t[-1], motion_t[-1])
    n = int(np.floor((stop - start) * rate_hz + 1e-6)) + 1
    grid = start + np.arange(n) / rate_hz
    light_gap = max_missing * np.median(np.diff(light_t))
    motion_gap = max_missing * np.median(np.diff(motion_t))
    light_out, light_ok = to_grid(light_t, light, grid, light_gap)
    motion_out, motion_ok = to_grid(motion_t, motion, grid, motion_gap)
    return grid, light_out, motion_out, light_ok, motion_ok
