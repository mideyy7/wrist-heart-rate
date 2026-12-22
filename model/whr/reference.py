"""Slow, plain Python versions used only to check the C++."""

import numpy as np


def remove_movement(light, motion, taps=16, step=0.01, floor=1e-3):
    weights = np.zeros((taps, 3))
    padded = np.vstack([np.zeros((taps - 1, 3)), motion])
    out = np.empty(len(light))
    for i in range(len(light)):
        recent = padded[i : i + taps][::-1]
        out[i] = light[i] - np.sum(weights * recent)
        weights += step * out[i] * recent / (floor + np.sum(recent**2))
    return out
