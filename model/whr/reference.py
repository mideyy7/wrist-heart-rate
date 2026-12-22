"""Slow, plain Python versions used only to check the C++."""

import numpy as np


def remove_movement(light, motion, taps=32, step=0.1, floor=1.0):
    weights = np.zeros((taps, 3))
    padded = np.vstack([np.zeros((taps - 1, 3)), motion])
    out = np.empty(len(light))
    for i in range(len(light)):
        recent = padded[i : i + taps][::-1]
        out[i] = light[i] - np.sum(weights * recent)
        weights += step * out[i] * recent / (floor + np.sum(recent**2))
    return out


def track(evidence, drift=3.0, trust=0.5, doubt=0.01, jump=1e-3):
    bins = evidence.shape[1]
    offset = np.arange(bins)[:, None] - np.arange(bins)[None]
    reach = int(np.ceil(4 * drift))
    move = np.where(np.abs(offset) <= reach, np.exp(-0.5 * (offset / drift) ** 2), 0)
    move /= np.exp(-0.5 * (np.arange(-reach, reach + 1) / drift) ** 2).sum()
    belief = np.full(bins, 1 / bins)
    bpm, confidence = [], []
    for e in evidence:
        belief = (1 - jump) * move @ belief + jump / bins
        belief *= ((1 - doubt) * e / e.sum() + doubt / bins) ** trust
        belief /= belief.sum()
        peak = int(np.argmax(belief))
        bpm.append(30 + peak)
        confidence.append(belief[max(0, peak - 5) : peak + 6].sum())
    return np.array(bpm, float), np.array(confidence)
