"""Milestone 3: the streaming C++ pipeline on every full recording."""

import time

import numpy as np

from whr import _dsp, config, dataset
from whr.classical import evidence, filtered
from whr.prepare import load_aligned
from whr.tuning import per_person


def run(subject):
    r, a = dataset.load(subject), load_aligned(subject)
    start = time.perf_counter()
    got = _dsp.stream(np.arange(len(r.light)) / 64, r.light, np.arange(len(r.motion)) / 32, r.motion)
    took = time.perf_counter() - start
    slow = filtered(a)
    power = evidence(_dsp.remove_movement(slow.light, slow.motion, 32, 0.6, 3.0), len(a.truth))
    want, _ = _dsp.track(power, 2.5, 0.4, 0.4, 1e-4)
    n = min(len(got), len(want))
    return np.max(np.abs(got[:n, 1] - want[:n])), abs(len(got) - len(want)), took / len(got) * 1e3


if __name__ == "__main__":
    out = np.array(list(per_person(run).values()))
    print("largest difference (bpm):", out[:, 0].max())
    print("updates missing at the end:", out[:, 1].max())
    print("ms per update on the laptop:", out[:, 2].mean().round(3))
    assert out[:, 0].max() == 0 and out[:, 1].max() <= 1
