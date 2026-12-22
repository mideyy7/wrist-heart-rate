"""Milestone 2: does filtering, then removing movement, lower the error?"""

from itertools import product

import numpy as np
import pandas as pd

from whr import _dsp, config
from whr.evaluate import frame, summary
from whr.prepare import load_aligned
from whr.spectrum import power, strongest
from whr.tuning import leave_one_out_choice, per_person
from whr.windows import windows

HZ = config.COMMON_HZ
SLOW_HZ = config.SLOW_HZ
KEEP = int(HZ / SLOW_HZ)
GRID = list(product((16, 32, 64), (0.01, 0.03, 0.1, 0.3), (0.1, 0.3, 1.0, 3.0)))


def estimate(signal, count, rate_hz):
    return strongest(power(windows(signal, rate_hz)[:count], rate_hz))


def work(subject):
    a = load_aligned(subject)
    n = len(a.truth)
    light = _dsp.band_pass(a.light, HZ)[::KEEP]
    motion = np.stack([_dsp.band_pass(a.motion[:, i], HZ)[::KEEP] for i in range(3)], 1)
    settings = [estimate(_dsp.remove_movement(light, motion, *g), n, SLOW_HZ) for g in GRID]
    base = frame(
        subject,
        a.truth,
        a.activity,
        baseline=estimate(a.light, n, HZ),
        filtered=estimate(light, n, SLOW_HZ),
    )
    return base, settings


if __name__ == "__main__":
    done = per_person(work)
    errors = {
        s: np.array([np.mean(np.abs(e - base["truth"])) for e in settings])
        for s, (base, settings) in done.items()
    }
    choice = leave_one_out_choice(errors)
    print("chosen:", {s: GRID[i] for s, i in choice.items()})
    mean = np.mean(list(errors.values()), axis=0)
    for g, e in sorted(zip(GRID, mean), key=lambda p: p[1])[:6]:
        print(g, round(e, 2))
    df = pd.concat([done[s][0].assign(movement_removed=done[s][1][choice[s]]) for s in config.SUBJECTS])
    out = summary(df, ["baseline", "filtered", "movement_removed"]).round(2)
    out.to_csv(config.RESULTS_DIR / "02_movement_removal.csv")
    print(out.to_string())
