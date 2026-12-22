"""Milestone 3: what does each stage contribute, and where does it fail?"""

from itertools import product

import numpy as np
import pandas as pd

from whr import _dsp, config
from whr.classical import evidence, filtered, movement_level, step_rate
from whr.evaluate import frame, summary
from whr.prepare import load_aligned
from whr.spectrum import power, strongest
from whr.tuning import leave_one_out_choice, per_person
from whr.windows import windows

NLMS = list(product((32,), (0.1, 0.3, 0.6), (1.0, 3.0)))
TRACK = list(product((1.5, 2.5), (0.25, 0.4), (0.1, 0.2, 0.4), (1e-6, 1e-5, 1e-4)))


def run(subject):
    a = load_aligned(subject)
    n, slow = len(a.truth), filtered(a)
    raw = power(windows(a.light, config.COMMON_HZ)[:n], config.COMMON_HZ)
    plain = evidence(slow.light, n)
    clean = [evidence(_dsp.remove_movement(slow.light, slow.motion, *g), n) for g in NLMS]
    mae = lambda x: np.mean(np.abs(x - a.truth))
    plain_tracked = [_dsp.track(plain, *t) for t in TRACK]
    clean_tracked = [_dsp.track(c, *t) for c in clean for t in TRACK]
    removed = [strongest(c) for c in clean]
    base = frame(
        subject,
        a.truth,
        a.activity,
        baseline=strongest(raw),
        filtered=strongest(plain),
        step_rate=step_rate(slow.motion, n),
        movement=movement_level(slow.motion, n),
    )
    return {
        "base": base,
        "removed": removed,
        "plain_tracked": plain_tracked,
        "clean_tracked": clean_tracked,
        "err_removed": np.array([mae(r) for r in removed]),
        "err_plain": np.array([mae(b) for b, _ in plain_tracked]),
        "err_clean": np.array([mae(b) for b, _ in clean_tracked]),
    }


if __name__ == "__main__":
    done = per_person(run)
    pick = {
        k: leave_one_out_choice({s: d[k] for s, d in done.items()})
        for k in ("err_removed", "err_plain", "err_clean")
    }
    both = list(product(NLMS, TRACK))
    mean = np.mean([d["err_clean"] for d in done.values()], axis=0)
    for i in np.argsort(mean)[:5]:
        print(both[i], round(mean[i], 2))
    print({s: both[i] for s, i in pick["err_clean"].items()})
    frames = []
    for s, d in done.items():
        bpm, confidence = d["clean_tracked"][pick["err_clean"][s]]
        frames.append(
            d["base"].assign(
                movement_removed=d["removed"][pick["err_removed"][s]],
                tracked_without_removal=d["plain_tracked"][pick["err_plain"][s]][0],
                classical=bpm,
                confidence=confidence,
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(config.ROOT / "data" / "classical_predictions.csv", index=False)
    stages = ["baseline", "filtered", "movement_removed", "tracked_without_removal", "classical"]
    out = summary(df, stages).round(2)
    out.to_csv(config.RESULTS_DIR / "03_stages.csv")
    print(out.to_string())
