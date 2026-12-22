"""Milestone 5: how little light sensing is enough, and at what rate?"""

import numpy as np
import pandas as pd
import torch

from whr import _dsp, config, dataset
from whr.train import load_fold, predict
from whr.tuning import per_person

STILL_G = (0.05, 0.1, 0.2, 0.4)
CYCLES = ((12, 10), (15, 10), (20, 10), (30, 10), (60, 10), (30, 20), (60, 20), (120, 20))
ALWAYS = 1e9  # treats every moment as still, so movement is ignored
LIMIT = 1.0  # most extra error allowed, in bpm

SETTINGS = [("always on", 0.0, 60, 10)]
SETTINGS += [("motion", g, *c) for g in STILL_G for c in CYCLES]
SETTINGS += [("timer only", ALWAYS, *c) for c in CYCLES]
RATES = (64, 32, 16)


def run(subject):
    torch.set_num_threads(1)
    r = dataset.load(subject)
    net, track = load_fold(subject)
    motion_t = np.arange(len(r.motion)) / 32

    def error(light_hz=64, still_g=0.0, period_s=60, burst_s=10):
        light = r.light[:: 64 // light_hz]
        x, usable, on = _dsp.replay(
            np.arange(len(light)) / light_hz, light, motion_t, r.motion,
            light_hz=light_hz, still_g=still_g, period_s=period_s, burst_s=burst_s,
        )  # fmt: skip
        p = np.ones((len(x), 211))
        p[usable] = predict(net, x[usable], "cpu", 1024)
        bpm, _ = _dsp.track(p, *track, usable=usable)
        n = min(len(bpm), len(r.heart_rate))
        return np.mean(np.abs(bpm[:n] - r.heart_rate[:n])), on

    gate = [error(still_g=g, period_s=p, burst_s=b) for _, g, p, b in SETTINGS]
    return np.array(gate), np.array([error(light_hz=hz)[0] for hz in RATES])


if __name__ == "__main__":
    done = per_person(run, jobs=5)
    gate = np.array([done[s][0] for s in config.SUBJECTS])  # person, setting, (error, on)
    table = pd.DataFrame(SETTINGS, columns=["policy", "still_g", "period_s", "burst_s"])
    table["sensor_on"] = gate[..., 1].mean(0)
    table["error"] = gate[..., 0].mean(0)
    table["spread"] = gate[..., 0].std(0, ddof=1)
    table["extra_error"] = table["error"] - table["error"][0]
    table.round(3).to_csv(config.RESULTS_DIR / "05_sensor_on_time.csv", index=False)
    print(table.round(3).to_string())

    # Choose the point for each person from the other fourteen only.
    rows = []
    for policy in ("motion", "timer only"):
        options = [i for i, s in enumerate(SETTINGS) if s[0] == policy]
        for k, s in enumerate(config.SUBJECTS):
            others = np.delete(gate, k, axis=0).mean(0)
            allowed = [i for i in options if others[i, 0] - others[0, 0] < LIMIT]
            best = min(allowed, key=lambda i: others[i, 1])
            rows.append(
                (policy, s, *SETTINGS[best][1:], gate[k, best, 1], gate[k, 0, 0], gate[k, best, 0])
            )
    names = ["policy", "subject", "still_g", "period_s", "burst_s", "sensor_on"]
    chosen = pd.DataFrame(rows, columns=[*names, "error_always_on", "error"])
    chosen.round(3).to_csv(config.RESULTS_DIR / "05_chosen_point.csv", index=False)
    print(chosen.groupby(["policy", "still_g", "period_s", "burst_s"]).size().to_string())
    means = chosen.groupby("policy")[["sensor_on", "error_always_on", "error"]].mean()
    print(means.round(3).to_string())

    rates = np.array([done[s][1] for s in config.SUBJECTS])
    rate_table = pd.DataFrame(
        {"light_hz": RATES, "error": rates.mean(0), "spread": rates.std(0, ddof=1)}
    )
    rate_table.round(3).to_csv(config.RESULTS_DIR / "05_light_rate.csv", index=False)
    print(rate_table.round(3).to_string())
