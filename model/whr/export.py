"""Write the LiteRT model, its settings and one recording for the Android app.

Run with the export environment: .venv-export/bin/python -m whr.export
"""

from __future__ import annotations

import json
import struct

import litert_torch
import numpy as np
import pandas as pd
import torch
from ai_edge_litert.interpreter import Interpreter

from . import _dsp, config, dataset
from .network import CHANNELS, SAMPLES, Probabilities
from .train import NLMS, load_fold

ASSETS = config.ROOT / "app" / "src" / "main" / "assets"
SUBJECT = 11  # median error of the fifteen, so neither the best nor the worst case
GATE = {"still_g": 0.2, "period_s": 30.0, "burst_s": 10.0}  # chosen in milestone 5
HIDE_SHARE = 0.2


def run_litert(path, x):
    model = Interpreter(model_path=str(path), num_threads=1)
    model.allocate_tensors()
    i, o = model.get_input_details()[0]["index"], model.get_output_details()[0]["index"]
    out = []
    for row in x:
        model.set_tensor(i, row[None].astype(np.float32))
        model.invoke()
        out.append(model.get_tensor(o)[0].copy())
    return np.array(out)


def confidence_limit(subject):
    """Confidence below which the least certain fifth of other people's readings fall."""
    df = pd.read_csv(config.ROOT / "data" / "all_predictions.csv")
    return float(df.loc[df["subject"] != subject, "model_confidence"].quantile(HIDE_SHARE))


def write_recording(path, r):
    """Counts, then light at 64 Hz, motion x y z at 32 Hz and ECG heart rate every 2 s."""
    with open(path, "wb") as f:
        f.write(struct.pack("<3i", len(r.light), len(r.motion), len(r.heart_rate)))
        for part in (r.light, r.motion, r.heart_rate):
            f.write(np.ascontiguousarray(part, "<f4").tobytes())


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    net, track = load_fold(SUBJECT)
    model = Probabilities(net).eval()
    path = ASSETS / "fusion.tflite"
    litert_torch.convert(model, (torch.zeros(1, CHANNELS, SAMPLES),)).export(str(path))

    r = dataset.load(SUBJECT)
    x, _, _ = _dsp.replay(
        np.arange(len(r.light)) / 64, r.light, np.arange(len(r.motion)) / 32, r.motion
    )
    x = x[::20]
    with torch.no_grad():
        want = model(torch.from_numpy(x)).numpy()
    worst = np.max(np.abs(run_litert(path, x) - want))
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB, largest difference {worst:.1e}")
    assert worst < 1e-4

    write_recording(ASSETS / "recording.bin", r)
    settings = {
        "subject": SUBJECT,
        "nlms": dict(zip(("taps", "step", "floor"), NLMS)),
        "tracker": dict(zip(("drift", "trust", "doubt", "jump"), track)),
        "gate": GATE,
        "hide_below": round(confidence_limit(SUBJECT), 4),
    }
    (ASSETS / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(json.dumps(settings))


if __name__ == "__main__":
    main()
