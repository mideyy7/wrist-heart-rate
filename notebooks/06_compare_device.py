"""Milestone 6: does the app give the same readings as the laptop?

Needs the export environment, which can run the same 8-bit LiteRT model:
.venv-export/bin/python notebooks/06_compare_device.py <adb serial> <device name>
"""

import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from whr import _dsp, config, dataset
from whr.export import ASSETS, run_litert

PACKAGE = "com.mideyy7.wristheart"
serial, name = sys.argv[1:3]
settings = json.loads((ASSETS / "settings.json").read_text())

with tempfile.TemporaryDirectory() as folder:
    for suffix in ("", "-wal"):
        cat = ["adb", "-s", serial, "exec-out", "run-as", PACKAGE, "cat", f"databases/readings.db{suffix}"]
        Path(folder, f"readings.db{suffix}").write_bytes(subprocess.run(cat, stdout=subprocess.PIPE, check=True).stdout)
    with sqlite3.connect(Path(folder, "readings.db")) as db:
        device = pd.read_sql("SELECT * FROM readings ORDER BY id", db)

r = dataset.load(settings["subject"])
x, usable, light_share = _dsp.replay(
    np.arange(len(r.light)) / 64, r.light, np.arange(len(r.motion)) / 32, r.motion,
    **settings["nlms"], **settings["gate"],
)  # fmt: skip
p = np.ones((len(x), 211))
p[usable] = run_litert(ASSETS / "fusion_8bit.tflite", x[usable])
bpm, confidence = _dsp.track(p, **settings["tracker"], usable=usable)

n = min(len(device), len(bpm))
assert n > 0
d = device.iloc[:n]
error = (d["bpm"] - d["trueBpm"]).abs()
shown = d["shown"].astype(bool)
out = pd.Series(
    {
        "readings compared": n,
        "largest heart rate difference (bpm)": np.abs(d["bpm"] - bpm[:n]).max(),
        "heart rates that differ": (d["bpm"] != bpm[:n]).sum(),
        "largest confidence difference": np.abs(d["confidence"] - confidence[:n]).max(),
        "confidences more than 0.001 apart": (np.abs(d["confidence"] - confidence[:n]) > 1e-3).sum(),
        "show or hide decisions that differ": (shown != (confidence[:n] >= settings["hide_below"])).sum(),
        "laptop light share": light_share,
        "device light share": d["lightShare"].iloc[-1],
        "error, every reading (bpm)": error.mean(),
        "error, shown readings (bpm)": error[shown].mean(),
        "share hidden": 1 - shown.mean(),
        "ms per update, mean": d["workMicros"].mean() / 1000,
        "ms per update, 95th percentile": d["workMicros"].quantile(0.95) / 1000,
    }
).round(6)
print(out.to_string())
out.rename_axis("measure").rename("value").to_csv(config.RESULTS_DIR / f"06_device_{name}.csv")
# Devices round 8-bit arithmetic differently, so allow a rare step of 1 bpm. The
# user must still see a number exactly when the laptop would show one.
assert out["largest heart rate difference (bpm)"] <= 1
assert out["heart rates that differ"] <= 0.005 * n
assert out["show or hide decisions that differ"] == 0
