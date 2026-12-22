"""Milestone 7: what does each version of the model cost on a device?

Usage: python notebooks/07_footprint.py <adb serial> <device name>
"""

import json
import random
import subprocess
import sys
import time

import pandas as pd

from whr import config

APP = "com.mideyy7.wristheart.footprint"
REPEATS = 3
serial, device = sys.argv[1:3]


def adb(*args):
    done = subprocess.run(["adb", "-s", serial, *args], capture_output=True, text=True, check=True)
    return done.stdout


def measure(bits, keep):
    adb("shell", "am", "force-stop", APP)
    adb("logcat", "-c")
    adb("shell", "am", "start", "-n", f"{APP}/com.mideyy7.wristheart.footprint.FootprintActivity",
        "--ei", "bits", str(bits), "--ez", "keep", str(keep).lower())  # fmt: skip
    for _ in range(300):
        time.sleep(0.5)
        for line in adb("logcat", "-d", "-v", "raw", "-s", "Footprint:I").splitlines():
            if line.startswith("{"):
                return json.loads(line)
    raise TimeoutError(f"{bits}-bit, keep={keep}")


# Shuffled, so a device that slows down as it warms does not favour one version.
order = [(b, k) for b in (32, 8) for k in (True, False)] * REPEATS
random.Random(0).shuffle(order)
runs = pd.DataFrame([{"bits": b, "kept_loaded": k, **measure(b, k)} for b, k in order])
runs.insert(0, "device", device)
runs.round(4).to_csv(config.RESULTS_DIR / f"07_footprint_runs_{device}.csv", index=False)

table = runs.drop(columns="device").groupby(["bits", "kept_loaded"], as_index=False).median()
files = {32: "fusion.tflite", 8: "fusion_8bit.tflite"}
assets = config.ROOT / "app/src/main/assets"
table.insert(2, "file_kb", [(assets / files[b]).stat().st_size / 1024 for b in table["bits"]])
everyone = pd.read_csv(config.RESULTS_DIR / "07_8_bit_error.csv").mean()
table["error_15_people"] = [everyone[f"error_{b}_bit"] for b in table["bits"]]
table["extra_error"] = table["error_15_people"] - everyone["error_32_bit"]
table = table.sort_values(["bits", "kept_loaded"], ascending=False)
table.round(3).to_csv(config.RESULTS_DIR / f"07_footprint_{device}.csv", index=False)
print(table.round(3).T.to_string())
print(runs.groupby(["bits", "kept_loaded"])[["update_ms", "cpu_s_per_hour", "peak_mb"]].agg(["min", "max"]).round(2).to_string())
