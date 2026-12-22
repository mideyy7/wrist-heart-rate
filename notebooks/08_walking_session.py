"""Milestone 8: save one walking session for the figure, with real heartbeats."""

import io

import numpy as np
import pandas as pd

from whr import _dsp, config
from whr.classical import filtered
from whr.dataset import _NumpyOnlyUnpickler, _open_inner
from whr.prepare import load_aligned
from whr.train import NLMS

SUBJECT = 3  # one of the clearer cases: steps badly fool the raw signal
SECONDS = 10

df = pd.read_csv(config.ROOT / "data" / "all_predictions.csv")
person = df[df["subject"] == SUBJECT].reset_index(drop=True)
walk = person[person["activity"] == 7]
session = walk[["truth", "baseline", "classical", "model"]].copy()
session.insert(0, "minute", (walk.index - walk.index[0]) * config.STEP_S / 60)
session.round(3).to_csv(config.RESULTS_DIR / "08_walking_session.csv", index=False)

a = load_aligned(SUBJECT)
slow = filtered(a)
cleaned = _dsp.remove_movement(slow.light, slow.motion, *NLMS)
start = int(walk.index[len(walk) // 2] * config.STEP_S)  # the middle of the session
t = np.arange(SECONDS * 64) / 64
first = start * 64
piece = pd.DataFrame({"second": t, "raw": a.light[first : first + len(t)]})
t16 = np.arange(-2, len(cleaned) / 16 - start, 1 / 16)
piece["cleaned"] = np.interp(t, t16, cleaned[start * 16 - 32 :][: len(t16)])
piece.round(4).to_csv(config.RESULTS_DIR / "08_walking_signal.csv", index=False)

with _open_inner(config.RAW_DIR / "ppg_dalia.zip") as data:
    name = next(n for n in data.namelist() if n.endswith(f"/S{SUBJECT}.pkl"))
    beats = _NumpyOnlyUnpickler(io.BytesIO(data.read(name)), encoding="latin1").load()["rpeaks"]
beats = np.asarray(beats) / 700 - start
beats = beats[(beats >= 0) & (beats < SECONDS)]
pd.DataFrame({"second": beats}).round(4).to_csv(config.RESULTS_DIR / "08_walking_beats.csv", index=False)
print("starts at", start, "s;", len(beats), "beats;", session.drop(columns="minute").sub(session["truth"], axis=0).abs().mean().round(1).to_dict())
