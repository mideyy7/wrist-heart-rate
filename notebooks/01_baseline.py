"""Milestone 1: report the strongest frequency in the raw light signal."""

import numpy as np
import pandas as pd

from whr import config
from whr.evaluate import by_person_and_activity, frame, summary
from whr.prepare import load_aligned
from whr.spectrum import power, strongest
from whr.windows import windows

frames = []
for s in config.SUBJECTS:
    a = load_aligned(s)
    cut = windows(a.light, config.COMMON_HZ)[: len(a.truth)]
    frames.append(frame(s, a.truth, a.activity, baseline=strongest(power(cut, config.COMMON_HZ))))
df = pd.concat(frames)
assert df.notna().all().all()
table = by_person_and_activity(df, "baseline")
table.round(2).to_csv(config.RESULTS_DIR / "01_baseline_by_person.csv")
summary(df, ["baseline"]).round(2).to_csv(config.RESULTS_DIR / "01_baseline_summary.csv")
print(table.round(1).to_string())
print(summary(df, ["baseline"]).round(2).to_string())
print("windows", len(df), "truth range", np.min(df.truth), np.max(df.truth))
