"""Milestone 3: step-rate confusion and whether confidence predicts error."""

import pandas as pd

from whr import config
from whr.analysis import hide_least_certain, step_confusion
from whr.evaluate import by_person_and_activity

df = pd.read_csv(config.ROOT / "data" / "classical_predictions.csv")
person = by_person_and_activity(df, "classical").round(2)
person.to_csv(config.RESULTS_DIR / "03_classical_by_person.csv")
print(person.round(1).to_string())
parts = []
for m in ("baseline", "classical"):
    parts.append(step_confusion(df, m).round(3).assign(method=m).reset_index())
out = pd.concat(parts)
out.to_csv(config.RESULTS_DIR / "03_step_rate_confusion.csv", index=False)
print(out.to_string())
hidden = hide_least_certain(df, "classical", "confidence").round(2)
hidden.to_csv(config.RESULTS_DIR / "03_hide_least_certain.csv", index=False)
print(hidden.to_string())
