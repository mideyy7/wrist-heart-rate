"""Milestone 4: does the model beat the classical pipeline on unseen people?"""

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from whr import _dsp, config
from whr.analysis import hide_least_certain, step_confusion
from whr.evaluate import by_person_and_activity, summary
from whr.train import MODEL_DIR

df = pd.read_csv(config.ROOT / "data" / "classical_predictions.csv")
df = df.rename(columns={"confidence": "classical_confidence"})
parts = []
for s, person in df.groupby("subject"):
    p = np.load(MODEL_DIR / f"S{s}_probabilities.npy").astype(np.float64)
    setting = torch.load(MODEL_DIR / f"S{s}.pt", weights_only=True)["track"]
    assert len(p) == len(person)
    bpm, confidence = _dsp.track(p, *setting)
    parts.append(
        person.assign(
            model_untracked=config.BPM_MIN + p.argmax(1).astype(float),
            model=bpm,
            model_confidence=confidence,
        )
    )
df = pd.concat(parts, ignore_index=True)
df.to_csv(config.ROOT / "data" / "all_predictions.csv", index=False)

stages = ["baseline", "filtered", "movement_removed", "classical", "model_untracked", "model"]
out = summary(df, stages).round(2)
out.to_csv(config.RESULTS_DIR / "04_stages.csv")
print(out.to_string())

person = pd.DataFrame({m: by_person_and_activity(df, m)["all"] for m in ("classical", "model")})
person.round(2).to_csv(config.RESULTS_DIR / "04_by_person.csv")
print(person.round(2).to_string())
print("people the model is better for:", int((person["model"] < person["classical"]).sum()), "of 15")
print("Wilcoxon signed-rank p:", round(wilcoxon(person["classical"], person["model"]).pvalue, 5))

confusion = pd.concat(
    step_confusion(df, m).round(3).assign(method=m).reset_index() for m in ("classical", "model")
)
confusion.to_csv(config.RESULTS_DIR / "04_step_rate_confusion.csv", index=False)
print(confusion.to_string())

hidden = pd.concat(
    hide_least_certain(df, m, f"{m}_confidence").round(2).assign(method=m)
    for m in ("classical", "model")
)
hidden.to_csv(config.RESULTS_DIR / "04_hide_least_certain.csv", index=False)
print(hidden.pivot(index="hidden", columns="method", values="error").to_string())
