"""Failure checks used for both the classical pipeline and the model."""

from __future__ import annotations

import numpy as np
import pandas as pd

MOVING_G = 0.05  # RMS of filtered acceleration above which the arm counts as moving


def step_confusion(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Error while moving, by distance between true heart rate and step rate."""
    moving = df[df["movement"] > MOVING_G]
    gap = (moving["truth"] - moving["step_rate"]).abs()
    err = (moving[method] - moving["truth"]).abs()
    locked = (err > 10) & ((moving[method] - moving["step_rate"]).abs() <= 5)
    band = pd.cut(gap, [-1, 10, 25, 50, 300], labels=["0-10", "10-25", "25-50", "50+"])
    grouped = pd.DataFrame({"band": band, "error": err, "reports step rate": locked})
    out = grouped.groupby("band", observed=True).mean()
    out.insert(0, "windows", grouped.groupby("band", observed=True).size())
    return out.rename_axis("bpm between heart and step rate")


def hide_least_certain(df: pd.DataFrame, method: str, confidence: str) -> pd.DataFrame:
    """Error of the readings still shown as the least certain ones are hidden."""
    rows = []
    for hidden in np.arange(0, 0.91, 0.1):
        shown = []
        for _, person in df.groupby("subject"):
            order = np.argsort(-person[confidence].to_numpy(), kind="stable")
            keep = order[: max(1, round(len(order) * (1 - hidden)))]
            shown.append((person[method] - person["truth"]).abs().to_numpy()[keep].mean())
        rows.append({"hidden": round(hidden, 1), "error": np.mean(shown), "spread": np.std(shown, ddof=1)})
    return pd.DataFrame(rows)
