"""Error tables shared by every experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def frame(subject, truth, activity, **estimates) -> pd.DataFrame:
    out = pd.DataFrame({"subject": subject, "activity": activity, "truth": truth})
    for name, value in estimates.items():
        out[name] = value
    return out


def by_person_and_activity(df: pd.DataFrame, method: str) -> pd.DataFrame:
    err = (df[method] - df["truth"]).abs()
    table = err.groupby([df["subject"], df["activity"].map(config.ACTIVITIES)]).mean().unstack()
    table["all"] = err.groupby(df["subject"]).mean()
    return table


def summary(df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Mean over people, so nobody counts more for wearing the sensor longer."""
    rows = {}
    for m in methods:
        table = by_person_and_activity(df, m)
        rows[m] = table.mean()
        rows[f"{m} (spread between people)"] = table.std()
    return pd.DataFrame(rows).T
