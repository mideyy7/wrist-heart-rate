"""Choose settings for each person using only the other fourteen."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config


def per_person(work, jobs=None):
    """Run `work(subject)` for everyone, leaving the computer some room."""
    with ProcessPoolExecutor(max_workers=jobs or max(1, (os.cpu_count() or 2) - 3)) as pool:
        return dict(zip(config.SUBJECTS, pool.map(work, config.SUBJECTS)))


def leave_one_out_choice(errors: dict[int, np.ndarray]) -> dict[int, int]:
    """errors[subject][setting] -> best setting for each person, chosen without them."""
    table = np.array([errors[s] for s in config.SUBJECTS])
    total = table.sum(axis=0)
    return {s: int(np.argmin(total - table[i])) for i, s in enumerate(config.SUBJECTS)}
