"""Turn the PPG-DaLiA pickles into small per-person files.

Only the wrist light and motion signals, the activity labels and the ECG heart
rate are kept. The 700 Hz chest recordings are dropped.
"""

from __future__ import annotations

import io
import pickle
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Pickles can run code, so refuse everything except plain numpy data."""

    _ALLOWED = {
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("_codecs", "encode"),
    }

    def find_class(self, module, name):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        return super().find_class(module, name)


@dataclass(frozen=True)
class Recording:
    subject: int
    light: np.ndarray  # (n,) at 64 Hz
    motion: np.ndarray  # (m, 3) in g at 32 Hz
    activity: np.ndarray  # (k,) at 4 Hz
    heart_rate: np.ndarray  # (w,) ECG bpm, 8 s windows every 2 s


def parse(raw: dict, subject: int) -> Recording:
    wrist = raw["signal"]["wrist"]
    return Recording(
        subject=subject,
        light=np.asarray(wrist["BVP"], np.float32).reshape(-1),
        motion=np.asarray(wrist["ACC"], np.float32).reshape(-1, 3),
        activity=np.asarray(raw["activity"]).reshape(-1).astype(np.int8),
        heart_rate=np.asarray(raw["label"], np.float32).reshape(-1),
    )


def _open_inner(archive: Path):
    outer = zipfile.ZipFile(archive)
    nested = [n for n in outer.namelist() if n.endswith(".zip")]
    if not nested:
        return outer
    return zipfile.ZipFile(outer.open(nested[0]))


def build_cache(archive: Path = config.RAW_DIR / "ppg_dalia.zip") -> None:
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with _open_inner(archive) as data:
        for subject in config.SUBJECTS:
            target = config.CACHE_DIR / f"S{subject}.npz"
            if target.exists():
                continue
            name = next(n for n in data.namelist() if n.endswith(f"/S{subject}.pkl"))
            raw = _NumpyOnlyUnpickler(io.BytesIO(data.read(name)), encoding="latin1").load()
            rec = parse(raw, subject)
            np.savez(
                target,
                light=rec.light,
                motion=rec.motion,
                activity=rec.activity,
                heart_rate=rec.heart_rate,
            )
            print(f"S{subject}: {len(rec.light) / config.LIGHT_HZ / 60:.0f} min")


def load(subject: int) -> Recording:
    with np.load(config.CACHE_DIR / f"S{subject}.npz") as f:
        return Recording(subject, f["light"], f["motion"], f["activity"], f["heart_rate"])


if __name__ == "__main__":
    build_cache()
