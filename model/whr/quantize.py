"""Store the model's weights in 8 bits and measure what that costs.

Run with the export environment: .venv-export/bin/python -m whr.quantize
"""

from __future__ import annotations

import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import litert_torch
import numpy as np
import pandas as pd
import torch
from litert_quantizer import quantizer, recipe

from . import _dsp, config
from .export import ASSETS, SUBJECT, run_litert
from .network import CHANNELS, SAMPLES, Probabilities
from .train import features, load_fold


def to_8_bit(source: Path, target: Path) -> None:
    """Weights become 8-bit. Values passed between layers stay 32-bit."""
    q = quantizer.Quantizer(str(source))
    q.load_quantization_recipe(recipe.dynamic_wi8_afp32())
    target.write_bytes(q.quantize().quantized_model)


def fold(subject):
    torch.set_num_threads(1)
    net, track = load_fold(subject)
    x, truth = features(subject)
    with tempfile.TemporaryDirectory() as folder:
        full, small = Path(folder, "32.tflite"), Path(folder, "8.tflite")
        example = (torch.zeros(1, CHANNELS, SAMPLES),)
        litert_torch.convert(Probabilities(net).eval(), example).export(str(full))
        to_8_bit(full, small)
        row = {"subject": subject}
        for bits, path in ((32, full), (8, small)):
            bpm, _ = _dsp.track(run_litert(path, x).astype(np.float64), *track)
            row[f"error_{bits}_bit"] = np.mean(np.abs(bpm - truth))
            row[f"kb_{bits}_bit"] = path.stat().st_size / 1024
    return row


def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        table = pd.DataFrame(pool.map(fold, config.SUBJECTS))
    table.round(3).to_csv(config.RESULTS_DIR / "07_8_bit_error.csv", index=False)
    print(table.round(2).to_string())
    print(table.mean().round(3).to_string())
    to_8_bit(ASSETS / "fusion.tflite", ASSETS / "fusion_8bit.tflite")
    print("replayed person:", SUBJECT)


if __name__ == "__main__":
    main()
