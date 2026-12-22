import numpy as np
from scipy import signal

from whr import _dsp


def reference(x, rate):
    sos = np.vstack(
        [
            signal.butter(2, 0.5, "high", fs=rate, output="sos"),
            signal.butter(4, 4.0, "low", fs=rate, output="sos"),
        ]
    )
    return signal.sosfilt(sos, x, zi=signal.sosfilt_zi(sos) * x[0])[0]


def test_matches_scipy():
    rng = np.random.default_rng(0)
    for rate in (16, 32, 64):
        x = 3 + np.cumsum(rng.normal(size=5000)) * 0.1
        assert np.max(np.abs(_dsp.band_pass(x, rate) - reference(x, rate))) < 1e-9


def test_constant_input_gives_silence_from_the_first_sample():
    assert np.max(np.abs(_dsp.band_pass(np.full(500, 9.81), 64))) < 1e-9


def test_keeps_heart_rates_and_drops_the_rest():
    t = np.arange(0, 60, 1 / 64)
    gain = lambda hz: np.std(_dsp.band_pass(np.sin(2 * np.pi * hz * t), 64)[640:]) * np.sqrt(2)
    assert gain(1.0) > 0.9 and gain(2.5) > 0.9
    assert gain(0.1) < 0.05 and gain(10.0) < 0.05
