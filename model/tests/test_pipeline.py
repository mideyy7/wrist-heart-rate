import numpy as np

from whr import _dsp
from whr.align import align
from whr.windows import windows

SETTINGS = dict(taps=32, step=0.6, floor=3.0)
TRACK = dict(drift=2.5, trust=0.4, doubt=0.4, jump=1e-4)


def recording(seconds=90, bpm=84):
    rng = np.random.default_rng(4)
    light_t, motion_t = np.arange(0, seconds, 1 / 64), np.arange(0, seconds, 1 / 32)
    swing = lambda t: np.sin(2 * np.pi * 1.8 * t)
    light = 40 * np.sin(2 * np.pi * bpm / 60 * light_t) + 60 * swing(light_t - 0.1)
    light += rng.normal(scale=5, size=len(light))
    motion = np.outer(swing(motion_t), [0.5, 0.3, 0.1]) + [0, 0, 1]
    return light_t, light, motion_t, motion


def test_streaming_equals_stage_by_stage():
    light_t, light, motion_t, motion = recording()
    got = _dsp.stream(light_t, light, motion_t, motion, **SETTINGS, **TRACK)
    _, x, m, _, _ = align(light_t, light, motion_t, motion, 64)
    x = _dsp.band_pass(x, 64)[::4]
    m = np.stack([_dsp.band_pass(m[:, i], 64)[::4] for i in range(3)], 1)
    power = _dsp.power(windows(_dsp.remove_movement(x, m, **SETTINGS), 16), 16)
    bpm, confidence = _dsp.track(power, **TRACK)
    assert len(got) == len(bpm)
    assert np.allclose(got[:, 1], bpm)
    assert np.allclose(got[:, 2], confidence, atol=1e-9)


def test_finds_the_heart_and_not_the_steps():
    got = _dsp.stream(*recording())
    assert np.all(np.abs(got[-10:, 1] - 84) <= 3)


def test_missing_light_is_reported_and_lowers_confidence():
    light_t, light, motion_t, motion = recording()
    keep = (light_t < 50) | (light_t > 70)
    got = _dsp.stream(light_t[keep], light[keep], motion_t, motion)
    lost = (got[:, 0] > 55) & (got[:, 0] < 70)
    assert not got[lost, 4].any()
    assert got[lost, 2][-1] < got[got[:, 0] < 50, 2][-1]
    assert got[-1, 4] == 1
