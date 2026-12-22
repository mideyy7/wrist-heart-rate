import numpy as np
import pytest

from whr import _dsp
from whr.reference import remove_movement


def scene(seconds=120, heart_hz=1.9, step_hz=1.3, rate=64):
    t = np.arange(0, seconds, 1 / rate)
    rng = np.random.default_rng(1)
    heart = np.sin(2 * np.pi * heart_hz * t)
    swing = np.sin(2 * np.pi * step_hz * t)
    motion = np.stack([0.4 * swing, 0.2 * np.roll(swing, 5), 0.1 * np.roll(swing, 9)], 1)
    motion += rng.normal(scale=0.01, size=motion.shape)
    return heart, heart + 6 * np.roll(swing, 3), motion


@pytest.mark.parametrize("taps,step", [(8, 0.005), (16, 0.01), (32, 0.1)])
def test_matches_python(taps, step):
    _, light, motion = scene(20)
    fast = _dsp.remove_movement(light, motion, taps, step, 1e-3)
    assert np.max(np.abs(fast - remove_movement(light, motion, taps, step, 1e-3))) < 1e-9


def test_removes_movement_and_keeps_the_heartbeat():
    heart, light, motion = scene()
    cleaned = _dsp.remove_movement(light, motion, 16, 0.01, 1e-3)[64 * 60 :]
    kept = heart[64 * 60 :]
    assert np.std(cleaned - kept) < 0.2 * np.std(kept)


def test_does_nothing_when_the_arm_is_still():
    heart, _, motion = scene()
    assert np.array_equal(_dsp.remove_movement(heart, np.zeros_like(motion)), heart)
