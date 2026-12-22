import numpy as np
import pytest

from whr.spectrum import power, strongest
from whr.windows import window_activity, window_count, windows


@pytest.mark.parametrize("bpm", [45, 72, 118, 180, 230])
def test_finds_the_rate_of_a_clean_tone(bpm):
    t = np.arange(0, 20, 1 / 64)
    cut = windows(5 + np.sin(2 * np.pi * bpm / 60 * t), 64)
    assert np.all(np.abs(strongest(power(cut, 64)) - bpm) <= 1)


def test_windows_start_every_two_seconds():
    x = np.arange(64 * 20)
    cut = windows(x, 64)
    assert len(cut) == window_count(len(x), 64) == 7
    assert cut[3, 0] == 3 * 128


def test_window_with_a_change_of_activity_is_a_transition():
    activity = np.repeat([1, 7], 4 * 12)
    assert window_activity(activity, 9).tolist() == [1, 1, 1, 0, 0, 0, 7, 7, 7]
