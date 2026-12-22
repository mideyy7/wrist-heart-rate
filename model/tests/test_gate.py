import numpy as np

from whr import _dsp


def scene(still_from=60, seconds=300):
    light_t, motion_t = np.arange(0, seconds, 1 / 64), np.arange(0, seconds, 1 / 32)
    light = 40 * np.sin(2 * np.pi * 1.2 * light_t)
    swing = 0.4 * np.sin(2 * np.pi * 1.8 * motion_t) * (motion_t < still_from)
    return light_t, light, motion_t, np.outer(swing, [1, 1, 0]) + [0, 0, 1]


def test_light_stays_on_without_a_gate():
    _, usable, on = _dsp.replay(*scene())
    assert on == 1.0 and usable.all()


def test_light_stays_on_while_moving():
    _, usable, on = _dsp.replay(*scene(still_from=300), still_g=0.05)
    assert on == 1.0 and usable.all()


def test_light_is_used_less_when_still():
    _, usable, on = _dsp.replay(*scene(), still_g=0.05, period_s=60)
    # 60 s of movement plus four 10 s bursts, out of 300 s.
    assert 0.3 < on < 0.4
    assert usable[:26].all()


def test_every_burst_gives_at_least_one_reading():
    _, usable, _ = _dsp.replay(*scene(still_from=0, seconds=600), still_g=0.05, period_s=60)
    starts = np.flatnonzero(np.diff(usable.astype(int)) == 1)
    assert len(starts) >= 9


def test_windows_after_a_break_match_an_uninterrupted_signal():
    x, usable, _ = _dsp.replay(*scene(still_from=0), still_g=0.05, period_s=60)
    full, _, _ = _dsp.replay(*scene(still_from=0))
    later = np.flatnonzero(usable)[-1]
    a, b = x[later, 0, 64:], full[later, 0, 64:]
    assert np.corrcoef(a, b)[0, 1] > 0.98
