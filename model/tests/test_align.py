import numpy as np

from whr.align import align, to_grid


def test_two_rates_line_up_on_one_clock():
    light_t = np.arange(0, 10, 1 / 64)
    motion_t = np.arange(0, 10, 1 / 32)
    wave = lambda t: np.sin(2 * np.pi * 1.5 * t)
    motion = np.stack([wave(motion_t)] * 3, axis=1)
    _, light, moved, light_ok, motion_ok = align(light_t, wave(light_t), motion_t, motion, 64)
    assert light_ok.all() and motion_ok.all()
    assert np.max(np.abs(light - moved[:, 0])) < 0.02


def test_offset_clocks_start_at_the_shared_time():
    grid, *_ = align(
        np.arange(0, 5, 1 / 64), np.zeros(320), 1 + np.arange(0, 5, 1 / 32), np.zeros((160, 3)), 64
    )
    assert grid[0] == 1.0
    assert grid[-1] <= 5.0


def test_gap_is_marked_and_not_filled():
    t = np.arange(0, 4, 1 / 64)
    keep = (t < 1) | (t >= 2)
    grid = np.arange(0, 3.5, 1 / 64)
    out, valid = to_grid(t[keep], t[keep], grid, 2.5 / 64)
    missing = (grid > t[t < 1][-1]) & (grid < 2)
    assert not valid[missing].any()
    assert valid[~missing].all()
    # Held at the last seen value rather than drawn as a line across the gap.
    assert np.allclose(out[missing], t[t < 1][-1])


def test_one_lost_sample_is_bridged():
    t = np.delete(np.arange(0, 2, 1 / 64), 50)
    _, valid = to_grid(t, t, np.arange(0, 1.9, 1 / 64), 2.5 / 64)
    assert valid.all()
