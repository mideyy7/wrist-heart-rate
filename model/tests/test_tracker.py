import numpy as np

from whr import _dsp, reference, spectrum


def bump(centre, width=4.0):
    return np.exp(-0.5 * ((spectrum.BPM - centre) / width) ** 2)


def test_spectrum_matches_python():
    x = np.random.default_rng(0).normal(size=(20, 128))
    want = spectrum.power(x, 16)
    assert np.max(np.abs(_dsp.power(x, 16) - want) / want.max()) < 1e-5


def test_tracker_matches_python():
    evidence = np.random.default_rng(0).gamma(0.3, size=(200, 211))
    for got, want in zip(_dsp.track(evidence), reference.track(evidence)):
        assert np.allclose(got, want, atol=1e-9)


def test_a_sudden_jump_is_not_believed_at_once():
    evidence = np.array([bump(70)] * 30 + [bump(150)] + [bump(70)] * 5)
    bpm, _ = _dsp.track(evidence)
    assert abs(bpm[30] - 70) < 10


def test_a_real_climb_is_followed():
    truth = np.linspace(70, 150, 80)
    bpm, _ = _dsp.track(np.array([bump(v) for v in truth]))
    assert np.max(np.abs(bpm[5:] - truth[5:])) < 6


def test_only_past_readings_are_used():
    evidence = np.random.default_rng(2).gamma(0.3, size=(60, 211))
    assert np.array_equal(_dsp.track(evidence)[0][:40], _dsp.track(evidence[:40])[0])


def test_noise_lowers_confidence():
    noise = np.random.default_rng(3).gamma(1.0, size=(30, 211))
    _, confidence = _dsp.track(np.vstack([[bump(80)] * 30, noise]))
    assert confidence[29] > 0.8 and confidence[-1] < confidence[29] - 0.2
