import torch

from whr.network import FusionNet, Probabilities, Spectrum, soft_target


def test_probabilities_cover_every_heart_rate():
    p = Probabilities(FusionNet().eval())(torch.randn(3, 5, 128))
    assert p.shape == (3, 211)
    assert torch.allclose(p.sum(1), torch.ones(3), atol=1e-5)


def test_light_brightness_does_not_matter():
    net = FusionNet().eval()
    x = torch.randn(2, 5, 128) * 10
    louder = x.clone()
    louder[:, :2] *= 7
    assert torch.allclose(net(x), net(louder), atol=1e-3)


def test_spectrum_peaks_at_the_tone():
    t = torch.arange(128) / 16
    x = torch.sin(2 * torch.pi * 1.5 * t).repeat(1, 5, 1)
    p = Spectrum()(x)
    assert 30 + 2 * p[0, 0].argmax().item() == 90
    assert abs(30 + 2 * p[0, 5].argmax().item() - 45) <= 1


def test_target_is_centred_on_the_truth():
    assert (soft_target(torch.tensor([72.0])).argmax() + 30).item() == 72


def test_model_is_small():
    assert sum(p.numel() for p in FusionNet().parameters()) < 30_000
