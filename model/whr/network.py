"""The fusion model: 8 s of light and motion in, a probability per heart rate out."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import config
from .spectrum import BPM

CHANNELS = 5  # filtered light, cleaned light, motion x, y, z
SAMPLES = int(config.WINDOW_S * config.SLOW_HZ)
BINS = len(BPM)
# An 8 s window cannot separate rates closer than a few bpm, so the network
# works every 2 bpm and only its output is drawn at 1 bpm.
COARSE = BPM[::2]


class Spectrum(nn.Module):
    """Power at each heart rate and at twice each heart rate (its harmonic)."""

    def __init__(self):
        super().__init__()
        t = np.arange(SAMPLES) / config.SLOW_HZ
        hz = np.concatenate([COARSE, 2 * COARSE]) / 60.0
        taper = np.hanning(SAMPLES) / SAMPLES * 4
        angle = 2 * np.pi * t[:, None] * hz[None]
        self.register_buffer("cos", torch.tensor(taper[:, None] * np.cos(angle), dtype=torch.float32))
        self.register_buffer("sin", torch.tensor(taper[:, None] * np.sin(angle), dtype=torch.float32))

    def forward(self, x):
        p = torch.matmul(x, self.cos) ** 2 + torch.matmul(x, self.sin) ** 2
        return torch.cat([p[..., : len(COARSE)], p[..., len(COARSE) :]], dim=1)


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 7, padding=3 * dilation, dilation=dilation),
            nn.ReLU(),
            nn.Conv1d(width, width, 1),
        )
        self.norm = nn.BatchNorm1d(width)

    def forward(self, x):
        return torch.relu(x + self.norm(self.net(x)))


class FusionNet(nn.Module):
    """Slides one small detector along heart rates, so it learns what a heartbeat
    looks like beside movement rather than which heart rates are common."""

    def __init__(self, width=24, dropout=0.1):
        super().__init__()
        self.spectrum = Spectrum()
        self.enter = nn.Conv1d(2 * CHANNELS, width, 5, padding=2)
        self.blocks = nn.Sequential(*[Block(width, d) for d in (1, 2, 4, 8)])
        self.leave = nn.Sequential(nn.Dropout(dropout), nn.Conv1d(width, 1, 1))
        fine = np.stack([np.interp(BPM, COARSE, row) for row in np.eye(len(COARSE))])
        self.register_buffer("fine", torch.tensor(fine, dtype=torch.float32))

    def forward(self, x):
        """x: (batch, 5, 128). Light is scaled per window, motion stays in g."""
        x = x - x.mean(dim=2, keepdim=True)
        light = x[:, :2]
        light = light / torch.sqrt((light[:, :1] ** 2).mean(dim=2, keepdim=True) + 1e-6)
        x = torch.cat([light, 10.0 * x[:, 2:]], dim=1)
        z = torch.log(self.spectrum(x) + 1e-3)
        return torch.matmul(self.leave(self.blocks(self.enter(z))).squeeze(1), self.fine)


class Probabilities(nn.Module):
    """What ships to the device: logits turned into probabilities."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.softmax(self.net(x), dim=1)


def soft_target(truth: torch.Tensor, width_bpm: float = 2.0) -> torch.Tensor:
    """A narrow bump around the true heart rate, so near misses cost less."""
    bins = torch.arange(config.BPM_MIN, config.BPM_MAX + 1, device=truth.device)
    return torch.softmax(-0.5 * ((bins - truth[:, None]) / width_bpm) ** 2, dim=1)
