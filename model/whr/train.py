"""Train on everyone except one person, then test on that person.

Of the fourteen others, two decide when to stop training and which tracker
settings to use. The test person's data is never used for any choice.
"""

from __future__ import annotations

import argparse
import time
from itertools import product

import numpy as np
import torch
from torch.nn import functional as F

from . import _dsp, config
from .classical import filtered
from .network import FusionNet, soft_target
from .prepare import load_aligned
from .tuning import per_person
from .windows import windows

MODEL_DIR = config.ROOT / "data" / "models"
# Every fold in milestone 2 chose this without its test person.
NLMS = (32, 0.1, 1.0)
TRACK = list(product((1.5, 2.5, 4.0), (0.05, 0.1, 0.2, 0.4, 0.8), (0.01, 0.1), (1e-6, 1e-4)))


def features(subject):
    a = load_aligned(subject)
    slow = filtered(a)
    cleaned = _dsp.remove_movement(slow.light, slow.motion, *NLMS)
    x = np.column_stack([slow.light, cleaned, slow.motion]).astype(np.float32)
    x = windows(x, config.SLOW_HZ)[: len(a.truth)].transpose(0, 2, 1).copy()
    return x, a.truth.astype(np.float32)


def held_out(subject):
    """Two validation people, rotating so that everyone serves twice."""
    order = list(config.SUBJECTS)
    i = order.index(subject)
    return order[(i + 5) % 15], order[(i + 10) % 15]


@torch.no_grad()
def predict(net, x, device, batch=4096):
    net.eval()
    parts = [torch.softmax(net(b.to(device)), 1).cpu() for b in torch.from_numpy(x).split(batch)]
    return torch.cat(parts).numpy().astype(np.float64)


def tracked_error(p, truth, setting):
    return np.mean(np.abs(_dsp.track(p, *setting)[0] - truth))


def peak_error(p, truth):
    return np.mean(np.abs(config.BPM_MIN + p.argmax(1) - truth))


def train_fold(subject, data, device, epochs=16, batch=512, seed=0):
    torch.manual_seed(seed)
    val = held_out(subject)
    people = [s for s in config.SUBJECTS if s != subject and s not in val]
    x = torch.from_numpy(np.concatenate([data[s][0] for s in people])).to(device)
    y = torch.from_numpy(np.concatenate([data[s][1] for s in people])).to(device)
    net = FusionNet().to(device)
    # Neighbouring windows share 6 of their 8 seconds, so half are enough per pass.
    per_epoch = len(x) // batch // 2
    steps = epochs * per_epoch
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    best, best_state = np.inf, None
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(x), device=device)
        for i in range(per_epoch):
            pick = order[i * batch : (i + 1) * batch]
            loss = F.cross_entropy(net(x[pick]), soft_target(y[pick]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
        score = np.mean(
            [peak_error(predict(net, data[v][0][::3], device), data[v][1][::3]) for v in val]
        )
        if score < best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    val_p = [predict(net, data[v][0], device) for v in val]
    errors = [
        np.mean([tracked_error(p, data[v][1], t) for p, v in zip(val_p, val)]) for t in TRACK
    ]
    return net.cpu(), TRACK[int(np.argmin(errors))], best


def load_fold(subject):
    """The model and tracker settings that never saw this person."""
    saved = torch.load(MODEL_DIR / f"S{subject}.pt", weights_only=True)
    net = FusionNet()
    net.load_state_dict(saved["state"])
    return net.eval(), tuple(saved["track"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, nargs="*", default=list(config.SUBJECTS))
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    data = per_person(features)
    for s in args.subjects:
        start = time.time()
        net, setting, val_error = train_fold(s, data, device, args.epochs)
        x, truth = data[s]
        p = predict(net, x, "cpu")
        saved = {"state": net.state_dict(), "track": setting, "val": held_out(s)}
        torch.save(saved, MODEL_DIR / f"S{s}.pt")
        np.save(MODEL_DIR / f"S{s}_probabilities.npy", p.astype(np.float32))
        print(
            f"S{s}: val {val_error:.2f} test peak {peak_error(p, truth):.2f} "
            f"tracked {tracked_error(p, truth, setting):.2f} {setting} {time.time() - start:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
