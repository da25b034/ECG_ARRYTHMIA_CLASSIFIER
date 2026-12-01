"""Paper-inspired 1D CNN, DS1 preprocessing and metrics."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from ecg.data import CLASSES, DS1, SYMBOL, TARGET, annotations, signal_from_header


def recording(root, r, resample="linear", warmup=1):
    x, _ = signal_from_header(root, r)
    events = [
        (p, TARGET[SYMBOL[c]])
        for p, c in annotations(Path(root) / f"{r}.atr")
        if SYMBOL.get(c) in TARGET
    ]
    p, y = np.asarray(events).T
    gap = np.diff(p).astype(float)
    prev = np.r_[0, gap]
    means = np.cumsum(prev)
    rows = []
    inds = []
    for i in range(warmup, len(p)):
        a = p[i - 1] + 50
        b = p[i] + 100
        if b > len(x) or b <= a:
            continue
        segment = x[a:b]
        if resample == "fft":
            from scipy.signal import resample as fourier

            wave = fourier(segment, 128)
        else:
            wave = np.interp(
                np.linspace(0, len(segment) - 1, 128), np.arange(len(segment)), segment
            )
        # For fewer than ten preceding pre-RRs, use the available prefix.
        start = max(i - 10, 1)
        near = (means[i - 1] - means[start - 1]) / (i - start) if i > start else prev[i]
        rows.append(
            np.stack(
                [
                    wave - wave.mean(),
                    np.full(128, prev[i] / gap.mean()),
                    np.full(128, prev[i] / near),
                ]
            )
        )
        inds.append(i)
    return {
        "x": np.asarray(rows, dtype="f4"),
        "y": y[inds],
        "rec": np.full(len(inds), r),
        "p": p[inds],
    }


def factory():
    import torch
    from torch import nn

    class Attention(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.channel = nn.Sequential(
                nn.Linear(c, max(4, c // 8)), nn.ReLU(), nn.Linear(max(4, c // 8), c)
            )
            self.temporal = nn.Conv1d(2, 1, 7, padding=3)

        def forward(self, x):
            x = (
                x
                * torch.sigmoid(self.channel(x.mean(-1)) + self.channel(x.amax(-1)))[
                    :, :, None
                ]
            )
            z = torch.stack([x.mean(1), x.amax(1)], dim=1)
            return x * torch.sigmoid(self.temporal(z))

    class Residual(nn.Module):
        def __init__(self, a, b, s, attention):
            super().__init__()
            self.branch = nn.Sequential(
                nn.Conv1d(a, b, 3, stride=s, padding=1, bias=False),
                nn.BatchNorm1d(b),
                nn.ReLU(),
                nn.Conv1d(b, b, 3, padding=3, dilation=3, bias=False),
                nn.BatchNorm1d(b),
            )
            self.short = (
                nn.Sequential(
                    nn.AvgPool1d(s, ceil_mode=True), nn.Conv1d(a, b, 1, bias=False)
                )
                if s != 1 or a != b
                else nn.Identity()
            )
            self.att = Attention(b) if attention else nn.Identity()

        def forward(self, x):
            return self.att(torch.relu(self.branch(x) + self.short(x)))

    def make(attention=True):
        return nn.Sequential(
            nn.Conv1d(3, 16, 3, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            Residual(16, 16, 1, attention),
            Residual(16, 64, 2, attention),
            Residual(64, 64, 2, attention),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 5),
        )

    return make


def score(y, p):
    pr, re, f, n = precision_recall_fscore_support(
        y, p, labels=range(5), zero_division=0
    )
    d = {
        "accuracy": float((y == p).mean()),
        "macro5": float(f.mean()),
        "pat_f1": float(f[[1, 2]].mean()),
    }
    for i, c in enumerate(CLASSES):
        d.update(
            {
                c + "_precision": pr[i],
                c + "_recall": re[i],
                c + "_f1": f[i],
                c + "_support": int(n[i]),
            }
        )
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    parts = [recording(args.raw, record, warmup=9) for record in DS1]
    np.savez(
        args.out / "ds1.npz",
        **{key: np.concatenate([part[key] for part in parts]) for key in parts[0]},
    )


if __name__ == "__main__":
    main()
