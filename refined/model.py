"""Offline, reference- or detected-peak inference with a frozen S decision."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ecg.data import SYMBOL, TARGET, annotations, bandpass, detect, signal_from_header
from paper.zhang_train import factory

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CLASSES = list("NSVFQ")


def views(root, rec, automatic=False):
    first = signal_from_header(root, rec)[0]
    if automatic:
        peaks = detect(first)
        labels = np.full(len(peaks), -1)
    else:
        peaks, labels = (
            np.array(
                [
                    (p, TARGET[SYMBOL[c]])
                    for p, c in annotations(root / f"{rec}.atr")
                    if SYMBOL.get(c) in TARGET
                ],
                dtype=int,
            )
            .reshape(-1, 2)
            .T
        )
    if len(peaks) <= 9:
        return {
            "x": np.empty((0, 3, 128), dtype="f4"),
            "w": np.empty((0, 6, 120), dtype="f4"),
            "a": np.empty((0, 91), dtype="f4"),
            "p": peaks[:0],
            "y": labels[:0],
            "rec": np.empty(0, dtype=int),
        }
    pre = np.r_[0.0, np.diff(peaks)]
    cs = pre.cumsum()
    ids = np.arange(9, len(peaks))
    ids = ids[
        (peaks[ids] + 100 <= len(first)) & (peaks[ids] + 100 > peaks[ids - 1] + 50)
    ]
    past = np.maximum(ids - 10, 1)
    near = (cs[ids - 1] - cs[past - 1]) / (ids - past)
    x = np.zeros((len(ids), 3, 128), dtype="f4")
    for row, i in enumerate(ids):
        seg = first[peaks[i - 1] + 50 : peaks[i] + 100]
        w = np.interp(np.linspace(0, len(seg) - 1, 128), np.arange(len(seg)), seg)
        x[row, 0] = w - w.mean()
    x[:, 1, :] = (pre[ids] / pre[1:].mean())[:, None]
    x[:, 2, :] = (pre[ids] / near)[:, None]
    last = np.clip(np.arange(len(peaks))[:, None] - np.arange(1, 25), 0, len(peaks) - 1)
    rr = np.maximum(np.median(pre[last], axis=1), 50)
    regular = abs(np.log(np.maximum(pre[last], 50) / rr[:, None]))
    candidates = np.take_along_axis(
        last, np.argsort(regular, axis=1, kind="stable")[:, :9], axis=1
    )
    following = np.r_[pre[1:], pre[-1]]
    timing = np.column_stack(
        (
            pre / 360,
            following / 360,
            pre / rr,
            following / rr,
            (pre + following) / rr,
            np.std(pre[last], axis=1) / rr,
            pre / np.maximum(following, 50),
        )
    )
    sigs = []
    features = [timing]
    for signal in (first, signal_from_header(root, rec, alternate=True)[0]):
        w = bandpass(signal)[
            np.clip(peaks[:, None] + np.arange(-90, 150, 2), 0, len(signal) - 1)
        ]
        w -= np.median(w[:, :15], axis=1, keepdims=True)
        template = np.median(w[candidates], axis=1)
        scale = np.maximum(np.ptp(template[:, 31:64], axis=1), 0.20)[:, None]
        wave = w / scale
        t = template / scale
        sigs.extend([wave, t, wave - t])
        for a, b in [(5, 30), (30, 43), (40, 52), (48, 65), (30, 65), (65, 110)]:
            v = wave[:, a:b]
            ref = t[:, a:b]
            delta = v - ref
            features.extend(
                z[:, None]
                for z in [
                    v.max(1),
                    v.min(1),
                    abs(delta).mean(1),
                    delta.mean(1),
                    np.linalg.norm(v, axis=1)
                    / np.maximum(np.linalg.norm(ref, axis=1), 0.15),
                    np.sum(v * ref, axis=1)
                    / np.maximum(
                        np.linalg.norm(ref, axis=1) * np.linalg.norm(v, axis=1), 0.01
                    ),
                    abs(np.diff(v, axis=1)).max(1),
                ]
            )
    morph = np.stack(sigs, axis=1)
    desc = np.column_stack(features)
    return {
        "x": x,
        "w": np.clip(morph[ids], -10, 10).astype("f4"),
        "a": np.clip(desc[ids], -12, 12).astype("f4"),
        "p": peaks[ids],
        "y": labels[ids],
        "rec": np.full(len(ids), rec),
    }


class ShapeNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, 16, 7, stride=2, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 24, 5, stride=2, padding=2),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Conv1d(24, 32, 5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(6),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 6 + 7, 48), nn.ReLU(), nn.Dropout(0.10), nn.Linear(48, 5)
        )

    def forward(self, w, a):
        return self.head(torch.cat([self.layers(w), a[:, :7]], 1))


def infer(net, *arrays):
    net.eval()
    with torch.no_grad():
        return torch.cat(
            [
                net(*(torch.from_numpy(a[i : i + 256]) for a in arrays)).softmax(1)
                for i in range(0, len(arrays[0]), 256)
            ]
        ).numpy()


def encoder(path):
    m = factory()()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return m.eval()
