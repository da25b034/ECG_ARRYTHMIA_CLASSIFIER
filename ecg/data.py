"""MIT-BIH binary reading, lead selection, features and deterministic subject folds."""

from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

DS1 = [
    101,
    106,
    108,
    109,
    112,
    114,
    115,
    116,
    118,
    119,
    122,
    124,
    201,
    203,
    205,
    207,
    208,
    209,
    215,
    220,
    223,
    230,
]
DS2 = [
    100,
    103,
    105,
    111,
    113,
    117,
    121,
    123,
    200,
    202,
    210,
    212,
    213,
    214,
    219,
    221,
    222,
    228,
    231,
    232,
    233,
    234,
]
# Assigned once by record, without looking at model outputs. All 22 DS1 subjects appear once.
FOLDS = [
    [101, 109, 114, 203, 209, 215],
    [106, 112, 118, 124, 208],
    [108, 115, 119, 201, 220],
    [116, 122, 205, 207, 223, 230],
]
CLASSES = np.array(list("NSVFQ"))
SYMBOL = {
    1: "N",
    2: "L",
    3: "R",
    4: "a",
    5: "V",
    6: "F",
    7: "J",
    8: "A",
    9: "S",
    10: "E",
    11: "j",
    12: "/",
    13: "Q",
    25: "B",
    30: "?",
    34: "e",
    35: "n",
    38: "f",
    41: "r",
}
TARGET = {
    c: i for i, chars in enumerate(("NLRej", "AaJS", "VE", "F", "/fQ")) for c in chars
}
FS = 360
LEFT, RIGHT = 108, 162


def subject(record):
    return 201 if int(record) == 202 else int(record)


def signal_from_header(root, record, alternate=False):
    base = Path(root) / str(record)
    lines = [
        s.split()
        for s in base.with_suffix(".hea").read_text().splitlines()
        if s and not s.startswith("#")
    ]
    assert int(lines[0][2]) == FS and int(lines[0][1]) == 2
    channel = [v[-1] for v in lines[1:3]].index("MLII")
    if alternate:
        channel = 1 - channel
    spec = lines[channel + 1]
    assert spec[1] == "212"
    raw = np.fromfile(base.with_suffix(".dat"), "u1").reshape(-1, 3).astype("i4")
    bits = (
        raw[:, 0] + ((raw[:, 1] & 15) << 8)
        if channel == 0
        else raw[:, 2] + ((raw[:, 1] >> 4) << 8)
    )
    bits[bits >= 2048] -= 4096
    return (bits - int(spec[4])) / float(spec[2]), channel


def annotation_events(path):
    data = Path(path).read_bytes()
    pos, t, out = 0, 0, []
    while pos + 2 <= len(data):
        word = int.from_bytes(data[pos : pos + 2], "little")
        pos += 2
        if word == 0:
            break
        code, diff = word >> 10, word & 1023
        if code == 59:
            t += int.from_bytes(
                data[pos + 2 : pos + 4] + data[pos : pos + 2], "little", signed=True
            )
            pos += 4
        elif code == 63:
            if out:
                out[-1][2] = (
                    data[pos : pos + diff]
                    .decode("ascii", errors="replace")
                    .strip("\x00 ")
                )
            pos += diff + (diff % 2)
        elif code not in (60, 61, 62):
            t += diff
            out.append([t, code, ""])
    return out


def annotations(path):
    return [(t, c) for t, c, _ in annotation_events(path)]


def bandpass(x, lo=0.5, hi=40):
    return sosfiltfilt(butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos"), x)


def detect(x):
    """Offline energy detector with local adaptive thresholds and peak refinement."""
    qrs = bandpass(x, 6, 24)
    energy = np.convolve(
        np.diff(qrs, prepend=qrs[0]) ** 2, np.ones(29) / 29, mode="same"
    )
    centers = np.arange(0, len(x), 360)
    threshold = np.array(
        [np.quantile(energy[max(0, k - 900) : k + 901], 0.96) * 0.13 for k in centers]
    )
    cand, _ = find_peaks(
        energy, height=np.interp(np.arange(len(x)), centers, threshold), distance=72
    )
    peaks = []
    for c in cand:
        a, b = max(0, c - 25), min(len(x), c + 26)
        p = a + np.argmax(abs(qrs[a:b]))
        if peaks and p - peaks[-1] < 65:
            if abs(qrs[p]) > abs(qrs[peaks[-1]]):
                peaks[-1] = p
        else:
            peaks.append(p)
    return np.array(peaks, dtype=int)


def features(filtered, peaks):
    """All auxiliary templates are constructed without labels, within one record."""
    p = np.asarray(peaks)
    if len(p) < 2:
        raise ValueError("At least two peaks required")
    segments = filtered[
        np.clip(p[:, None] + np.arange(-LEFT, RIGHT), 0, len(filtered) - 1)
    ]
    valid = (p >= LEFT) & (p + RIGHT <= len(filtered))
    delay = np.diff(p) / FS
    prev = np.r_[delay[0], delay]
    nxt = np.r_[delay, delay[-1]]
    idx = np.arange(len(p))
    history = prev[np.maximum(idx[:, None] - np.arange(1, 17), 0)]
    med = np.maximum(np.median(history, axis=1), 0.15)
    rr = [
        prev,
        nxt,
        prev / med,
        nxt / med,
        prev / np.maximum(nxt, 0.15),
        (prev + nxt) / (2 * med),
        med,
        np.median(abs(history - med[:, None]), axis=1) / med,
        prev / np.maximum(history[:, 0], 0.15),
        history[:, 0] / med,
        history[:, 1] / med,
        np.minimum(idx, 16) / 16,
        (idx == 0).astype(float),
        (idx == len(p) - 1).astype(float),
    ]
    # Fix amplitude offset and preserve millivolts and normalized shape as separate signals.
    wave = segments - np.median(segments[:, 10:40], axis=1, keepdims=True)
    pooled = wave[:, :270].reshape(-1, 54, 5).mean(2)
    past = pooled[np.maximum(idx[:, None] - np.arange(1, 13), 0)]
    template = np.median(past, axis=1)
    morph = []
    for left, right in [(2, 16), (16, 20), (18, 26), (17, 30), (28, 49), (0, 54)]:
        w = pooled[:, left:right]
        t = template[:, left:right]
        diff = w - t
        amplitude = np.maximum(np.ptp(t, axis=1), 0.10)
        morph.extend(
            [
                w.max(1),
                w.min(1),
                np.ptp(w, axis=1) / amplitude,
                np.abs(diff).mean(1) / amplitude,
                (w * t).sum(1)
                / np.maximum(
                    np.linalg.norm(w, axis=1) * np.linalg.norm(t, axis=1), 1e-5
                ),
                np.abs(np.diff(w, axis=1)).sum(1),
            ]
        )
    morph.extend([*pooled[:, ::3].T, *(pooled - template)[:, ::3].T])
    return (
        valid,
        wave.astype("f4"),
        np.column_stack(rr).astype("f4"),
        np.column_stack(morph).astype("f4"),
    )


def read_record(root, record, mode="reference", noise=0, alternate=False, highcut=40):
    x, _channel = signal_from_header(root, record, alternate)
    if noise:
        rng = np.random.default_rng(6500 + record)
        t = np.arange(len(x)) / FS
        x = x + noise * (
            rng.normal(size=len(x))
            + 0.8 * np.sin(2 * np.pi * 0.27 * t)
            + 0.3 * np.sin(2 * np.pi * 50 * t)
        )
    ref = (
        annotations(Path(root) / f"{record}.atr")
        if mode in ("reference", "jitter")
        else []
    )
    be = [(p, SYMBOL[c]) for p, c in ref if c in SYMBOL]
    p = np.array([v[0] for v in be]) if mode in ("reference", "jitter") else detect(x)
    if mode == "jitter":
        rng = np.random.default_rng(record + 240)
        p = np.array([v[0] for v in be]) + rng.integers(-6, 7, size=len(be))
        p = np.maximum.accumulate(p)
    valid, w, rr, morph = features(bandpass(x, hi=highcut), p)
    symbols = (
        np.array([s for _, s in be])
        if mode in ("reference", "jitter")
        else np.repeat("?", len(p))
    )
    if mode in ("reference", "jitter"):
        valid &= np.isin(symbols, list(TARGET))
    return {
        "w": w[valid],
        "r": rr[valid],
        "m": morph[valid],
        "p": p[valid],
        "s": symbols[valid],
        "y": np.array([TARGET.get(s, -1) for s in symbols[valid]]),
        "rec": np.full(valid.sum(), record),
    }
