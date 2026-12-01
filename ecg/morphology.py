"""Record-relative morphology descriptors for the local expert."""

import numpy as np


def enrich(d):
    if "u" in d:
        return d
    out = []
    templates = []
    for rec in dict.fromkeys(d["rec"]):
        mask = d["rec"] == rec
        w = d["w"][mask]
        r = d["r"][mask]
        n = len(w)
        idx = np.arange(n)
        # Current window excluded when history exists. At the first beat the template falls back to itself.
        past = np.maximum(idx[:, None] - np.arange(1, 33), 0)
        with np.errstate(divide="ignore"):
            dist = abs(
                np.log(np.maximum(r[past, 0], 0.1) / np.maximum(r[past, 6], 0.1))
            )
        best = np.take_along_axis(
            past, np.argsort(dist, axis=1, kind="stable")[:, :12], 1
        )
        template = np.median(w[best], axis=1)
        templates.append(template.astype("f4"))
        extra = []
        for lo, hi in [(1, 20), (1, 64), (0, 8)]:
            prev = r[np.maximum(idx[:, None] - np.arange(lo, hi + 1), 0), 0]
            q = np.quantile(prev, [0.15, 0.50, 0.85], axis=1).T
            extra.extend(
                [
                    r[:, 0] / np.maximum(q[:, 2], 0.15),
                    r[:, 1] / np.maximum(q[:, 2], 0.15),
                    q[:, 0] / np.maximum(q[:, 2], 0.15),
                    prev.std(1) / np.maximum(q[:, 1], 0.15),
                    (prev < 0.85 * np.maximum(q[:, 1:2], 0.15)).mean(1),
                ]
            )
        for k in [-3, -2, -1, 1, 2, 3]:
            neighbor = np.clip(idx + k, 0, n - 1)
            extra.extend([r[neighbor, 2], r[neighbor, 3]])
        for l, h in [(24, 81), (72, 95), (83, 138), (95, 126), (131, 195), (10, 245)]:
            x = w[:, l:h]
            t = template[:, l:h]
            delta = x - t
            norm = np.maximum(np.ptp(t, axis=1), 0.10)
            sig = np.abs(np.diff(x, axis=1))
            cs = np.cumsum(sig, axis=1)
            cs /= np.maximum(cs[:, -1:], 1e-5)
            width = (cs < 0.9).sum(1) - (cs < 0.1).sum(1)
            extra.extend(
                [
                    np.max(abs(delta), 1) / norm,
                    np.mean(abs(delta), 1) / norm,
                    (x * t).sum(1)
                    / np.maximum(
                        np.linalg.norm(x, axis=1) * np.linalg.norm(t, axis=1), 1e-4
                    ),
                    np.ptp(x, axis=1) / norm,
                    width / (h - l),
                ]
            )
        out.append(np.column_stack(extra).astype("f4"))
    # The cache is arranged in contiguous record blocks, as required for context construction.
    if len(list(dict.fromkeys(d["rec"]))) != 1 + np.sum(np.diff(d["rec"]) != 0):
        raise ValueError("Records must be contiguous")
    return {**d, "u": np.concatenate(out), "template": np.concatenate(templates)}


def expert_features(d):
    # Relative morphology descriptors intentionally omit absolute-template amplitude.
    return np.column_stack([d["r"], d["u"]])
