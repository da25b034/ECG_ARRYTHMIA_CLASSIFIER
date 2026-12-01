"""One-to-one ECG peak matching."""

import numpy as np


def match(ref, found, tolerance=54):
    """Monotone one-to-one matching; maximize cardinality, resolve nearby ties by closest eligible peak."""
    pairs = []
    i = j = 0
    while i < len(ref) and j < len(found):
        delta = found[j] - ref[i]
        if delta < -tolerance:
            j += 1
            continue
        if delta > tolerance:
            i += 1
            continue
        if (
            j + 1 < len(found)
            and abs(found[j + 1] - ref[i]) < abs(delta)
            and (i + 1 == len(ref) or found[j + 1] < ref[i + 1] - tolerance)
        ):
            j += 1
            continue
        if (
            i + 1 < len(ref)
            and abs(found[j] - ref[i + 1]) < abs(delta)
            and (j + 1 == len(found) or found[j + 1] > ref[i + 1] + tolerance)
        ):
            i += 1
            continue
        pairs.append((i, j))
        i += 1
        j += 1
    return np.array(pairs, dtype=int).reshape(-1, 2)
