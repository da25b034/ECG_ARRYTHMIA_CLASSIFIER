"""Score pooling, class routing and record/sample alignment."""

import numpy as np

from ecg.data import read_record


def tree_probs(trees, a):
    v, f = [t.predict_proba(a)[:, 1] for t in trees]
    return np.column_stack([(1 - v) * (1 - f), v * 0, v, f, v * 0])


def conditional(p):
    q = p[:, [0, 2, 3]]
    return q / np.maximum(q.sum(1, keepdims=True), 1e-8)


def decision(probs, recipe):
    weights = recipe["weights"]
    q = sum(
        w * conditional(probs[k])
        for w, k in zip(weights, ["cnn3", "cnn6", "tree"])
        if w
    )
    q[:, 2] *= recipe["fusion_scale"]
    return np.array([0, 2, 3])[q.argmax(1)]


def blend(p, w, scale):
    mix = (1 - w) * p[0] + w * p[1]
    mix[:, 2] *= scale
    return np.array([0, 2, 3])[mix.argmax(1)]


def align(rec1, p1, rec2, p2):
    target = rec1.astype("int64") * 10000000 + p1
    source = rec2.astype("int64") * 10000000 + p2
    order = np.argsort(source)
    i = np.minimum(np.searchsorted(source[order], target), len(order) - 1)
    j = order[i]
    assert len(np.unique(source)) == len(source)
    return j, source[j] == target


def local_call(expert, raw, rec, automatic, d, fallback):
    old = read_record(raw, rec, "detected" if automatic else "reference")
    j, hit = align(d["rec"], d["p"], old["rec"], old["p"])
    out = fallback.copy()
    pr = conditional(expert.infer(old))
    out[hit] = pr[j[hit]]
    return out
