"""Run from project root with python -m refined.train."""

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from torch import nn

from ecg.data import DS1, FOLDS, read_record
from ecg.local import LocalExpert
from refined.decision import align, blend, conditional, decision, tree_probs
from refined.model import ShapeNet, infer, views


def build(root, records):
    parts = [views(root, r) for r in records]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def fit(d, tr, va, fold, outdir):
    torch.set_num_threads(1)
    y = d["y"]
    a = d["a"]
    w = d["w"]
    out = {}
    models = {}
    for channels in (3, 6):
        torch.manual_seed(34)
        rng = np.random.default_rng(34)
        model = ShapeNet(channels)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        # Balanced rare-beat exposure without letting record 208 occupy most batches.
        _, inv, counts = np.unique(
            np.column_stack([d["rec"][tr], y[tr]]),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        freq = np.bincount(y[tr], minlength=5)
        weight = freq[y[tr]].astype(float) ** -0.45 * counts[inv] ** -0.25
        for ep in range(9):
            model.train()
            if ep == 6:
                for group in opt.param_groups:
                    group["lr"] = 0.00035
            order = rng.choice(tr, size=16384, replace=True, p=weight / weight.sum())
            for ids in np.split(order, 128):
                inp = torch.from_numpy(w[ids, :channels])
                shift = int(rng.integers(-2, 3))
                inp = torch.roll(inp, shift, -1) * torch.from_numpy(
                    rng.uniform(0.9, 1.1, (len(ids), 1, 1)).astype("f4")
                )
                logits = model(inp, torch.from_numpy(a[ids]))
                loss = nn.functional.cross_entropy(logits, torch.from_numpy(y[ids]))
                opt.zero_grad()
                loss.backward()
                opt.step()
        name = f"cnn{channels}"
        if len(va):
            out[name] = infer(model, w[va, :channels], a[va])
        models[name] = model.state_dict()
    trees = []
    for c in [2, 3]:
        b = HistGradientBoostingClassifier(
            max_iter=90,
            max_leaf_nodes=12,
            l2_regularization=6,
            early_stopping=False,
            random_state=34,
        )
        b.fit(a[tr], y[tr] == c, sample_weight=np.where(y[tr] == c, 4.0, 1.0))
        trees.append(b)
    if len(va):
        out["tree"] = tree_probs(trees, a[va])
    if fold == "all":
        torch.save(models, outdir / "shape.pt")
        joblib.dump(trees, outdir / "trees.joblib")
    else:
        np.savez_compressed(outdir / f"oof{fold}.npz", idx=va, **out)
    print("finished", fold, flush=True)


def select(d, outdir):
    rows = []
    parts = [np.load(outdir / f"oof{i}.npz") for i in range(4)]
    p = {k: np.concatenate([v[k] for v in parts]) for k in ("cnn3", "cnn6", "tree")}
    idx = np.concatenate([v["idx"] for v in parts])
    y = d["y"][idx]
    rec = d["rec"][idx]
    # Tune only the branch responsible for N,V,F. S and Q decisions stay with the anchor.
    active = np.isin(y, [0, 2, 3])
    for w in [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (0.5, 0.5, 0),
        (0.25, 0.25, 0.5),
        (0, 0.5, 0.5),
        (0.5, 0, 0.5),
    ]:
        for scale in [0.5, 1, 2, 4]:
            recipe = {"weights": w, "fusion_scale": scale}
            pred = decision(p, recipe)
            f = f1_score(
                y[active], pred[active], labels=[0, 2, 3], average=None, zero_division=0
            )
            folds = [
                f1_score(
                    y[m], pred[m], labels=[0, 2, 3], average="macro", zero_division=0
                )
                for ids in FOLDS
                for m in [active & np.isin(rec, ids)]
            ]
            rows.append(
                {
                    "weights": w,
                    "fusion_scale": scale,
                    "N": f[0],
                    "V": f[1],
                    "F": f[2],
                    "score": (f.mean() + np.mean(folds)) / 2,
                }
            )
    ordered = sorted(rows, key=lambda v: -v["score"])
    pd.DataFrame(ordered).to_csv(outdir / "development.csv", index=False)
    recipe = {k: ordered[0][k] for k in ["weights", "fusion_scale"]}
    (outdir / "recipe.json").write_text(json.dumps(recipe, indent=2))
    print(recipe, flush=True)


def worker(f, cache, outdir):
    with threadpool_limits(1):
        d = dict(np.load(cache))
        mask = (
            np.isin(d["rec"], FOLDS[f]) if f != "all" else np.zeros(len(d["rec"]), bool)
        )
        fit(d, np.flatnonzero(~mask), np.flatnonzero(mask), f, outdir)


def select_local(d, old, outdir):
    """Fit the local expert on each DS1 training fold and select its blend."""
    j, hit = align(d["rec"], d["p"], old["rec"], old["p"])
    oof = np.zeros((len(old["y"]), 5))
    primary = np.zeros((len(d["y"]), 3))
    r = json.loads((outdir / "recipe.json").read_text())
    for k in range(4):
        validation = np.isin(old["rec"], FOLDS[k])
        train_data = {key: value[~validation] for key, value in old.items()}
        val_data = {key: value[validation] for key, value in old.items()}
        with threadpool_limits(1):
            oof[validation] = LocalExpert().fit(train_data).infer(val_data)
        t = np.load(outdir / f"oof{k}.npz")
        assert np.isin(d["rec"][t["idx"]], FOLDS[k]).all()
        primary[t["idx"]] = sum(
            a * conditional(t[name])
            for a, name in zip(r["weights"], ["cnn3", "cnn6", "tree"])
        )
    assert np.allclose(oof.sum(1), 1) and np.allclose(primary.sum(1), 1)
    local = primary.copy()
    local[hit] = conditional(oof[j[hit]])
    y = d["y"]
    use = np.isin(y, [0, 2, 3])
    rows = []
    for w in [0, 0.25, 0.5, 0.75, 1]:
        for s in [0.5, 1, 2, 4]:
            yp = blend([primary, local], w, s)
            f = f1_score(y[use], yp[use], labels=[0, 2, 3], average=None)
            folds = [
                f1_score(y[m], yp[m], labels=[0, 2, 3], average="macro")
                for ids in FOLDS
                for m in [use & np.isin(d["rec"], ids)]
            ]
            rows.append(
                {
                    "local_weight": w,
                    "fusion_scale": s,
                    "N": f[0],
                    "V": f[1],
                    "F": f[2],
                    "score": (f.mean() + np.mean(folds)) / 2,
                }
            )
    rows = sorted(rows, key=lambda v: -v["score"])
    pd.DataFrame(rows).to_csv(outdir / "extension_development.csv", index=False)
    print(rows[0], flush=True)
    (outdir / "extended.json").write_text(
        json.dumps({k: rows[0][k] for k in ["local_weight", "fusion_scale"]}, indent=2)
    )
    if rows[0]["local_weight"]:
        with threadpool_limits(2):
            expert = LocalExpert().fit(old)
        joblib.dump(expert, outdir / "local.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = build(args.raw, DS1)
    with tempfile.TemporaryDirectory() as temp:
        cache = Path(temp) / "development.npz"
        np.savez(cache, **{k: d[k] for k in ["a", "w", "y", "rec"]})
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(worker, [0, 1, 2, 3, "all"], repeat(cache), repeat(args.out)))
    select(d, args.out)
    parts = [read_record(args.raw, record) for record in DS1]
    old = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    select_local(d, old, args.out)


if __name__ == "__main__":
    main()
