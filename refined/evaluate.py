"""Evaluate locked models with reference peaks and waveform-only peak detection."""

import argparse

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from ecg.data import DS2, SYMBOL, TARGET, annotations, signal_from_header
from ecg.matching import match
from refined.model import CLASSES, MODELS, views
from refined.predict import RefinedClassifier


def frame_matrix(m):
    return pd.DataFrame(
        m,
        index=CLASSES + (["extra"] if len(m) == 6 else []),
        columns=CLASSES + (["missed"] if len(m) == 6 else []),
    )


def stats(m):
    tp = np.diag(m)[:5]
    n = m[:5].sum(1)
    calls = m[:, :5].sum(0)
    pr = tp / np.maximum(calls, 1)
    rc = tp / np.maximum(n, 1)
    f = 2 * tp / np.maximum(n + calls, 1)
    return dict(
        macro5=f.mean(),
        **{
            c + "_" + name: v
            for name, a in [
                ("precision", pr),
                ("recall", rc),
                ("f1", f),
                ("support", n),
            ]
            for c, v in zip(CLASSES, a)
        },
    )


def run(raw, store, models):
    torch.set_num_threads(2)
    model = RefinedClassifier(models)
    store.mkdir(parents=True, exist_ok=True)
    rows = []
    pairs = []
    detected = []
    by_rec = []
    strict_records = [r for r in DS2 if r != 202]
    for automatic in [False, True]:
        joint = {k: [] for k in ["anchor", "refined"]}
        for rec in strict_records:
            d = views(raw, rec, automatic)
            anchor, final = model.predict(d, raw, rec, automatic)
            pred = {"anchor": anchor, "refined": final}
            if automatic:
                # Include all target annotations in the recording. Warmup abstentions count as misses.
                pos, y = np.array(
                    [
                        (p, TARGET[SYMBOL[c]])
                        for p, c in annotations(raw / f"{rec}.atr")
                        if SYMBOL.get(c) in TARGET
                    ]
                ).T
                idx, j = match(pos, d["p"]).T
                detected.append(
                    pd.DataFrame({"record": rec, "peak": d["p"], "refined": final})
                )
                missed = np.setdiff1d(np.arange(len(y)), idx)
                extra = np.setdiff1d(np.arange(len(final)), j)
            else:
                y = d["y"]
                idx = j = np.arange(len(y))
                pairs.append(
                    pd.DataFrame(dict(record=rec, peak=d["p"], true=y, **pred))
                )
            for name, yp in pred.items():
                m = np.zeros((6, 6) if automatic else (5, 5), int)
                np.add.at(m, (y[idx], yp[j]), 1)
                if automatic:
                    np.add.at(m, (y[missed], np.full(len(missed), 5)), 1)
                    np.add.at(m, (np.full(len(extra), 5), yp[extra]), 1)
                joint[name].append(m)
                by_rec.append(
                    dict(record=rec, automatic=automatic, model=name, **stats(m))
                )
        rng = np.random.default_rng(34)
        draw = rng.integers(len(strict_records), size=(4000, len(strict_records)))
        for name, matrices in joint.items():
            total = np.sum(matrices, axis=0)
            summary = stats(total)
            frame_matrix(total).to_csv(store / f"cm_{name}_{int(automatic)}.csv")
            rows.append(dict(automatic=automatic, model=name, **summary))
            if name != "anchor":
                draws = np.array(matrices)[draw].sum(1)
                anchors = np.array(joint["anchor"])[draw].sum(1)

                def fvals(a):
                    return (
                        2
                        * np.diagonal(a, axis1=1, axis2=2)[:, :5]
                        / np.maximum(a.sum(1)[:, :5] + a.sum(2)[:, :5], 1)
                    )

                dif = fvals(draws) - fvals(anchors)
                interval = []
                for i, metric in enumerate(["macro5"] + CLASSES):
                    vals = (
                        dif.mean(1)
                        if i == 0
                        else dif[:, i - 1][draws.sum(2)[:, i - 1] > 0]
                    )
                    interval.append(
                        {
                            "metric": metric,
                            "low": np.quantile(vals, 0.025),
                            "high": np.quantile(vals, 0.975),
                            "draws": len(vals),
                        }
                    )
                pd.DataFrame(interval).to_csv(
                    store / f"paired_{name}_{int(automatic)}.csv", index=False
                )
        print(
            pd.DataFrame(rows)[
                ["automatic", "model", "macro5", "S_f1", "V_f1", "F_f1"]
            ].to_string(index=False),
            flush=True,
        )
    pd.concat(detected, ignore_index=True).to_csv(
        store / "detected_predictions.csv.gz", index=False
    )
    pd.DataFrame(rows).to_csv(store / "scores.csv", index=False)
    pd.DataFrame(by_rec).to_csv(store / "patients.csv", index=False)
    all_beats = pd.concat(pairs, ignore_index=True)
    all_beats.to_csv(store / "reference_predictions.csv.gz", index=False)
    # Display the first recovered F in record order if available; caption states this selection.
    recovered = all_beats[
        (all_beats.true == 3) & (all_beats.anchor != 3) & (all_beats.refined == 3)
    ]
    centre = (recovered if len(recovered) else all_beats).iloc[0]
    rec = int(centre.record)
    x = signal_from_header(raw, rec)[0]
    lo = max(0, int(centre.peak) - 720)
    hi = min(len(x), int(centre.peak) + 720)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(np.arange(lo, hi) / 360, x[lo:hi], color="#334155", lw=1)
    palette = ["#33715a", "#8056bf", "#cc512d", "#1678ac", "#555555"]
    for row in all_beats[
        (all_beats.record == rec) & all_beats.peak.between(lo, hi - 1)
    ].itertuples():
        ax.scatter(row.peak / 360, x[row.peak], color=palette[row.refined], zorder=3)
        ax.annotate(
            f"{CLASSES[row.true]} / {CLASSES[row.refined]}",
            (row.peak / 360, x[row.peak]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
        )
    ax.set(
        xlabel="Time within recording (s)",
        ylabel="MLII (mV)",
        title=f"Record {rec}   |   annotation / prediction",
    )
    ax.margins(y=0.3)
    fig.tight_layout()
    fig.savefig(store / "example_strip.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=MODELS)
    args = parser.parse_args()
    run(args.raw, args.out, args.models)
