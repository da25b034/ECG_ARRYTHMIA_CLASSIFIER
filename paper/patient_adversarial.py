"""Matched ECG CNN experiment with a training-only patient-ID head."""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from ecg.data import subject
from paper.zhang_train import factory, score


class ReverseGradient(torch.autograd.Function):
    """Pass embeddings through and reverse their patient-loss gradient."""

    @staticmethod
    def forward(ctx, embeddings, strength):
        ctx.strength = strength
        return embeddings.view_as(embeddings)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.strength * gradient, None


def train(args):
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    with np.load(args.out / "ds1.npz") as data:
        x = torch.from_numpy(data["x"])
        y = torch.from_numpy(data["y"])
        records = data["rec"]
    patient_ids, patient = np.unique([subject(r) for r in records], return_inverse=True)
    patient = torch.from_numpy(patient)
    tr, va = train_test_split(np.arange(len(y)), test_size=0.2, random_state=args.seed)
    model = factory()()
    # Reuse all layers and state-dict keys from the regular CNN.
    encoder = model[:-1]
    classifier = model[-1]
    patient_head = (
        nn.Linear(classifier.in_features, len(patient_ids)) if args.strength else None
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    patient_optimizer = (
        torch.optim.Adam(patient_head.parameters(), lr=0.001)
        if patient_head is not None
        else None
    )
    loss = nn.CrossEntropyLoss()
    rng = np.random.default_rng(args.seed)
    best = float("inf")
    stale = 0
    history = []
    dest = args.out / args.name
    dest.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(tr)
        for j in range(0, len(order), 128):
            i = order[j : j + 128]
            optimizer.zero_grad()
            if patient_head is None:
                objective = loss(model(x[i]), y[i])
            else:
                patient_optimizer.zero_grad()
                embedding = encoder(x[i])
                beat_loss = loss(classifier(embedding), y[i])
                patient_logits = patient_head(
                    ReverseGradient.apply(embedding, args.strength)
                )
                objective = beat_loss + loss(patient_logits, patient[i])
            objective.backward()
            optimizer.step()
            if patient_optimizer is not None:
                patient_optimizer.step()
        model.eval()
        with torch.no_grad():
            batches = [va[j : j + 256] for j in range(0, len(va), 256)]
            if patient_head is None:
                logits = torch.cat([model(x[i]) for i in batches])
                patient_acc = None
            else:
                vectors = torch.cat([encoder(x[i]) for i in batches])
                logits = classifier(vectors)
                patient_acc = (
                    (patient_head(vectors).argmax(1) == patient[va])
                    .float()
                    .mean()
                    .item()
                )
            vl = loss(logits, y[va]).item()
        metrics = score(y[va].numpy(), logits.argmax(1).numpy())
        history.append(
            dict(epoch=epoch, val_loss=vl, val_patient_accuracy=patient_acc, **metrics)
        )
        pd.DataFrame(history).to_csv(dest / "history.csv", index=False)
        print(
            f"{args.name} epoch={epoch:02} val={vl:.4f} S-F1={metrics['S_f1']:.3f}",
            flush=True,
        )
        if vl < best:
            best, stale = vl, 0
            tmp = dest / "weights.tmp"
            torch.save(
                {
                    "state": model.state_dict(),
                    "epoch": epoch,
                    "attention": True,
                    "seed": args.seed,
                    "validation": "paper",
                    "weighted": False,
                    "strength": args.strength,
                    "patient_state": None
                    if patient_head is None
                    else patient_head.state_dict(),
                    "patient_ids": patient_ids.tolist(),
                },
                tmp,
            )
            tmp.replace(dest / "weights.pt")
        else:
            stale += 1
        if stale == 10:
            for opt in (optimizer, patient_optimizer):
                if opt is not None:
                    for group in opt.param_groups:
                        group["lr"] = 0.0001
        if stale >= 20:
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("paper/trim"))
    p.add_argument("--name", required=True)
    p.add_argument("--strength", type=float, default=0.005)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.strength < 0:
        p.error("--strength must be nonnegative")
    train(a)


if __name__ == "__main__":
    main()
