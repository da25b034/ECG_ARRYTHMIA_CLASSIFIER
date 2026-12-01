"""Classify heartbeats on a full MIT-BIH recording."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from ecg.data import FS
from refined.decision import blend, conditional, local_call, tree_probs
from refined.model import CLASSES, MODELS, ShapeNet, encoder, infer, views


class RefinedClassifier:
    def __init__(self, directory=MODELS):
        self.anchor = encoder(directory / "anchor.pt")
        self.recipe = json.loads((directory / "recipe.json").read_text())
        self.extension = json.loads((directory / "extended.json").read_text())
        states = torch.load(
            directory / "shape.pt", weights_only=True, map_location="cpu"
        )
        self.branches = {}
        for channels, weight in zip((3, 6), self.recipe["weights"]):
            if weight:
                model = ShapeNet(channels)
                model.load_state_dict(states[f"cnn{channels}"])
                self.branches[channels] = model
        self.trees = (
            joblib.load(directory / "trees.joblib")
            if self.recipe["weights"][2]
            else None
        )
        self.local = (
            joblib.load(directory / "local.joblib")
            if self.extension["local_weight"]
            else None
        )

    def predict(self, data, raw, record, automatic):
        if not len(data["p"]):
            return np.empty(0, dtype=int), np.empty(0, dtype=int)

        anchor = infer(self.anchor, data["x"]).argmax(1)
        probabilities = {
            f"cnn{channels}": infer(model, data["w"][:, :channels], data["a"])
            for channels, model in self.branches.items()
        }
        if self.trees:
            probabilities["tree"] = tree_probs(self.trees, data["a"])
        primary = sum(
            weight * conditional(probabilities[name])
            for weight, name in zip(self.recipe["weights"], ("cnn3", "cnn6", "tree"))
            if weight
        )
        local = (
            local_call(self.local, raw, record, automatic, data, primary)
            if self.local
            else primary
        )
        proposed = blend(
            [primary, local],
            self.extension["local_weight"],
            self.extension["fusion_scale"],
        )
        return anchor, np.where(np.isin(anchor, [1, 4]), anchor, proposed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("record", type=int)
    parser.add_argument(
        "--reference", action="store_true", help="Use R-peaks from the annotation file"
    )
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    automatic = not args.reference
    data = views(args.raw, args.record, automatic)
    anchor, final = RefinedClassifier(args.models).predict(
        data, args.raw, args.record, automatic
    )
    labels = np.array(CLASSES)
    pd.DataFrame(
        {
            "peak_sample": data["p"],
            "seconds": data["p"] / FS,
            "anchor": labels[anchor],
            "prediction": labels[final],
        }
    ).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
