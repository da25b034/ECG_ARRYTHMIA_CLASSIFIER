"""Local morphology expert used by the final classifier."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .morphology import enrich, expert_features


def local_features(d):
    if "local" in d:
        return d
    d = enrich(d)
    all_feat = []
    for rec in dict.fromkeys(d["rec"]):
        mask = d["rec"] == rec
        w = d["w"][mask]
        r = d["r"][mask]
        ix = np.arange(len(w))
        feat = []
        for left, right in [(36, 90), (83, 138), (63, 160)]:
            q = w[:, left:right:2].copy()
            q -= q.mean(1, keepdims=True)
            energy = np.maximum(np.linalg.norm(q, axis=1), 0.04)
            n = q / energy[:, None]
            for offsets in [np.arange(-12, 0), np.arange(1, 5)]:
                j = np.clip(ix[:, None] + offsets, 0, len(q) - 1)
                cor = (n[j] * n[:, None]).sum(2)
                ratio = np.abs(np.log((energy[:, None] + 0.02) / (energy[j] + 0.02)))
                feat.extend(
                    [
                        np.median(cor, 1),
                        cor.max(1),
                        cor.min(1),
                        np.median(ratio, 1),
                        (cor > 0.94).mean(1),
                    ]
                )
        for radius in [8, 32, 96]:
            j = np.clip(ix[:, None] + np.arange(-radius, radius + 1), 0, len(w) - 1)
            rr = r[j, 0]
            quant = np.quantile(rr, [0.2, 0.5, 0.8], axis=1)
            ref = np.maximum(quant[2], 0.15)
            feat.extend(
                [
                    r[:, 0] / ref,
                    r[:, 1] / ref,
                    (r[:, 1] - r[:, 0]) / ref,
                    quant[0] / ref,
                    quant[1] / ref,
                    np.median(abs(np.diff(rr, axis=1)), axis=1) / ref,
                ]
            )
        all_feat.append(np.column_stack(feat).astype("f4"))
    return {**d, "local": np.concatenate(all_feat)}


class LocalExpert:
    """One-vs-rest boosted models sharing patient-relative features."""

    def input(self, data):
        data = local_features(data)
        return np.column_stack([expert_features(data), data["local"]])

    def fit(self, data):
        features = self.input(data)
        labels = data["y"]
        self.models = []
        for label in range(1, 5):
            columns = np.arange(features.shape[1])
            if label == 1:
                columns = np.r_[
                    np.arange(41),
                    np.arange(41, 71, 5),
                    np.arange(71, features.shape[1]),
                ]
            target = labels == label
            estimator = None
            if target.any():
                estimator = HistGradientBoostingClassifier(
                    max_iter=95,
                    max_leaf_nodes=12,
                    min_samples_leaf=30,
                    l2_regularization=8,
                    early_stopping=False,
                    learning_rate=0.06,
                    random_state=47,
                ).fit(
                    features[:, columns],
                    target,
                    sample_weight=np.where(target, [1, 3, 2, 4, 1][label], 1),
                )
            self.models.append((columns, None, estimator))
        return self

    def infer(self, data):
        features = self.input(data)
        class_scores = [
            estimator.predict_proba(features[:, columns])[:, 1]
            if estimator is not None
            else np.zeros(len(features))
            for columns, _, estimator in self.models
        ]
        scores = np.column_stack(class_scores)
        pooled = np.column_stack([np.prod(1 - scores, axis=1), scores])
        return pooled / pooled.sum(axis=1, keepdims=True)
