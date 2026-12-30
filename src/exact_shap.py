"""Exact finite-background interventional values and single-draw variances."""

from dataclasses import dataclass
from math import comb

import numpy as np

from src.sequential_shap import inputs, probabilities


@dataclass
class ExactResult:
    phi: np.ndarray
    baseline: float
    variance: np.ndarray
    f_evaluations: int


def exact_shap(f, X, B, *, feature_groups=None, chunk_size=4096):
    X, B, owner = inputs(X, B, feature_groups)
    d = int(owner.max()) + 1
    if d > 12 or chunk_size < 1:
        raise ValueError("Exact enumeration requires d_eff <= 12 and positive chunks")
    masks = np.arange(1 << d)
    weights = np.array([1 / (d * comb(d - 1, i.bit_count())) for i in range(2**d - 1)])
    phi = np.empty((len(X), d))
    variance = np.empty_like(phi)
    # Keep scores by background row so the exact second moment uses *paired*
    # coalition differences. Marginal variance is not variance of coalition means.
    scores = np.empty((len(masks), len(B)))
    for k, x in enumerate(X):
        for start in range(0, scores.size, chunk_size):
            ids = np.arange(start, min(start + chunk_size, scores.size))
            mask, b = np.divmod(ids, len(B))
            points = np.where((mask[:, None] >> owner) & 1, x, B[b])
            scores.flat[start:start + len(ids)] = probabilities(f, points)
        for j in range(d):
            without = masks[(masks & (1 << j)) == 0]
            changes = scores[without + (1 << j)] - scores[without]
            phi[k, j] = weights[without] @ changes.mean(axis=1)
            variance[k, j] = weights[without] @ ((changes - phi[k, j])**2).mean(axis=1)
    return ExactResult(phi, float(scores[0].mean()), variance, scores.size * len(X))
