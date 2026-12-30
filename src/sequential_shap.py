"""Shared sampling contract and single-worker, bounded-memory permutation SHAP."""

from dataclasses import dataclass

import numpy as np

from src.stats_bounds import Moments


@dataclass
class StageResult:
    stats: Moments
    metrics: dict


def inputs(X, B, feature_groups):
    X, B = np.atleast_2d(np.asarray(X, float)), np.asarray(B, float)
    if (X.ndim != 2 or B.ndim != 2 or X.shape[1] != B.shape[1]
            or min(len(X), len(B), X.shape[1]) < 1):
        raise ValueError("Expected nonempty X, B with equal feature widths")
    d = X.shape[1]
    groups = [[i] for i in range(d)] if feature_groups is None else feature_groups
    if any(not len(g) for g in groups) or sorted(i for g in groups for i in g) != list(range(d)):
        raise ValueError("Groups must partition all input columns exactly once")
    owner = np.empty(d, dtype=int)
    for j, group in enumerate(groups):
        owner[list(group)] = j
    return X, B, owner


def allocation(m, partitions):
    if m < 1 or partitions < 1:
        raise ValueError("Positive sample and partition counts required")
    q, r = divmod(m, partitions)
    return [q + (p < r) for p in range(partitions)]


def stream(seed, stage_id, pid):
    return np.random.default_rng(np.random.SeedSequence([seed, stage_id, pid]))


def batches(B, d, n, rng, chunk_size):
    if chunk_size < 1:
        raise ValueError("Invalid chunk size")
    for start in range(0, n, chunk_size):
        count = min(chunk_size, n - start)
        z = B[rng.integers(len(B), size=count)]
        order = rng.permuted(np.broadcast_to(np.arange(d), (count, d)), axis=1)
        yield z, order


def chain_states(X, z, order, owner, paired):
    """Walk z -> x, then remove in forward order to trace the reverse chain backwards.

    Step zero is scored separately. Omit the last z, shared by both paths.
    Each yielded matrix has axes (unit, instance, raw column).
    """
    ranks = order.argsort(axis=1)[:, owner]
    d = order.shape[1]
    for t in range(1, d + 1):
        yield np.where((ranks < t)[:, None, :], X, z[:, None, :])
    if paired:
        for t in range(1, d):
            yield np.where((ranks >= t)[:, None, :], X, z[:, None, :])


def probabilities(f, x):
    p = np.asarray(f(x), dtype=float)
    if p.shape != (len(x),) or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Expected one finite probability in [0,1] per input")
    return p


def draw_chunks(f, X, B, owner, n, rng, chunk_size, paired):
    d = int(owner.max()) + 1
    for z, order in batches(B, d, n, rng, chunk_size):
        fz = probabilities(f, z)
        scores = [np.broadcast_to(fz[:, None], (len(z), len(X)))]
        for state in chain_states(X, z, order, owner, paired):
            scores.append(probabilities(f, state.reshape(-1, X.shape[1])).reshape(len(z), len(X)))
        if paired:
            scores.append(scores[0])
        diff = np.diff(np.stack(scores, axis=-1), axis=-1)
        units = (diff[..., :d] - diff[..., d:]) / 2 if paired else diff
        yield np.take_along_axis(units, order.argsort(axis=1)[:, None, :], axis=2), fz


def summarize(f, X, B, owner, n, rng, chunk_size, paired):
    stats = Moments.empty(len(X), int(owner.max()) + 1)
    for draws, fz in draw_chunks(f, X, B, owner, n, rng, chunk_size, paired):
        for draw, base in zip(draws, fz):
            stats.update(draw, base)
    return stats


def accounting(m, k, d, paired, shared=True):
    per_unit = 2 * d if paired else d + 1
    # A native DataFrame chain includes z once per instance. NumPy shares it.
    return {"units": m, "k": k, "d_eff": d, "use_antithetic": paired,
            "evaluations_per_instance_unit": per_unit,
            "f_evaluations": m * (k * per_unit - (k - 1 if shared else 0)),
            "raw_sample_bytes": m * k * d * 8}


def sequential_shap(f, X, B, m, *, seed=2026, stage_id=0, feature_groups=None,
                    chunk_size=64, use_antithetic=False):
    X, B, owner = inputs(X, B, feature_groups)
    n, = allocation(m, 1)
    stats = summarize(f, X, B, owner, n, stream(seed, stage_id, 0), chunk_size, use_antithetic)
    return StageResult(stats, accounting(n, len(X), stats.mean.shape[1], use_antithetic))
