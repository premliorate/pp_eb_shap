"""Flow-parallel scale test: ten-feature linear-logit chains, 100+400 draws.

The specialisation updates a logit by a single coefficient times the change in
that column. Each step still evaluates the sigmoid. Draws may be shared across
rows. Inference here is per flow across ten features, not global across rows.
"""

import numpy as np
from scipy.special import expit

from src.sequential_shap import stream
from src.stats_bounds import BlockPrPlEB, Moments


def orders(rng, n, d=10):
    # Draw a position stratum for player 0 with replacement; randomise the rest.
    suffix = rng.permuted(np.broadcast_to(np.arange(1, d), (n, d - 1)), axis=1)
    order = np.zeros((n, d), int)
    pos = rng.integers(d, size=n)
    order[np.arange(d)[None, :] != pos[:, None]] = suffix.ravel()
    return order


def chain(a, z, base, order):
    """Columns by flows. a,z already include standardisation and coefficient."""
    logit = np.cumsum(a[order] - z[order, None], axis=0)
    logit += base
    expit(logit, out=logit)
    delta = np.empty_like(logit)
    delta[order[0]] = logit[0] - expit(base)
    delta[order[1:]] = logit[1:] - logit[:-1]
    return delta


def block(f, X, B, seed, pid):
    assert f.kind == "lr" and X.shape[1] == 10
    w, b = f.params
    a = np.ascontiguousarray(((X - f.offset) * f.scale * w).T)
    z = (B - f.offset) * f.scale * w
    base = z.sum(1) + b
    state = BlockPrPlEB(1, 10, scope="single")
    # Vectorise the identical K_scope=1 controller across this Arrow batch.
    state.W, state.U, state.P = [np.zeros_like(a) for _ in range(3)]
    for stage, (m, n) in enumerate([(100, 100), (500, 400)]):
        state.predict(m)
        rng = stream(seed, stage, pid)
        ids = rng.integers(len(B), size=n)
        mean = np.zeros_like(a)
        m2 = np.zeros_like(a)
        for t, (i, order) in enumerate(zip(ids, orders(rng, n)), 1):
            delta = chain(a, z[i], base[i], order)
            dif = delta - mean
            mean += dif / t
            m2 += dif * (delta - mean)
        ci = state.observe(Moments(n, mean, m2, expit(base[ids]).mean()))
    error = np.max(abs(ci.phi.sum(0) + state.total.mean_fz - f(X)))
    assert error < 1e-10, error
    return len(X), float(error), float(abs(ci.phi).sum()), float(ci.eps_sym.sum())


def worker(broadcast):
    def score(frames):
        import pandas as pd
        from pyspark import TaskContext

        pid = TaskContext.get().partitionId()
        f, B = broadcast.value
        for j, frame in enumerate(frames):
            result = block(f, frame.to_numpy(float), B, 30000 + j, pid)
            yield pd.DataFrame([result], columns=["n", "error", "mass", "radius"])

    return score


def verify(f, X, B):
    """Compare all individual fast increments with explicitly re-scored states."""
    rng = stream(30000, 0, 0)
    w, b = f.params
    a = ((X - f.offset) * f.scale * w).T
    worst = 0.0
    for row, order in zip(B, orders(rng, len(B))):
        z = (row - f.offset) * f.scale * w
        fast = chain(a, z, z.sum() + b, order)
        state = np.tile(row, (len(X), 1))
        previous = f(state)
        for j in order:
            state[:, j] = X[:, j]
            current = f(state)
            worst = max(worst, float(abs(current - previous - fast[j]).max()))
            previous = current
    assert worst < 1e-10
    return {"tested_marginals": len(B) * X.size, "max_error": worst}
