"""Float64 mergeable moments and confidence bounds for marginals in [-1, 1]."""

from dataclasses import dataclass
from math import log, sqrt
from statistics import NormalDist

import numpy as np


@dataclass
class Moments:
    n: int
    mean: np.ndarray
    M2: np.ndarray
    mean_fz: np.ndarray  # same sample count as every feature, one baseline per row

    @classmethod
    def empty(cls, k, d):
        return cls(0, np.zeros((k, d)), np.zeros((k, d)), np.zeros(k))

    def update(self, delta, fz):
        """One Welford update, vectorized across instances and features."""
        self.n += 1
        diff = delta - self.mean
        self.mean += diff / self.n
        self.M2 += diff * (delta - self.mean)
        self.mean_fz += (fz - self.mean_fz) / self.n

    @property
    def variance(self):
        if self.n < 2:
            raise ValueError("Sample variance requires two independent units")
        return self.M2 / (self.n - 1)

    def row(self, k):
        return Moments(self.n, self.mean[k], self.M2[k], self.mean_fz[k])


def merge(a: Moments, b: Moments) -> Moments:
    """Chan's parallel-axis correction, including the sampled baseline."""
    if not a.n or not b.n:
        return a if a.n else b
    n = a.n + b.n
    diff = b.mean - a.mean
    return Moments(n, a.mean + diff * (b.n / n),
                   a.M2 + b.M2 + diff**2 * (a.n * b.n / n),
                   a.mean_fz + (b.mean_fz - a.mean_fz) * (b.n / n))


def variation(block, previous_mu):
    return block.M2 / 4 + block.n * ((block.mean + 1) / 2 - previous_mu)**2


def hoeffding(m, k, d, delta=0.05, T=1):
    return sqrt(2 * log(2 * T * k * d / delta) / m)


def maurer_pontil(variance, m, k, d, delta=0.05, T=1):
    """T=1 for a fixed horizon. Use T checkpoints for a union bound.

    At K=50, d=10, T=6 and delta=.05 the second term alone is about
    .1159 at 500 and .0579 at 1000, exceeding even tau=.03.
    """
    if m < 2:
        raise ValueError("Empirical Bernstein requires m >= 2")
    L = log(4 * T * k * d / delta)
    return np.sqrt(2 * variance * L / m) + 14 * L / (3 * (m - 1))


def wald_peek(draws, delta=0.05):
    """Naive pointwise Wald intervals at every n >= 2, with no peeking correction."""
    mean = 0.
    m2 = 0.
    z = NormalDist().inv_cdf(1 - delta / 2)
    for n, value in enumerate(draws, 1):
        diff = np.asarray(value, dtype=float) - mean
        mean = mean + diff / n
        m2 = m2 + diff * (value - mean)
        if n > 1:
            radius = z * np.sqrt(m2 / (n * (n - 1)))
            yield n, mean - radius, mean + radius


@dataclass(frozen=True)
class Interval:
    phi: np.ndarray
    center: np.ndarray
    radius: np.ndarray
    eps_sym: np.ndarray

    @property
    def lower(self):
        return self.center - self.radius

    @property
    def upper(self):
        return self.center + self.radius

    @property
    def signs(self):
        return np.where(self.lower > 0, 1, np.where(self.upper < 0, -1, 0))


class BlockPrPlEB:
    """One instance. Predict before dispatch, then observe exactly one new block.

    The two tails use the same bets and quadratic variation under reflection
    x -> 1-x. Ville's inequality charges each tail delta/(2*K_scope*d),
    with no further charge for the number of checkpoints.
    """

    def __init__(self, k, d, *, scope="batch", delta=.05, eb_c=.75, pilot=100):
        if scope not in ("batch", "single") or min(k, d, pilot) < 1:
            raise ValueError("Invalid scope or dimensions")
        if not 0 < eb_c < 1 or not 0 < delta < 1:
            raise ValueError("Require 0 < eb_c, delta < 1")
        self.scope = scope
        self.k_scope = k if scope == "batch" else 1
        self.L = log(2 * self.k_scope * d / delta)
        self.c, self.pilot = eb_c, pilot
        self.W, self.U, self.P = (np.zeros(d) for _ in range(3))
        self.total = None
        self.pending = None

    def predict(self, target):
        if self.pending is not None:
            raise RuntimeError("Previous stage still pending")
        if self.total is None:
            if target != self.pilot:
                raise ValueError("First target must equal pilot")
            self.bet = np.zeros_like(self.W)
            self.pending = target
        else:
            if target <= self.total.n:
                raise ValueError("Targets must strictly increase")
            self.bet = np.minimum(self.c, np.sqrt(2 * self.L /
                                  (self.sigma2 * (target - self.pilot))))
            self.pending = target - self.total.n
        return self.bet.copy()

    def observe(self, block: Moments):
        if self.pending != block.n or block.mean.shape != self.W.shape:
            raise ValueError("Block does not match precommitted size or dimensions")
        if self.total is None:
            self.total = block
        else:
            lam = self.bet
            self.W += lam * block.n
            self.U += lam * block.n * ((block.mean + 1) / 2)
            self.P += (-np.log1p(-lam) - lam) * variation(block, self.mu)
            self.total = merge(self.total, block)
        self.pending = None
        self.mu = (self.total.mean + 1) / 2
        self.sigma2 = (.25 + self.total.M2 / 4) / (self.total.n + 1)
        if self.total.n == self.pilot:
            return None
        center = 2 * (self.U / self.W) - 1
        radius = 2 * (self.L + self.P) / self.W
        phi = self.total.mean
        return Interval(phi, center, radius, radius + np.abs(center - phi))
