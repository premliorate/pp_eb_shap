"""Checkpoint scheduling. A stage callable takes (active_X, increment, stage_id)."""

from dataclasses import dataclass

import numpy as np

from src.stats_bounds import BlockPrPlEB, Interval


@dataclass
class Receipt:
    instance: int
    stage: int
    n: int
    baseline: float
    ci: Interval
    certified: bool


@dataclass
class AdaptiveResult:
    receipts: list[Receipt]
    stages: list[dict]

    @property
    def f_evaluations(self):
        return sum(stage["f_evaluations"] for stage in self.stages)


def adaptive_shap(run_stage, X, d_eff, tau, *, scope="batch", stop_mode="precision",
                  m_schedule=(100, 500, 1000, 2000, 4000, 8000, 16000),
                  delta=.05, eb_c=.75):
    """Keep K_scope fixed even after retirement. 'single' certifies rows separately."""
    if stop_mode not in ("precision", "sign_or_precision") or tau <= 0:
        raise ValueError("Invalid stopping rule")
    if len(m_schedule) < 2 or min(np.diff(m_schedule)) <= 0:
        raise ValueError("Expected a pilot and increasing checkpoints")
    X = np.atleast_2d(X)
    active = list(range(len(X)))
    states = [BlockPrPlEB(len(X), d_eff, scope=scope, delta=delta, eb_c=eb_c,
                          pilot=m_schedule[0]) for _ in active]
    receipts, history = {}, []
    previous = 0
    for s, target in enumerate(m_schedule):
        for k in active:
            states[k].predict(target)
        result = run_stage(X[active], target - previous, s)
        if result.stats.mean.shape != (len(active), d_eff):
            raise ValueError("Stage returned unexpected dimensions")
        history.append({**result.metrics, "stage": s, "target": target, "scope": scope,
                        "k_scope": states[0].k_scope, "active": active, "stop_mode": stop_mode})
        remaining = []
        for j, k in enumerate(active):
            state = states[k]
            ci = state.observe(result.stats.row(j))
            if ci is None:
                remaining.append(k)
                continue
            ok = ci.eps_sym <= tau
            if stop_mode == "sign_or_precision":
                ok |= ci.signs != 0
            certified = bool(ok.all())
            if certified or s == len(m_schedule) - 1:
                receipts[k] = Receipt(k, s, target, float(state.total.mean_fz), ci, certified)
            else:
                remaining.append(k)
        active = remaining
        previous = target
        if not active:
            break
    return AdaptiveResult([receipts[k] for k in range(len(X))], history)
