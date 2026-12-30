"""Fresh RF runs per stopping rule. Compare antithetics at exact equal score counts.

Adaptive run times are compared only with the same sampler's measured full
schedule. The matched-budget experiment keeps all K rows active and uses common
multiples of the costs after cross-instance background sharing.
"""
from collections import Counter
from math import ceil, lcm, log
from time import perf_counter

import numpy as np

from experiments.common import Log, check, model, sample, session, setup
from src.adaptive_controller import AdaptiveResult, Receipt, adaptive_shap
from src.sequential_shap import accounting
from src.spark_shap_backend_b import backend_b
from src.stats_bounds import BlockPrPlEB, Interval, maurer_pontil, merge


def mp_run(run, X, grid, delta, tau):
    """Union-bound MP with the original batch size, excluding the pilot look."""
    active = list(range(len(X)))
    stats, stages, receipts = {}, [], {}
    prev = 0
    for s, m in enumerate(grid):
        block = run(X[active], m-prev, s)
        stages.append(dict(**block.metrics, active=active, stage=s, target=m))
        prev = m
        remaining = []
        for j, k in enumerate(active):
            row = block.stats.row(j)
            stats[k] = merge(stats[k], row) if s else row
            if s == 0:
                remaining.append(k)
                continue
            r = stats[k]
            rad = maurer_pontil(r.variance, m, len(X), X.shape[1], delta, T=len(grid)-1)
            passed = bool(rad.max() <= tau)
            if passed or m == grid[-1]:
                ci = Interval(r.mean, r.mean, rad, rad)
                receipts[k] = Receipt(k, s, m, float(r.mean_fz), ci, passed)
            else:
                remaining.append(k)
        active = remaining
        if not active:
            break
    return AdaptiveResult([receipts[k] for k in range(len(X))], stages)


def matched(spark, f, X, B, cfg, fx):
    k, d = X.shape
    costs = [accounting(1,k,d,p)["f_evaluations"] for p in (False, True)]
    unit = lcm(*costs)
    out = Log("exp4_matched")
    # Compare precision and sign yields at equal cumulative evaluation budgets.
    # Same 100-unit pilot for both. No early retirement, so counts are exact.
    for paired, cost in zip((False,True), costs):
        states = [BlockPrPlEB(k,d,delta=cfg["shap"]["delta"],eb_c=cfg["shap"]["eb_c"])
                  for _ in X]
        prev = calls = 0
        targets = [100] + [unit * j // cost for j in (2, 4, 8, 16, 32, 50)]
        with backend_b(spark, f, B, use_antithetic=paired, chunk_size=128,
                       seed=cfg["seeds"]["master"]) as run:
            for s, n in enumerate(targets):
                for state in states:
                    state.predict(n)
                result = run(X, n-prev, s)
                calls += result.metrics["f_evaluations"]
                prev = n
                ci = [state.observe(result.stats.row(i)) for i,state in enumerate(states)]
                if s == 0:
                    continue
                assert calls == n*cost and calls % unit == 0
                assert max(check(state.total, fx[i]) for i,state in enumerate(states)) < 1e-10
                eps = np.stack([r.eps_sym for r in ci])
                signed = np.stack([r.signs != 0 for r in ci])
                for tau in cfg["exp4"]["tau_grid"]:
                    out(scope="batch", paired=paired, units=n, evaluations=calls, tau=tau,
                        mean_sym=eps.mean(), max_sym=eps.max(), sign_pct=100*signed.mean(),
                        precision_count=(eps <= tau).all(1).sum(),
                        sign_or_precision_count=((eps <= tau) | signed).all(1).sum())
                print("matched", paired, n, calls, eps.mean(), flush=True)


def main():
    cfg = setup(4)
    s, bounds = cfg["exp4"], cfg["shap"]
    grid, delta = bounds["m_schedule"], bounds["delta"]
    summary, raw = Log("exp4_adaptive"), Log("exp4_instances")
    stage_log, theory = Log("exp4_stages"), Log("exp4_hoeffding")
    with session("Exp4 retirement and paired units") as spark:
        _, f = model("rf")
        ids, X = sample(spark, "x_exp", s["k"])
        _, B = sample(spark, "background_exact", 250)
        k, d = X.shape
        fx = f(X)
        for paired in s["antithetic_grid"]:
            with backend_b(spark, f, B, partitions=bounds["partitions"], chunk_size=128,
                           seed=cfg["seeds"]["master"], use_antithetic=paired) as run:
                run(X[:2], 128, 99)  # untimed warm-up
                kwargs = dict(scope="batch", m_schedule=grid, delta=delta, eb_c=bounds["eb_c"])
                start = perf_counter()
                full = adaptive_shap(run, X, d, 1e-12, **kwargs)
                full_time = perf_counter()-start
                assert all(r.n == grid[-1] for r in full.receipts)
                full_calls = full.f_evaluations
                print("full", paired, full_calls, full_time, flush=True)
                for tau in s["tau_grid"]:
                    n_h = ceil(2*log(2*k*d/delta)/tau**2)
                    calls_h = accounting(n_h,k,d,paired)["f_evaluations"]
                    theory(paired=paired, tau=tau, scope="batch", units=n_h,
                           evaluations=calls_h, theoretical_only=True)
                    for method in ["mp6", *s["stop_modes"]]:
                        start = perf_counter()
                        if method == "mp6":
                            res = mp_run(run,X,grid,delta,tau)
                        else:
                            res = adaptive_shap(run,X,d,tau,stop_mode=method,**kwargs)
                        elapsed = perf_counter()-start
                        keys = dict(paired=paired, tau=tau, method=method, scope="batch")
                        costs = np.zeros(k)
                        for stage in res.stages:
                            idx = stage["active"]
                            # Apportion the one shared background score equally.
                            costs[idx] += stage["f_evaluations"]/len(idx)
                            stage_log(**keys, stage=stage["stage"], target=stage["target"],
                                      active=idx, calls=stage["f_evaluations"],
                                      edge_bytes=stage["reduction_edge_bytes"])
                        assert abs(costs.sum() - res.f_evaluations) < 1e-6
                        ns, signs, hits = [], [], []
                        for r in res.receipts:
                            ci = r.ci
                            residual = abs(ci.phi.sum() + r.baseline - fx[r.instance])
                            assert residual < 1e-10
                            ns.append(r.n)
                            signs.append(np.count_nonzero(ci.signs))
                            hits.append(r.certified)
                            raw(**keys, row_id=ids[r.instance], stage=r.stage, units=r.n,
                                permutations=r.n*(1+paired), allocated_evaluations=costs[r.instance],
                                certified=r.certified, signs=signs[-1], max_sym=ci.eps_sym.max(),
                                residual=residual, baseline=r.baseline)
                        summary(**keys, mean_units=np.mean(ns), median_units=np.median(ns),
                                mean_perms=np.mean(ns)*(1+paired), median_perms=np.median(ns)*(1+paired),
                                mean_evals=costs.mean(), median_evals=np.median(costs),
                                evaluations=res.f_evaluations, full_evals=full_calls, seconds=elapsed,
                                full_seconds=full_time, time_saved_pct=100*(1-elapsed/full_time),
                                eval_saved_pct=100*(1-res.f_evaluations/full_calls),
                                vs_theory_pct=100*(1-res.f_evaluations/calls_h),
                                certified=sum(hits), sign_pct=100*sum(signs)/(k*d), hist=dict(Counter(ns)))
                        print(keys, Counter(ns), sum(hits), elapsed, flush=True)
        matched(spark,f,X,B,cfg,fx)


if __name__ == "__main__":
    main()
