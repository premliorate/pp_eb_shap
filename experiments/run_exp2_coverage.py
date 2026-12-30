"""200 independent RF paths in a single Spark application.

One task processes each trial serially using the Backend B draw_chunks kernel.
Only trial-level outcomes return. A continuous-coverage failure means at least
one interval excluded the fixed truth, not an operational oracle stopping rule.
"""
import json
from math import sqrt
from statistics import NormalDist

import numpy as np

from experiments.common import Log, RESULTS, model, sample, session, setup
from src.sequential_shap import draw_chunks, stream
from src.stats_bounds import BlockPrPlEB, Moments, hoeffding, maurer_pontil


def wilson(hits, n):
    z = NormalDist().inv_cdf(.975)
    p = hits/n
    center = (p + z*z/(2*n))/(1 + z*z/n)
    half = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/(1 + z*z/n)
    return (0 if not hits else center-half, 1 if hits == n else center+half)


def trial(seed, data):
    f, X, B, truth, cfg = data
    s = cfg["exp2"]
    fixed, tau = s["fixed_m"], s["tau"]
    grid = cfg["shap"]["m_schedule"]
    delta = cfg["shap"]["delta"]
    state = BlockPrPlEB(1, 10, scope=s["scope"], delta=delta, eb_c=cfg["shap"]["eb_c"])
    z = NormalDist().inv_cdf(1-delta/2)
    z_bonf = NormalDist().inv_cdf(1-delta/20)
    continuous = Moments.empty(1, 10)
    rows = {}
    first_miss = {}

    def save(key, hit, n, certified=None):
        rows[key] = (int(hit), n, certified)

    prev = 0
    for stage, n in enumerate(grid):
        state.predict(n)
        block = Moments.empty(1, 10)
        for units, bases in draw_chunks(f, X, B, np.arange(10), n-prev,
                                        stream(seed, stage, 0), 128, False):
            for unit, base in zip(units, bases):
                block.update(unit, base)
                if n <= fixed:
                    continuous.update(unit, base)
                    t = continuous.n
                    if t >= s["wald_start"]:
                        err = abs(continuous.mean[0] - truth)
                        se = np.sqrt(continuous.variance[0]/t)
                        for label, miss in (("wald", (err > z*se).any()),
                                            ("bonf_wald", (err > z_bonf*se).any()),
                                            ("elevation", err[0] > z*se[0])):
                            if miss:
                                first_miss.setdefault(label, t)
                            if t == fixed:
                                save(label+"_fixed", not miss, t)
                                save(label+"_anytime", label not in first_miss, t)
        ci = state.observe(block.row(0))
        prev = n
        if ci is None:
            continue
        covered = (abs(ci.center - truth) <= ci.radius).all()
        if n == fixed:
            err = abs(ci.phi - truth)
            save("hoeffding", (err <= hoeffding(n, 1, 10, delta)).all(), n)
            mp = maurer_pontil(state.total.variance, n, 1, 10, delta)
            save("mp1", (err <= mp).all(), n)
            save("prpl", covered, n)
        for mode in ("precision", "sign_or_precision"):
            ok = ci.eps_sym <= tau
            if mode == "sign_or_precision":
                ok |= ci.signs != 0
            if mode not in rows and (ok.all() or n == grid[-1]):
                save(mode, covered, n, int(ok.all()))
        if n >= fixed and "precision" in rows and "sign_or_precision" in rows:
            break
    assert len(rows) == 11
    return seed, rows, first_miss


def main():
    cfg = setup(2)
    s = cfg["exp2"]
    seeds = [int(child.generate_state(1, dtype=np.uint64)[0]) for child in
             np.random.SeedSequence(cfg["seeds"]["coverage"]).spawn(s["repetitions"])]
    assert len(set(seeds)) == len(seeds)
    log, summary = Log("exp2_trials"), Log("exp2_coverage")
    outcomes = {}
    ref = json.loads((RESULTS / "exact_rf_d10.json").read_text())
    with session("Exp2 parallel independent RF trials") as spark:
        pipeline, f = model("rf")
        ids, X = sample(spark, "x_exp", 1)
        bids, B = sample(spark, "background_exact", 250)
        assert ref["row_id"] == ids[0] and ref["background_ids"] == bids.tolist()
        assert ref["model_uid"] == pipeline.uid
        sc = spark.sparkContext
        bc = sc.broadcast((f, X, B, np.array(ref["phi"]), cfg))
        try:
            for batch in range(0, len(seeds), 40):
                block = seeds[batch:batch + 40]
                results = sc.parallelize(block, len(block)).map(lambda seed: trial(seed, bc.value))
                # Collect bounded audit flags only, never sample paths.
                for seed, rows, misses in results.collect():
                    for name, (hit, n, certified) in rows.items():
                        log(method=name, seed=seed, row_id=ids[0], scope="single", n=n,
                            hit=hit, certified=certified,
                            first_miss=misses.get(name.removesuffix("_anytime")))
                        outcomes.setdefault(name, []).append((hit, n))
                print("Completed", batch+len(block), "trials", flush=True)
        finally:
            bc.destroy()
    for name, records in outcomes.items():
        assert len(records) == s["repetitions"]
        hits = sum(x[0] for x in records)
        low, high = wilson(hits, len(records))
        summary(method=name, hits=hits, trials=len(records), coverage=hits/len(records),
                low=low, high=high, mean_m=np.mean([r[1] for r in records]))
        print(name, hits, len(records), low, high)


if __name__ == "__main__":
    main()
