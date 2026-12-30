"""Nested samples on one prespecified held-out plot. Pilot has no PrPl interval."""
from time import perf_counter

import numpy as np

from experiments.common import Log, RESULTS, check, model, sample, session, setup, write_json
from src.exact_shap import exact_shap
from src.spark_shap_backend_b import backend_b
from src.stats_bounds import BlockPrPlEB, hoeffding, maurer_pontil


def main():
    cfg = setup(1)
    log, features = Log("exp1_accuracy"), Log("exp1_features")
    delta = cfg["shap"]["delta"]
    with session("Exp1 accuracy") as spark:
        ids, X = sample(spark, "x_exp", 1)
        bids, B = sample(spark, "background_exact", 250)
        for kind in ("rf", "lr", "mlp"):
            pipeline, f = model(kind)
            fx = f(X)[0]
            start = perf_counter()
            truth = exact_shap(f, X, B)
            exact = truth.phi[0]
            assert abs(exact.sum() + truth.baseline - fx) < 1e-10
            write_json(RESULTS / f"exact_{kind}_d10.json", {
                "row_id": int(ids[0]), "model_uid": pipeline.uid,
                "background_ids": bids.tolist(), "prediction": fx,
                "phi": exact.tolist(), "baseline": truth.baseline,
                "variance": truth.variance[0].tolist(), "seconds": perf_counter() - start,
                "evaluations": truth.f_evaluations})
            print(kind, "exact", exact, flush=True)
            state = BlockPrPlEB(1, 10, scope="single", delta=delta, eb_c=cfg["shap"]["eb_c"])
            prev = 0
            with backend_b(spark, f, B, seed=cfg["seeds"]["master"], chunk_size=128) as run:
                for i, m in enumerate(cfg["exp1"]["m_grid"]):
                    bet = state.predict(m)
                    start = perf_counter()
                    stage = run(X, m - prev, i)
                    ci = state.observe(stage.stats.row(0))
                    elapsed = perf_counter() - start
                    prev = m
                    stats = state.total
                    error = abs(stats.mean - exact)
                    h = hoeffding(m, 1, 10, delta)
                    mp = maurer_pontil(stats.variance, m, 1, 10, delta)
                    mp6 = maurer_pontil(stats.variance, m, 1, 10, delta, T=6)
                    info = dict(model=kind, row_id=ids[0], scope="single", delta=delta, m=m)
                    radii = {"mp1": mp, "mp6": mp6, "prpl": ci.radius if ci else None,
                             "sym": ci.eps_sym if ci else None}
                    summary = {}
                    for name, r in radii.items():
                        summary[name + "_mean"] = r.mean() if r is not None else None
                        summary[name + "_max"] = r.max() if r is not None else None
                        summary["hoeff_over_" + name] = h / r.mean() if r is not None else None
                    log(**info, mae=error.mean(), rmse=np.sqrt(np.mean(error**2)),
                        max_error=error.max(), residual=check(stats, fx), baseline=stats.mean_fz,
                        hoeffding=h, **summary, mp6_over_sym=mp6.mean()/ci.eps_sym.mean() if ci else None,
                        stage_seconds=elapsed, stage_metrics=stage.metrics)
                    for j in range(10):
                        features(**info, feature=j, phi=stats.mean[j], exact=exact[j],
                                 variance=stats.variance[j], bet=bet[j], hoeffding=h,
                                 center=ci.center[j] if ci else None,
                                 **{k: v[j] if v is not None else None for k,v in radii.items()})
                    print(kind, m, "MAE", error.mean(), "mean sym", summary["sym_mean"], flush=True)


if __name__ == "__main__":
    main()
