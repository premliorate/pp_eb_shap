"""BD-23 benchmark stages. Run as a module from the project root."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier, LinearSVC, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from experiments.common import check, session, write_json
from experiments.run_exp5_scalability import Peak
from src.adaptive_controller import adaptive_shap
from src.exact_shap import exact_shap
from src.ids_data_pipeline import CACHE, OUT, SOURCES
from src.model_extractors import extract_model
from src.sequential_shap import sequential_shap
from src.spark_shap_backend_a import spark_shap_a
from src.spark_shap_backend_b import backend_b, spark_shap_b
from src.stats_bounds import BlockPrPlEB, hoeffding, maurer_pontil

KINDS = ("LR", "SVC", "GBT")
SEED = 2031


def log(table, keys, **row):
    """Upsert completed jobs so a later stage can be resumed independently."""
    path = OUT / f"ids_{table}.csv"
    rows = []
    if path.exists():
        with path.open() as f:
            rows = [r for r in csv.DictReader(f) if any(r[k] != str(row[k]) for k in keys.split())]
    with path.with_suffix(".tmp").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerows(rows)
        w.writerow(row)
    path.with_suffix(".tmp").replace(path)
    print(table, *[row[k] for k in keys.split()], flush=True)


def info(ds):
    return json.loads((OUT / "ids_datasets_manifest.json").read_text())[ds]


def fields(meta, mode):
    return [f"x{i}" for i in (meta["top"] if mode == "ten" else range(meta["d"]))]


def path(ds, mode, kind):
    return str(CACHE / ds / f"model_{mode}_{kind}")


def samples(ds, mode):
    a = np.load(CACHE / ds / "sample.npz")
    cols = info(ds)["top"] if mode == "ten" else slice(None)
    return tuple(np.ascontiguousarray(a[k][:, cols]) for k in ["X", "B"])


def validate(pred, split):
    data = pred.where(F.col("split") == split)
    auc = BinaryClassificationEvaluator(numBins=0).evaluate(data)
    c = {
        (int(r.label), int(r.prediction)): r["count"]
        for r in data.groupBy("label", "prediction").count().toLocalIterator()
    }
    tp, tn = c.get((1, 1), 0), c.get((0, 0), 0)
    n = sum(c.values())
    return {
        split + "_auc": auc,
        split + "_accuracy": (tp + tn) / n,
        split + "_f1": 2 * tp / (n - tn + tp),
    }


def fit(spark, ds, modes, kinds):
    meta = info(ds)
    src = spark.read.parquet(str(CACHE / ds / "prepared"))
    allcols = fields(meta, "full")
    ids = meta["B"] + meta["X"] + meta["parity"]
    sample = src.where(F.col("row_id").isin(ids)).select("row_id", *allcols).cache()
    a = {r[0]: r[1:] for r in sample.toLocalIterator()}
    assert len(a) == len(ids)
    np.savez(CACHE / ds / "sample.npz", **{k: np.array([a[i] for i in meta[k]]) for k in ("X", "B")})
    for mode in modes:
        cols = fields(meta, mode)
        train = src.where("split='train'").select("label", *cols)
        for kind in kinds:
            clf = dict(
                LR=LogisticRegression(maxIter=20, regParam=0.01),
                SVC=LinearSVC(maxIter=20, regParam=0.05),
                GBT=GBTClassifier(
                    seed=2029, maxDepth=3, maxIter=6, maxBins=32, maxMemoryInMB=128, stepSize=0.1
                ),
            )[kind]
            stages = [VectorAssembler(inputCols=cols, outputCol="features" if kind == "GBT" else "v")]
            if kind != "GBT":
                stages.append(
                    StandardScaler(inputCol="v", outputCol="features", withMean=True, withStd=True)
                )
            print("fit", ds, mode, kind, flush=True)
            start = perf_counter()
            model = Pipeline(stages=stages + [clf]).fit(train)
            elapsed = perf_counter() - start
            model.write().overwrite().save(path(ds, mode, kind))
            f = extract_model(model)
            col = vector_to_array("rawPrediction" if kind == "SVC" else "probability")[1]
            parity = model.transform(sample.where(F.col("row_id").isin(meta["parity"]))).select(
                *cols, col
            )
            data = np.array([tuple(r) for r in parity.toLocalIterator()])
            err = float(abs((f.margin if kind == "SVC" else f)(data[:, :-1]) - data[:, -1]).max())
            assert len(data) == 1000 and err < 1e-6, err
            pred = (
                model.transform(src.where("split!='train'"))
                .select("split", "label", "prediction", "rawPrediction")
                .cache()
            )
            try:
                metrics = {**validate(pred, "val"), **validate(pred, "test")}
            finally:
                pred.unpersist(blocking=True)
            log(
                "models",
                "dataset mode model",
                dataset=ds,
                mode=mode,
                model=kind,
                d=len(cols),
                q=10 if mode == "ten" else meta["q"],
                n_train=sum(meta["split_counts"]["train"]),
                parity_n=len(data),
                parity=err,
                score="margin" if kind == "SVC" else "probability",
                fit_s=elapsed,
                **metrics,
            )
    sample.unpersist(blocking=True)


def agreement(truth, phi, sign):
    from scipy.stats import rankdata

    def rho(a, b):
        x, y = rankdata(a), rankdata(b)
        if x.std() * y.std() == 0:
            return np.nan
        return np.corrcoef(x, y)[0, 1]

    a, b = [np.round(np.abs(x), 14) for x in (truth, phi)]
    values = {}
    for k in (3, 5):
        js, prec, rs = [], [], []
        for x, y in zip(a, b):
            first, second = [np.argsort(-v, kind="stable")[:k] for v in (x, y)]
            union = np.union1d(first, second)
            hit = 2 * k - len(union)
            js.append(hit / len(union))
            prec.append(hit / k)
            rs.append(rho(x[union], y[union]))
        values[f"jaccard{k}"] = np.mean(js)
        values[f"precision{k}"] = np.mean(prec)
        values[f"rho{k}"] = np.nanmean(rs) if np.isfinite(rs).any() else None
        values[f"rho{k}_n"] = int(np.isfinite(rs).sum())
    cert = sign != 0
    values.update(
        spearman=np.nanmean([rho(x, y) for x, y in zip(a, b)]),
        sign_n=cert.sum(),
        sign_correct=(np.sign(truth[cert]) == sign[cert]).sum(),
        sign_agreement=np.mean(np.sign(truth[cert]) == sign[cert]) if cert.any() else None,
    )
    return values


def fidelity(spark, ds, kind):
    X, B = samples(ds, "ten")
    X = X[:5]
    f = extract_model(PipelineModel.load(path(ds, "ten", kind)))
    start = perf_counter()
    truth = exact_shap(f, X, B)
    secs = perf_counter() - start
    assert np.max(abs(truth.phi.sum(1) + truth.baseline - f(X))) < 1e-10
    detail = dict(
        dataset=ds,
        model=kind,
        ids=info(ds)["X"][:5],
        names=info(ds)["top_names"],
        exact=truth.phi.tolist(),
        baseline=float(truth.baseline),
        scores=f(X).tolist(),
        exact_seconds=secs,
        exact_evals=int(truth.f_evaluations),
        stages={},
    )
    states = [BlockPrPlEB(5, 10) for _ in X]
    prev = 0
    with backend_b(spark, f, B, partitions=8, seed=SEED, chunk_size=128) as run:
        for s, m in enumerate([100, 500, 1000, 2000, 5000]):
            for st in states:
                st.predict(m)
            r = run(X, m - prev, s)
            prev = m
            intervals = [st.observe(r.stats.row(j)) for j, st in enumerate(states)]
            if not s:
                continue
            phi = np.stack([c.phi for c in intervals])
            sign = np.stack([c.signs for c in intervals])
            eps = np.stack([c.eps_sym for c in intervals])
            base = np.array([st.total.mean_fz for st in states])
            resid = abs(phi.sum(1) + base - f(X)).max()
            assert resid < 1e-10
            mp = maurer_pontil(np.stack([st.total.variance for st in states]), m, 5, 10, T=6)
            diff = phi - truth.phi
            log(
                "fidelity_topk",
                "dataset model m",
                dataset=ds,
                model=kind,
                m=m,
                k_scope=5,
                mae=abs(diff).mean(),
                rmse=np.sqrt((diff**2).mean()),
                max_error=abs(diff).max(),
                residual=resid,
                prpl_sym=eps.mean(),
                prpl_max=eps.max(),
                mp6=mp.mean(),
                hoeffding=hoeffding(m, 5, 10),
                **agreement(truth.phi, phi, sign),
            )
            detail["stages"][m] = dict(
                phi=phi.tolist(),
                eps_sym=eps.tolist(),
                sign=sign.tolist(),
                baseline=base.tolist(),
                lower=[c.lower.tolist() for c in intervals],
                upper=[c.upper.tolist() for c in intervals],
            )
    write_json(OUT / f"exact_{ds}_{kind}.json", detail)


def adaptive(spark, ds, kind):
    X, B = samples(ds, "full")
    meta = info(ds)
    q = meta["q"]
    f = extract_model(PipelineModel.load(path(ds, "full", kind)))
    runs = [("precision", 1e-12)] + [
        (mode, tau) for tau in (0.03, 0.02) for mode in ("precision", "sign_or_precision")
    ]
    full = {}
    spark_shap_b(spark, f, X[:2], B, 128, seed=2010, partitions=8, feature_groups=meta["groups"])
    for mode, tau in runs:
        with Peak(spark) as peak:
            start = perf_counter()
            with backend_b(
                spark, f, B, feature_groups=meta["groups"], partitions=8, seed=SEED, chunk_size=128
            ) as run:
                result = adaptive_shap(run, X, q, tau, stop_mode=mode)
            wall = perf_counter() - start
        n = np.array([r.n for r in result.receipts])
        if tau < 1e-10:
            assert (n == 16000).all()
            ref_evals, ref_wall = result.f_evaluations, wall
            mode = "fixed"
            tau = 0
        score = f(X)
        resid = max(abs(r.ci.phi.sum() + r.baseline - score[r.instance]) for r in result.receipts)
        assert resid < 1e-10
        log(
            "adaptive",
            "dataset model mode tau",
            dataset=ds,
            model=kind,
            mode=mode,
            tau=tau,
            q=q,
            k_scope=30,
            mean_m=n.mean(),
            median_m=np.median(n),
            per_flow_m=json.dumps(n.tolist()),
            histogram=json.dumps({str(x): int((n == x).sum()) for x in np.unique(n)}),
            completed=sum(int(r.certified) for r in result.receipts),
            signed=np.mean([np.mean(r.ci.signs != 0) for r in result.receipts]),
            residual=resid,
            evals=result.f_evaluations,
            eval_saving=1 - result.f_evaluations / ref_evals,
            wall_s=wall,
            wall_saving=1 - wall / ref_wall,
            peak_rss=int(peak.values[2]),
            payload=sum(a["reduction_edge_bytes"] for a in result.stages),
            raw=sum(a["raw_sample_bytes"] for a in result.stages),
            rdd_write=sum(a["rdd_shuffle_write_bytes"] for a in result.stages),
        )
        if mode == "precision" and tau == 0.02:
            for r in result.receipts:
                j = r.instance
                full[meta["X"][j]] = dict(
                    label=j % 2,
                    score=float(score[j]),
                    m=r.n,
                    base=r.baseline,
                    phi=r.ci.phi.tolist(),
                    sign=r.ci.signs.tolist(),
                    eps=r.ci.eps_sym.tolist(),
                    lo=r.ci.lower.tolist(),
                    hi=r.ci.upper.tolist(),
                    complete=r.certified,
                )
            write_json(OUT / f"receipts_{ds}_{kind}.json", full)


def ablation(spark):
    X, B = samples("NSL", "ten")
    f = extract_model(PipelineModel.load(path("NSL", "ten", "GBT")))
    truth = np.array(json.loads((OUT / "exact_NSL_GBT.json").read_text())["exact"])
    for paired, schedule in [(False, [100, 500, 1000, 2000]), (True, [100, 275, 550, 1100])]:
        for j, x in enumerate(X[:5]):
            state = BlockPrPlEB(1, 10)
            total = prev = 0
            with backend_b(spark, f, B, partitions=4, seed=SEED + j, use_antithetic=paired) as run:
                for s, m in enumerate(schedule):
                    state.predict(m)
                    result = run(x, m - prev, s)
                    ci = state.observe(result.stats.row(0))
                    total += result.metrics["f_evaluations"]
                    prev = m
            assert total == 22000
            log(
                "ablation",
                "flow paired",
                flow=info("NSL")["X"][j],
                paired=paired,
                units=m,
                evals=total,
                mae=abs(ci.phi - truth[j]).mean(),
                mean_radius=ci.eps_sym.mean(),
                variance=state.total.variance.mean(),
            )


def timing(
    task,
    backend,
    cores,
    p,
    k,
    m,
    rep,
    seconds,
    metrics=None,
    resid=None,
    speed=None,
    seed=None,
    mass=None,
    radius=None,
):
    metrics = metrics or {}
    log(
        "scaling_multirun",
        "task backend cores partitions k m rep",
        task=task,
        dataset="CIC" if task == "rows" else "NSL",
        model="LR" if task == "rows" else "GBT",
        backend=backend,
        cores=cores,
        partitions=p,
        k=k,
        m=m,
        rep=rep,
        seconds=seconds,
        flows_min=k * 60 / seconds,
        speedup=speed,
        efficiency=speed / cores if speed else None,
        evals=metrics.get("f_evaluations"),
        payload=metrics.get("reduction_edge_bytes"),
        raw=metrics.get("raw_sample_bytes"),
        sql_read=metrics.get("sql_shuffle_read_bytes"),
        sql_write=metrics.get("sql_shuffle_write_bytes"),
        rdd_write=metrics.get("rdd_shuffle_write_bytes"),
        residual=resid,
        seed=seed,
        mean_abs=mass,
        mean_eps=radius,
    )


def rows(spark, ds):
    import platform

    import psutil
    import pyspark

    from src.ids_rows import verify, worker

    system = spark.sparkContext._jvm.java.lang.System
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    write_json(
        OUT / "hardware.json",
        dict(
            cpu=cpu,
            os=platform.freedesktop_os_release()["PRETTY_NAME"],
            kernel=platform.release(),
            python=platform.python_version(),
            numpy=np.__version__,
            spark=pyspark.__version__,
            ram=psutil.virtual_memory().total,
            physical=psutil.cpu_count(False),
            logical=psutil.cpu_count(),
            java=system.getProperty("java.runtime.version"),
            java_home=system.getProperty("java.home"),
            model_seed=2029,
            split_seed=2027,
            sample_seed=2028,
            shap_seed=SEED,
            coverage_seed=6023,
        ),
    )
    if ds != "CIC":
        return
    meta = info(ds)
    f = extract_model(PipelineModel.load(path(ds, "ten", "LR")))
    X, B = samples(ds, "ten")
    write_json(OUT / "row_kernel_check.json", verify(f, X, B))
    bc = spark.sparkContext.broadcast((f, B))
    try:
        spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", 4096)
        data = spark.read.parquet(str(CACHE / ds / "prepared"))
        for n in [50000, 100000, 250000, 500000, meta["rows"]]:
            start = perf_counter()
            subset = data.where(F.col("row_id") < n).select(*fields(meta, "ten")).repartition(16)
            results = subset.mapInPandas(worker(bc), "n long, error double, mass double, radius double")
            total, err, mass, radius, batches = results.agg(
                F.sum("n"), F.max("error"), F.sum("mass"), F.sum("radius"), F.count("*")
            ).first()
            wall = perf_counter() - start
            assert total == n and err < 1e-10
            timing(
                "rows",
                "row-parallel",
                8,
                16,
                n,
                500,
                1,
                wall,
                {"f_evaluations": 500 * (10 * n + batches)},
                err,
                seed=30000,
                mass=mass / (10 * n),
                radius=radius / (10 * n),
            )
    finally:
        bc.destroy()


def scaling(cap=False):
    from statistics import mean, stdev

    import pandas as pd

    X, B = samples("NSL", "ten")
    reference = {}
    summary = []
    for cores in [8] if cap else [1, 2, 4, 8]:
        with session("BD23 speed", cores) as spark:
            model = PipelineModel.load(path("NSL", "ten", "GBT"))
            f = extract_model(model)

            def bench(backend, p, k, m, seed, f=f, model=model):
                start = perf_counter()
                if backend == "B":
                    result = spark_shap_b(spark, f, X[:k], B, m, seed=seed, partitions=p)
                elif backend == "A":
                    result = spark_shap_a(spark, model, X[:k], B, m, seed=seed, partitions=p)
                else:
                    result = sequential_shap(f, X[:k], B, m, seed=seed)
                return perf_counter() - start, result.metrics, check(result.stats, f(X[:k]))

            k, m = 20, 2000
            bench("B", cores, k, m, 4000)
            if cap:
                best = int(pd.read_csv(OUT / "speed_summary.csv").iloc[-1]["p"])
                bench("A", best, 1, 100, 5100)
                for backend in ["NumPy", "B", "A"]:
                    p = 1 if backend == "NumPy" else best
                    secs, metrics, res = bench(backend, p, 20, 5000, 5200)
                    timing("cross", backend, cores, p, 20, 5000, 1, secs, metrics, res, seed=5200)
                return
            tune = {}
            for p in [cores, 2 * cores, 4 * cores]:
                secs, metrics, res = bench("B", p, k, m, 4001)
                tune[p] = secs
                timing("tune", "B", cores, p, k, m, 0, secs, metrics, res, seed=4001)
            best = min(tune, key=tune.get)
            times, speeds = [], []
            for rep in range(1, 6):
                secs, metrics, res = bench("B", best, k, m, 5000 + rep)
                if cores == 1:
                    reference[rep] = secs
                speed = reference[rep] / secs
                speeds.append(speed)
                times.append(secs)
                timing("speed", "B", cores, best, k, m, rep, secs, metrics, res, speed, 5000 + rep)
            summary.append(
                dict(
                    cores=cores,
                    p=best,
                    seconds=mean(times),
                    sd=stdev(times),
                    speedup=mean(speeds),
                    speed_sd=stdev(speeds),
                    efficiency=mean(speeds) / cores,
                    eff_sd=stdev(speeds) / cores,
                )
            )
            pd.DataFrame(summary).to_csv(OUT / "speed_summary.csv", index=False)
            if cores == 8:
                bench("A", best, 1, 100, 5100)
                for k, m in [(1, 200), (5, 500), (20, 2000)]:
                    for backend in ["NumPy", "B", "A"]:
                        p = 1 if backend == "NumPy" else best
                        secs, metrics, res = bench(backend, p, k, m, 5200)
                        timing("cross", backend, cores, p, k, m, 1, secs, metrics, res, seed=5200)


def trial(seed, params):
    from statistics import NormalDist

    from src.sequential_shap import draw_chunks, stream
    from src.stats_bounds import Moments

    f, X, B, truth = params
    states = [BlockPrPlEB(3, 10) for _ in X]
    running = Moments.empty(3, 10)
    z = np.array([NormalDist().inv_cdf(1 - 0.025 / n) for n in (1, 30)])
    worst = np.zeros(2, bool)
    results = {}
    prev = 0
    for s, m in enumerate([100, 500, 1000, 2000, 4000, 8000, 16000]):
        for state in states:
            state.predict(m)
        block = Moments.empty(3, 10)
        for units, bases in draw_chunks(
            f, X, B, np.arange(10), m - prev, stream(seed, s, 0), 128, False
        ):
            for unit, base in zip(units, bases):
                block.update(unit, base)
                if m <= 2000:
                    running.update(unit, base)
                    if running.n >= 100:
                        se = np.sqrt(running.variance / running.n)
                        fixed = (abs(running.mean - truth) > z[:, None, None] * se).any((1, 2))
                        worst |= fixed
        intervals = [st.observe(block.row(j)) for j, st in enumerate(states)]
        prev = m
        if not s:
            continue
        hit = all((abs(ci.center - t) <= ci.radius).all() for ci, t in zip(intervals, truth))
        if m == 2000:
            for i, method in enumerate(["wald", "bonf_wald"]):
                results[method + "_fixed"] = (int(not fixed[i]), m)
                results[method + "_anytime"] = (int(not worst[i]), m)
            diff = abs(running.mean - truth)
            results["hoeffding"] = (int((diff <= hoeffding(m, 3, 10)).all()), m)
            results["mp1"] = (int((diff <= maurer_pontil(running.variance, m, 3, 10)).all()), m)
            results["prpl"] = (int(hit), m)
        for mode in ("precision", "sign_or_precision"):
            done = all(
                ((ci.eps_sym <= 0.02) | ((ci.signs != 0) & (mode != "precision"))).all()
                for ci in intervals
            )
            if mode not in results and (done or m == 16000):
                results[mode] = (int(hit), m, int(done))
        if len(results) == 9:
            break
    return seed, results


def coverage(spark):
    from experiments.run_exp2_coverage import wilson

    X, B = samples("NSL", "ten")
    f = extract_model(PipelineModel.load(path("NSL", "ten", "LR")))
    truth = np.array(json.loads((OUT / "exact_NSL_LR.json").read_text())["exact"])[:3]
    seeds = [
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in np.random.SeedSequence(6023).spawn(200)
    ]
    sc = spark.sparkContext
    bc = sc.broadcast((f, X[:3], B, truth))
    try:
        res = dict(sc.parallelize(seeds, 32).map(lambda seed: trial(seed, bc.value)).toLocalIterator())
    finally:
        bc.destroy()
    assert len(res) == 200
    write_json(OUT / "ids_trials.json", res)
    for method in res[seeds[0]]:
        hits = sum(r[method][0] for r in res.values())
        lo, hi = wilson(hits, 200)
        log(
            "coverage",
            "dataset method",
            dataset="NSL",
            model="LR",
            k=3,
            method=method,
            hits=hits,
            trials=200,
            coverage=hits / 200,
            low=lo,
            high=hi,
            mean_m=np.mean([r[method][1] for r in res.values()]),
            completed=sum(r[method][2] for r in res.values())
            if len(res[seeds[0]][method]) == 3
            else None,
        )
    with (OUT.parent / "exp2_coverage.csv").open() as f:
        for r in csv.DictReader(f):
            if r["method"] in res[seeds[0]]:
                log(
                    "coverage",
                    "dataset method",
                    dataset="Covertype",
                    model="RF",
                    k=1,
                    **r,
                    completed=None,
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=["train", "fidelity", "adaptive", "ablation", "rows", "scaling", "cap", "coverage"],
    )
    parser.add_argument("--datasets", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument("--modes", nargs="+", default=["ten", "full"], choices=["ten", "full"])
    parser.add_argument("--models", nargs="+", default=KINDS, choices=KINDS)
    args = parser.parse_args()
    if args.stage in ("scaling", "cap"):
        scaling(args.stage == "cap")
        return
    with session("BD23 " + args.stage, 8) as spark:
        spark.conf.set("spark.sql.files.maxPartitionBytes", 16 * 1024 * 1024)
        if args.stage == "ablation":
            ablation(spark)
            return
        if args.stage == "coverage":
            coverage(spark)
            return
        for ds in args.datasets:
            if args.stage == "train":
                fit(spark, ds, args.modes, args.models)
            elif args.stage == "rows":
                rows(spark, ds)
            else:
                for kind in args.models:
                    {"fidelity": fidelity, "adaptive": adaptive}[args.stage](spark, ds, kind)


if __name__ == "__main__":
    main()
