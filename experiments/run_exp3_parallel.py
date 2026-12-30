"""One timed end-to-end action per cell following untimed per-master warm-ups.

T1 is the same backend with P=1 under that master. Also record speedup
relative to local[1], P=1. Same (K,m) across paths, sharing z only in NumPy.
"""
import json
from time import perf_counter

import numpy as np

from experiments.common import Log, RESULTS, check, model, sample, session, setup, write_json
from src.sequential_shap import sequential_shap
from src.spark_shap_backend_a import spark_shap_a
from src.spark_shap_backend_b import spark_shap_b


def main():
    cfg = setup(3)
    s = cfg["exp3"]
    seed = cfg["seeds"]["master"]
    hw = json.loads((RESULTS / "hardware_info.json").read_text())
    if "i5-13420H" in hw["cpu"]:
        hw["layout"] = "4 P cores with SMT + 4 E cores, no task pinning"
    write_json(RESULTS / "exp3_host.json", hw)
    log = Log("exp3_parallel")
    baseline = {}
    large = (s["k"], s["m"])
    paths = ["numpy", "A", "B"]
    for cores in s["cores"]:
        with session(f"Exp3 RF local[{cores}]", cores) as spark:
            pipe, f = model("rf")
            _, X = sample(spark, "x_exp", s["k"])
            _, B = sample(spark, "background_exact", 250)
            fx = f(X)

            def timed(path, p, k, m):
                args = dict(seed=seed, chunk_size=128)
                start = perf_counter()
                if path == "numpy":
                    r = sequential_shap(f, X[:k], B, m, **args)
                elif path == "A":
                    r = spark_shap_a(spark, pipe, X[:k], B, m, partitions=p, **args)
                else:
                    r = spark_shap_b(spark, f, X[:k], B, m, partitions=p, **args)
                return r, perf_counter() - start

            for path in paths:
                timed(path, cores if path != "numpy" else 1, 2, 100)
            cells = [(1, *large, ["numpy"])] if cores == 1 else []
            if cores == 8:
                for k,m in [(1,200), (5,500)]:
                    cells.extend([(1,k,m,["numpy"]), (8,k,m,["B","A"])])
            for i, p in enumerate(s["partitions"]):
                cells.append((p, *large, ["A","B"] if i % 2 else ["B","A"]))
            times = {}
            for p, k, m, methods in cells:
                means = {}
                for path in methods:
                    result, elapsed = timed(path, p, k, m)
                    means[path] = result.stats.mean
                    residual = check(result.stats, fx[:k])
                    metrics = result.metrics
                    speed = absolute = None
                    if (k, m) == large and path != "numpy":
                        if p == 1:
                            times[path] = elapsed
                            baseline.setdefault(path, elapsed)
                        speed = times[path] / elapsed
                        absolute = baseline[path] / elapsed
                    log(backend=path, master=spark.sparkContext.master, cores=cores,
                        partitions=p, k=k, m=m, seconds=elapsed, speedup=speed,
                        efficiency=speed/p if speed is not None else None,
                        vs_local1=absolute, evaluations=metrics["f_evaluations"],
                        raw_bytes=metrics["raw_sample_bytes"], residual=residual,
                        sql_read=metrics.get("sql_shuffle_read_bytes"),
                        sql_write=metrics.get("sql_shuffle_write_bytes"),
                        rdd_read=metrics.get("rdd_shuffle_read_bytes"),
                        rdd_write=metrics.get("rdd_shuffle_write_bytes"),
                        edge_bytes=metrics.get("reduction_edge_bytes"), seed=seed)
                    print(cores, p, k, m, path, elapsed, flush=True)
                if "A" in means and "B" in means:
                    assert np.max(abs(means["A"] - means["B"])) < 1e-10


if __name__ == "__main__":
    main()
