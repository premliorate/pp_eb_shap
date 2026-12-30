"""RF scaling only. Fit new models without modifying the Phase 2 pipelines.

Use nested unique training IDs, including B. Reserve 141 source IDs for the
largest fit, including all explanation rows. No predictive test metrics here.
"""
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil
from pyspark.sql import functions as F

from experiments.common import Log, RESULTS, check, sample, session, setup, write_json
from src.data_pipeline import grouped_metadata, read_data
from src.model_extractors import extract_model
from src.sequential_shap import allocation, inputs, stream, summarize
from src.spark_shap_backend_b import spark_shap_b
from src.stats_bounds import merge
from src.train_mllib import make_pipeline


class Peak:
    """Sample Python and JVM RSS together every 20 ms. Excludes Python workers."""
    def __init__(self, spark):
        self.python = psutil.Process()
        self.jvm = psutil.Process(int(spark.sparkContext._jvm.java.lang.ProcessHandle.current().pid()))
        self.done = Event()
        self.values = np.zeros(3, dtype=np.int64)
        self.thread = Thread(target=self.watch, daemon=True)

    def poll(self):
        a, b = self.python.memory_info().rss, self.jvm.memory_info().rss
        self.values = np.maximum(self.values, [a,b,a+b])

    def watch(self):
        while not self.done.wait(.02):
            self.poll()

    def __enter__(self):
        self.poll()
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.done.set()
        self.thread.join()
        self.poll()


def training(spark, n, seed):
    data = read_data(spark,"splits")
    xids = read_data(spark,"x_exp").select("row_id")
    bids = read_data(spark,"background_scalability").select("row_id")
    order = [F.xxhash64("row_id", F.lit(seed)), "row_id"]
    if n == 495000:
        other = (data.where("split='test'").select("row_id").join(xids,"row_id","left_anti")
                 .orderBy(*order).limit(91))
        held = xids.unionByName(other)
        chosen = data.join(F.broadcast(held),"row_id","left_anti")
    else:
        pool = data.where("split='train'").select("row_id").join(bids,"row_id","left_anti")
        included = bids.unionByName(pool.orderBy(*order).limit(n-1000))
        chosen = data.join(included,"row_id","left_semi")
    df = chosen.drop("split").repartition(8,"row_id").sortWithinPartitions("row_id").cache()
    assert df.count() == df.select("row_id").distinct().count() == n
    assert df.join(xids,"row_id").count() == 0
    assert df.join(bids,"row_id").count() == 1000
    return df


def regroup(spark, f, X, B, groups, m, seed, logical, physical):
    # Same logical streams as P=8, with two summaries per P=4 physical task.
    # This isolates reduction order from changing the random sample.
    sc = spark.sparkContext
    X, B, owner = inputs(X,B,groups)
    bc = sc.broadcast((f,X,B,owner))
    counts = allocation(m,logical)

    def task(pid):
        model, points, background, columns = bc.value
        return summarize(model,points,background,columns,counts[pid],stream(seed,0,pid),128,False)

    try:
        return sc.parallelize(range(logical),physical).map(task).treeReduce(merge)
    finally:
        bc.destroy()


def main():
    cfg = setup(5)
    s = cfg["exp5"]
    seed = cfg["seeds"]["master"]
    log = Log("exp5_scalability")
    checked = 0
    small, large = s["partitions"]
    with session("Exp5 RF scaling") as spark:
        _, X = sample(spark,"x_exp",s["k"],54)
        _, B = sample(spark,"background_scalability",1000,54)
        for n in s["row_grid"]:
            df = training(spark,n,cfg["seeds"]["split"])
            try:
                for d in cfg["data"]["raw_dimensions"]:
                    with Peak(spark) as fit:
                        pipe = make_pipeline("rf",d,cfg)
                        start = perf_counter()
                        model = pipe.fit(df)
                        fit_s = perf_counter()-start
                        start = perf_counter()
                        f = extract_model(model)
                        extract_s = perf_counter()-start
                    x,b = X[:,:d],B[:,:d]
                    fx = f(x)
                    for mode in (s["feature_modes"] if d == 54 else ["raw"]):
                        groups = grouped_metadata(cfg)["feature_groups"] if mode=="grouped" else None
                        runs = {}
                        for p in (small,large):
                            with Peak(spark) as score:
                                start = perf_counter()
                                r = spark_shap_b(spark,f,x,b,s["m"],feature_groups=groups,
                                                 chunk_size=128,partitions=p,
                                                 seed=seed if p==large else seed+10000)
                                seconds = perf_counter()-start
                            runs[p] = r, seconds, score.values
                        a, c = runs[small][0].stats, runs[large][0].stats
                        alt = regroup(spark,f,x,b,groups,s["m"],seed,large,small)
                        assert a.n == c.n == alt.n == s["m"]
                        err = max(float(np.max(abs(getattr(c,key)-getattr(alt,key))))
                                  for key in ("mean","M2","mean_fz"))
                        assert err < 1e-10
                        diff = abs(a.mean - c.mean)
                        se = np.sqrt((a.variance+c.variance)/s["m"])
                        for p,(r,seconds,rss) in runs.items():
                            peaks = np.maximum(fit.values,rss)
                            log(rows=n, d=d, mode=mode, players=r.metrics["d_eff"],
                                partitions=p, k=len(x), m=r.stats.n, background=len(b),
                                fit_seconds=fit_s, extract_seconds=extract_s, shap_seconds=seconds,
                                total_seconds=fit_s+extract_s+seconds, peak_python_bytes=peaks[0],
                                peak_jvm_bytes=peaks[1], peak_driver_bytes=peaks[2],
                                matched_stream_max_error=err, fresh_stream_max_diff=diff.max(),
                                fresh_outside_4se=int((diff > 4*se + 1e-12).sum()),
                                evaluations=r.metrics["f_evaluations"], seed=r.metrics["seed"],
                                residual=check(r.stats,fx))
                        checked += 1
                        print(n,d,mode,fit_s,runs[large][1],err,flush=True)
            finally:
                df.unpersist(blocking=True)
    write_json(RESULTS/"exp5_completion.json",dict(completed_cells=checked,driver_oom=False,
               sampling_ms=20, held_out_at_max=141, rss="Python driver + local JVM, excludes workers"))


if __name__ == "__main__":
    main()
