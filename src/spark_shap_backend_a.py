"""Native MLlib scoring and SQL aggregation of bounded permutation chunks."""

import numpy as np
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Window, functions as F, types as T

from src.sequential_shap import (
    StageResult, accounting, allocation, batches, chain_states, inputs, stream,
)
from src.spark_utils import load_config, measured_action
from src.stats_bounds import Moments


def spark_shap_a(spark, model, X, B, m, *, partitions=8, seed=2026, stage_id=0,
                 feature_groups=None, chunk_size=64, use_antithetic=False, caps=None):
    X, B, owner = inputs(X, B, feature_groups)
    k, width = X.shape
    d = int(owner.max()) + 1
    caps = load_config()["backend_a_caps"] if caps is None else caps
    if width > caps["max_d"] or k > caps["max_k"] or m > caps["max_m"]:
        raise ValueError("Backend A exceeds configured limits")
    counts = allocation(m, partitions)
    names = model.stages[0].getInputCols()
    if len(names) != width:
        raise ValueError("Raw columns must match the pipeline's VectorAssembler")
    schema = T.StructType().add("k", "long").add("sample_id", "long")
    schema.add("step", T.IntegerType()).add("player", T.IntegerType())
    for name in names:
        schema.add(name, "double")
    sc = spark.sparkContext
    bc = sc.broadcast((X, B, owner))

    def generate(frames):
        import pandas as pd

        points, background, columns = bc.value
        for frame in frames:
            for pid in frame["id"]:
                pid = int(pid)
                rng = stream(seed, stage_id, pid)
                start = sum(counts[:pid])
                for z, order in batches(background, d, counts[pid], rng, chunk_size):
                    paths = [np.broadcast_to(z[:, None, :], (len(z), k, width))]
                    paths.extend(chain_states(points, z, order, columns, use_antithetic))
                    steps = len(paths)
                    values = np.stack(paths, axis=2).reshape(-1, width)
                    out = pd.DataFrame(values, columns=names)
                    out.insert(0, "player", np.repeat(order[:, np.arange(steps) % d], k, axis=0).ravel())
                    out.insert(0, "step", np.tile(np.arange(steps), k * len(z)))
                    out.insert(0, "sample_id", np.repeat(np.arange(start, start + len(z)), k * steps))
                    out.insert(0, "k", np.tile(np.repeat(np.arange(k), steps), len(z)))
                    start += len(z)
                    yield out

    try:
        raw = spark.range(partitions, numPartitions=partitions).mapInPandas(generate, schema)
        scored = model.transform(raw).select(
            "k", "sample_id", "step", "player", vector_to_array("probability")[1].alias("p")
        )
        w = Window.partitionBy("k", "sample_id").orderBy("step")
        edges = scored.withColumn("fz", F.first("p").over(w)).withColumn("next", F.lead("p").over(w))
        diff = F.col("next") - F.col("p")
        if use_antithetic:
            # Last edge closes the cycle back to z. Reverse the sign on
            # removal edges. Each paired unit contributes once to var_samp.
            removal = F.col("p") - F.coalesce("next", "fz")
            edges = edges.withColumn("delta", F.when(F.col("step") < d, diff).otherwise(removal))
            units = edges.groupBy("k", "sample_id", "player").agg(
                F.avg("delta").alias("delta"), F.first("fz").alias("fz"))
        else:
            units = edges.where(F.col("step") < d).withColumn("delta", diff)
        summary = units.groupBy("k", "player").agg(
            F.count("delta").alias("n"), F.avg("delta").alias("mean"),
            F.var_samp("delta").alias("variance"), F.avg("fz").alias("base"),
            F.count("fz").alias("nz"))
        rows, traffic = measured_action(sc, lambda: list(summary.toLocalIterator()), sql=True)
    finally:
        bc.destroy()
    if len(rows) != k * d or any(r.n != m or r.nz != m for r in rows):
        raise RuntimeError("SQL summary counts do not match requested units")
    stats = Moments.empty(k, d)
    stats.n = m
    for r in rows:
        stats.mean[r.k, r.player] = r.mean
        stats.M2[r.k, r.player] = (r.variance or 0.) * (m - 1)
        if r.player == 0:
            stats.mean_fz[r.k] = r.base
    metrics = accounting(m, k, d, use_antithetic, shared=False)
    metrics.update(traffic, partition_counts=counts, stage_id=stage_id, seed=seed)
    return StageResult(stats, metrics)
