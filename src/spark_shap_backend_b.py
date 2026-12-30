"""Broadcast NumPy scoring with bounded worker memory and depth-two Chan reduction."""

import pickle
from contextlib import contextmanager

import numpy as np
from pyspark import TaskContext

from src.sequential_shap import StageResult, accounting, allocation, inputs, stream, summarize
from src.spark_utils import measured_action
from src.stats_bounds import merge


def payload_bytes(stats):
    """Logical summary payload, excluding Spark framing and compression."""
    return len(pickle.dumps((stats.n, stats.mean, stats.M2, stats.mean_fz)))


def combine(left, right):
    # Spark 3.5 treeReduce(depth=2) sends each leaf once, optionally reducing
    # by key on workers before the final driver fold. Charge an extra edge
    # for each such worker result, never for a driver-local fold.
    a, a_bytes, a_worker = left
    b, b_bytes, b_worker = right
    total = a_bytes + b_bytes
    worker = TaskContext.get() is not None
    if not worker:
        total += (payload_bytes(a) if a_worker else 0) + (payload_bytes(b) if b_worker else 0)
    return merge(a, b), total, worker


@contextmanager
def backend_b(spark, f, B, *, partitions=8, seed=2026, feature_groups=None,
              chunk_size=64, use_antithetic=False):
    """Reuse model and background broadcasts for the lifetime of a checkpoint loop."""
    sc = spark.sparkContext
    B = np.asarray(B, float)
    _, B, owner = inputs(B[:1], B, feature_groups)
    fixed = sc.broadcast((f, B, owner))
    d = int(owner.max()) + 1

    def run(X, m, stage_id=0):
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape[1] != B.shape[1] or not len(X):
            raise ValueError("Invalid active instances")
        counts = allocation(m, partitions)
        active = sc.broadcast(X)
        try:
            def local(pid, iterator):
                n = next(iterator)
                model, background, columns = fixed.value
                stats = summarize(model, active.value, background, columns, n,
                                  stream(seed, stage_id, pid), chunk_size, use_antithetic)
                yield stats, payload_bytes(stats), False

            leaves = sc.parallelize(counts, partitions).mapPartitionsWithIndex(local)
            output, traffic = measured_action(sc, lambda: leaves.treeReduce(combine, depth=2),
                                              sql=False)
        finally:
            active.destroy()
        stats, size, worker_result = output
        if worker_result:
            # A single final partition bypasses the driver's binary combine.
            size += payload_bytes(stats)
        if stats.n != m:
            raise RuntimeError("Reduction lost independent units")
        metrics = accounting(m, len(X), d, use_antithetic)
        metrics.update(traffic, reduction_edge_bytes=size, partition_counts=counts,
                       stage_id=stage_id, seed=seed)
        return StageResult(stats, metrics)

    try:
        yield run
    finally:
        fixed.destroy()


def spark_shap_b(spark, f, X, B, m, *, stage_id=0, **kwargs):
    with backend_b(spark, f, B, **kwargs) as run:
        return run(X, m, stage_id)
