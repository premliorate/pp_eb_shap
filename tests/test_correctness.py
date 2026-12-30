"""Phase 3 gate. Requires the saved Phase 2 Covertype pipelines and samples."""

import ast
import json
from collections import Counter
from math import factorial, sqrt

import numpy as np
import pytest
from pyspark import RDD
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame

from src.adaptive_controller import adaptive_shap
from src.data_pipeline import DATA, FEATURES, read_data, sample
from src.exact_shap import exact_shap
from src.model_extractors import extract_model
from src.sequential_shap import allocation, batches, sequential_shap, stream
from src.spark_shap_backend_a import spark_shap_a
from src.spark_shap_backend_b import payload_bytes, spark_shap_b
from src.spark_utils import RESULTS, ROOT, create_spark, load_config
from src.stats_bounds import (
    BlockPrPlEB, Moments, hoeffding, maurer_pontil, merge, variation, wald_peek,
)
from src.train_mllib import check_constant, check_parity, make_pipeline


@pytest.fixture(scope="module")
def spark():
    session = create_spark("PP-EB-SHAP Phase 3 correctness", master="local[4]")
    try:
        yield session
    finally:
        session.stop()


def matrix(spark, name, n, d):
    frame = read_data(spark, name).orderBy("row_id").limit(n).select(*FEATURES[:d])
    return np.array([tuple(row) for row in frame.toLocalIterator()])


def load_lr(d):
    model = PipelineModel.load(str(DATA / "models" / f"lr_d{d}"))
    return model, extract_model(model)


@pytest.fixture(scope="module")
def audit(spark):
    model, f = load_lr(10)
    X = matrix(spark, "x_exp", 2, 10)
    B = matrix(spark, "background_exact", 250, 10)
    return model, f, X, B, exact_shap(f, X, B)


def test_T1_chan_and_parallel_axis(spark):
    draws = np.random.default_rng(42).uniform(-1, 1, (503, 2, 10))

    def local(rows):
        out = Moments.empty(2, 10)
        for row in rows:
            out.update(row, (row[:, 0] + 1) / 2)
        yield out

    s = spark.sparkContext.parallelize(draws, 8).mapPartitions(local).treeReduce(merge)
    assert s.n == len(draws)
    assert np.max(abs(s.mean - draws.mean(axis=0))) < 1e-10
    assert np.max(abs(s.variance - draws.var(axis=0, ddof=1))) < 1e-10
    assert np.max(abs(s.mean_fz - ((draws[:, :, 0] + 1) / 2).mean(axis=0))) < 1e-10
    a = np.linspace(.1, .9, 10)
    direct = (((draws + 1) / 2 - a)**2).sum(axis=0)
    assert np.max(abs(variation(s, a) - direct)) < 1e-10


def test_T2_partition_invariance(spark, audit):
    _, f, X, B, exact = audit
    for p in (1, 2, 4, 5, 8):
        result = spark_shap_b(spark, f, X, B, 503, partitions=p, seed=120, stage_id=3)
        counts = result.metrics["partition_counts"]
        assert sum(counts) == result.stats.n == 503 and max(counts) - min(counts) <= 1
        assert counts == [503 // p + (i < 503 % p) for i in range(p)]
        assert np.all(abs(result.stats.mean - exact.phi) <= 4 * np.sqrt(exact.variance / 503))
        assert result.metrics["raw_sample_bytes"] == 503 * len(X) * 10 * 8
        # With depth two, Spark 3.5 sends one extra summary for P=5,
        # and two (even and odd leaf IDs) for P=8.
        edges = list(counts)
        if p == 5:
            edges.append(sum(counts))
        if p == 8:
            edges.extend([sum(counts[::2]), sum(counts[1::2])])
        expected = 0
        for n in edges:
            dummy = Moments.empty(2, 10)
            dummy.n = n
            expected += payload_bytes(dummy)
        assert result.metrics["reduction_edge_bytes"] == expected
        assert result.metrics["sql_shuffle_write_bytes"] == 0
        if p == 8:
            assert result.metrics["rdd_shuffle_write_bytes"] > 0
    assert allocation(3, 5) == [1, 1, 1, 0, 0]


def test_T3_seed_streams_and_birthday_collisions():
    # Count cross-partition equal pairs with multiplicity, over independent stages.
    # Indicators sharing one draw remain pairwise independent under uniformity.
    states = set()
    observed = pairs = 0
    for stage in range(40):
        seen = Counter()
        for pid, n in enumerate(allocation(5000, 8)):
            seed = np.random.SeedSequence([2026, stage, pid])
            states.add(tuple(seed.generate_state(4)))
            rng = stream(2026, stage, pid)
            _, orders = next(batches(np.ones((2, 1)), 10, n, rng, n))
            assert np.all(np.sort(orders, axis=1) == np.arange(10))
            current = Counter(map(tuple, orders))
            observed += sum(seen[key] * count for key, count in current.items())
            pairs += seen.total() * n
            seen.update(current)
    assert len(states) == 40 * 8
    p = 1 / factorial(10)
    assert abs(observed / pairs - p) < 4 * sqrt(p * (1 - p) / pairs)


def test_T4_telescoping_and_paired_units(spark, audit):
    metadata = json.loads((RESULTS / "phase2_data.json").read_text())["grouped"]
    checks = []
    for groups in (None, metadata["feature_groups"]):
        if groups is None:
            model, f, X, B, _ = audit
            d = 10
        else:
            model, f = load_lr(54)
            X = matrix(spark, "x_exp", 2, 54)
            B = matrix(spark, "background_scalability", 40, 54)
            d = 12
            exact = exact_shap(f, X, B, feature_groups=groups)
            assert np.max(abs(exact.phi.sum(1) + exact.baseline - f(X))) < 1e-10
            with pytest.raises(ValueError):
                exact_shap(f, X, B)
        for paired in (False, True):
            kw = dict(feature_groups=groups, use_antithetic=paired, seed=92, chunk_size=16)
            # Tiny fixture permits a wider input than the d=10 benchmark cap.
            a = spark_shap_a(spark, model, X, B, 37, partitions=2,
                              caps={"max_d": 54, "max_k": 2, "max_m": 37}, **kw)
            b = spark_shap_b(spark, f, X, B, 37, partitions=2, **kw)
            calls = []

            def counted(rows):
                calls.append(len(rows))
                return f(rows)

            seq = sequential_shap(counted, X, B, 37, **kw)
            cost = 2 * d if paired else d + 1
            assert a.metrics["f_evaluations"] == 37 * len(X) * cost
            assert b.metrics["f_evaluations"] == seq.metrics["f_evaluations"] == sum(calls)
            assert sum(calls) == 37 * (1 + len(X) * (cost - 1))
            for name, run in (("sequential", seq), ("A", a), ("B", b)):
                s = run.stats
                assert s.n == 37 and s.mean.shape == (2, d)
                residual = np.max(abs(s.mean.sum(axis=1) + s.mean_fz - f(X)))
                assert residual < 1e-10
                checks.append({"backend": name, "max_residual": float(residual), **run.metrics})
            for attr in ("mean", "M2", "mean_fz"):
                assert np.max(abs(getattr(a.stats, attr) - getattr(b.stats, attr))) < 1e-10

    # Independent check: each reverse-order contribution is averaged BEFORE variance.
    X = np.array([[1., 1.]])
    B = np.zeros((1, 2))
    pair = sequential_shap(lambda x: x.prod(axis=1), X, B, 71, use_antithetic=True)
    np.testing.assert_array_equal(pair.stats.mean, [[.5, .5]])
    np.testing.assert_array_equal(pair.stats.variance, [[0., 0.]])
    (RESULTS / "phase3_additivity.json").write_text(json.dumps(checks, indent=2) + "\n")


def test_T5_backend_consistency(spark, audit):
    model, f, X, B, exact = audit
    m = 1600
    a = spark_shap_a(spark, model, X, B, m, partitions=4, seed=301)
    b = spark_shap_b(spark, f, X, B, m, partitions=4, seed=302)
    seq = sequential_shap(f, X, B, m, seed=303)
    se = np.sqrt(exact.variance / m)
    assert np.max(abs(exact.phi.sum(1) + exact.baseline - f(X))) < 1e-10
    for run in (a, b, seq):
        assert np.all(abs(run.stats.mean - exact.phi) <= 4 * se)
    for left, right in ((a, b), (a, seq), (b, seq)):
        assert np.all(abs(left.stats.mean - right.stats.mean) <= 4 * sqrt(2) * se)
    assert min(a.metrics["sql_shuffle_read_bytes"], a.metrics["sql_shuffle_write_bytes"]) > 0
    assert 0 < b.metrics["reduction_edge_bytes"] < b.metrics["raw_sample_bytes"]
    (RESULTS / "phase3_traffic.json").write_text(json.dumps(
        {"test": "T5", "backend_a": a.metrics, "backend_b": b.metrics}, indent=2) + "\n")


def test_T6_bounds_predictability_and_retirement():
    schedule = load_config()["shap"]["m_schedule"]
    state = BlockPrPlEB(50, 10)
    X, B = np.ones((1, 10)), np.eye(10)

    def low(x):
        return .3 + x.mean(axis=1) * .01

    previous, widths = 0, []
    for stage, target in enumerate(schedule):
        lam = state.predict(target)
        if stage:
            expected = np.sqrt(2 * state.L / (state.sigma2 * (target - 100)))
            np.testing.assert_allclose(lam, np.minimum(.75, expected))
        result = sequential_shap(low, X, B, target - previous, stage_id=stage)
        ci = state.observe(result.stats.row(0))
        previous = target
        if stage == 0:
            assert ci is None and not np.any([lam, state.W, state.U, state.P])
            np.testing.assert_allclose(state.sigma2, (.25 + result.stats.M2[0] / 4) / 101)
            continue
        v = state.total.variance
        mp = maurer_pontil(v, target, 50, 10, T=6)
        fixed = maurer_pontil(v, target, 50, 10)
        h = hoeffding(target, 50, 10)
        assert np.all(ci.eps_sym < fixed) and np.all(fixed < mp) and np.all(mp < .6 * h)
        widths.append(np.stack([ci.radius, ci.eps_sym, fixed, mp, np.full(10, h)]))
    assert np.all(np.diff(widths, axis=0) < 0)

    # Force nonconstant bets. Independently replay every observation in each block.
    cs = BlockPrPlEB(50, 1, scope="single")
    assert cs.k_scope == 1
    rng = np.random.default_rng(91)
    history = []
    W = U = P = 0.
    for target in [100, 500, 1000]:
        lam = cs.predict(target)[0]
        if history:
            mu = np.mean(history)
            var = (.25 + np.sum((history - mu)**2)) / (len(history) + 1)
            assert lam == pytest.approx(min(.75, sqrt(2 * np.log(40) / (var * (target - 100)))))
        y = rng.uniform(size=target - len(history))
        if history:
            W += lam * len(y)
            U += lam * y.sum()
            P += (-np.log1p(-lam) - lam) * np.sum((y - mu)**2)
        history.extend(y)
        z = 2 * y - 1
        ci = cs.observe(Moments(len(y), np.array([z.mean()]), np.array([z.var() * len(y)]), 0.))
        if ci is not None:
            np.testing.assert_allclose(ci.center, 2 * U / W - 1)
            np.testing.assert_allclose(ci.radius, 2 * (np.log(40) + P) / W)
            np.testing.assert_allclose(ci.phi, 2 * np.mean(history) - 1)
            np.testing.assert_allclose(ci.eps_sym, ci.radius + abs(ci.phi - ci.center))
    assert abs(ci.phi[0] - ci.center[0]) > 1e-6
    peeks = list(wald_peek(np.array([0., 1., -1.])))
    assert [r[0] for r in peeks] == [2, 3]
    assert peeks[-1][2] == pytest.approx(1.959963984540054 / sqrt(3))

    def run(x, n, stage):
        return sequential_shap(lambda a: a[:, 0], x, [[0.]], n, stage_id=stage)

    for mode in ("precision", "sign_or_precision"):
        out = adaptive_shap(run, [[1.], [0.]], 1, .01, stop_mode=mode)
        assert [r.n for r in out.receipts] == ([2000, 2000] if mode == "precision" else [500, 2000])
        assert all(s["k_scope"] == 2 for s in out.stages)
        assert out.f_evaluations == sum(s["units"] * (1 + len(s["active"])) for s in out.stages)
        assert [r.ci.signs.item() for r in out.receipts] == [1, 0]
        assert all(r.certified for r in out.receipts)


def test_T7_no_driver_collection(spark, monkeypatch, audit):
    for filename in ("data_pipeline.py", "train_mllib.py", "spark_shap_backend_a.py",
                     "spark_shap_backend_b.py"):
        tree = ast.parse((ROOT / "src" / filename).read_text())
        assert not [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and getattr(node.func, "attr", "") in {"collect", "toPandas"}]

    def forbidden(*args, **kwargs):
        pytest.fail("DataFrame collection attempted")

    original = DataFrame.toLocalIterator

    def bounded(frame, *args, **kwargs):
        assert set(frame.columns) == {"k", "player", "n", "mean", "variance", "base", "nz"}
        for count, row in enumerate(original(frame, *args, **kwargs), 1):
            assert count <= 20
            yield row

    monkeypatch.setattr(DataFrame, "toPandas", forbidden)
    monkeypatch.setattr(DataFrame, "collect", forbidden)
    monkeypatch.setattr(DataFrame, "toLocalIterator", bounded)
    # PySpark's treeReduce ends in RDD.reduce, which fetches only the
    # remaining partition summaries. Inspect the exact wrapper from 3.5.3.
    collect_rdd = RDD.collect

    def summaries_only(rdd):
        values = collect_rdd(rdd)
        assert 0 < len(values) <= 2
        for (summary, size, worker), dummy in values:
            assert not dummy and isinstance(summary, Moments)
            assert summary.mean.shape == (2, 10) and size > 0
        return values

    monkeypatch.setattr(RDD, "collect", summaries_only)
    train = read_data(spark, "splits").where("split = 'train'")
    subset = sample(train, 256, 21)
    model = make_pipeline("lr", 10, load_config()).fit(subset)
    _, _, X, B, _ = audit
    a = spark_shap_a(spark, model, X, B, 19, partitions=2)
    b = spark_shap_b(spark, extract_model(model), X, B, 19, partitions=2)
    assert a.stats.n == b.stats.n == 19


def test_T8_saved_extractor_parity_and_constant_column(spark):
    parity = read_data(spark, "parity")
    config = load_config()
    paths = [(kind, d) for kind in ("lr", "rf") for d in config["data"]["raw_dimensions"]]
    if config["models"]["enable_mlp"]:
        paths.append(("mlp", 10))
    errors = {}
    for kind, d in paths:
        model = PipelineModel.load(str(DATA / "models" / f"{kind}_d{d}"))
        error = check_parity(model, parity, FEATURES[:d])
        assert error < 1e-6
        errors[f"{kind}_d{d}"] = error
    constant = check_constant(spark, config)
    assert constant["constant_std"] == constant["max_abs_scaled"] == constant["numpy_scale"] == 0.
    assert constant["max_abs_diff"] < 1e-6
    (RESULTS / "phase3_parity.json").write_text(json.dumps(
        {"test_rows": 1000, "max_abs_diff": errors, "constant": constant}, indent=2) + "\n")
