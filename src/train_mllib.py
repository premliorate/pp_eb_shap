"""Fit, save, reload and audit the Phase 2 pipelines.

Run .venv/bin/python -m src.train_mllib after src.data_pipeline.
"""

import json
from time import perf_counter

import numpy as np
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (
    LogisticRegression, MultilayerPerceptronClassifier, RandomForestClassifier,
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from src.data_pipeline import DATA, FEATURES, read_data, write_json
from src.model_extractors import extract_model
from src.spark_utils import RESULTS, ROOT, create_spark, load_config

LOG = RESULTS / "phase2_models.json"
TOL = 1e-6


def make_pipeline(kind, d, config):
    models = config["models"]
    seed = config["seeds"]["model"]
    columns = FEATURES[:d]
    if kind == "rf":
        # Keep original thresholds for trees. No normalization is needed.
        return Pipeline(stages=[
            VectorAssembler(inputCols=columns, outputCol="features"),
            RandomForestClassifier(seed=seed, **models["rf"]),
        ])
    if kind == "lr":
        classifier = LogisticRegression(standardization=False, **models["lr"])
    elif kind == "mlp" and d == models["mlp"]["layers"][0]:
        classifier = MultilayerPerceptronClassifier(seed=seed, **models["mlp"])
    else:
        raise ValueError((kind, d))
    return Pipeline(stages=[
        VectorAssembler(inputCols=columns, outputCol="unscaled"),
        StandardScaler(inputCol="unscaled", outputCol="features", withMean=True, withStd=True),
        classifier,
    ])


def evaluate(model, test, expected):
    scored = model.transform(test).select(
        "label", "prediction", vector_to_array("probability")[1].alias("p")
    ).cache()
    try:
        confusion = {(int(row.label), int(row.prediction)): row["count"]
                     for row in scored.groupBy("label", "prediction").count().toLocalIterator()}
        tn, fp, fn, tp = (confusion.get(k, 0) for k in [(0, 0), (0, 1), (1, 0), (1, 1)])
        if tn + fp + fn + tp != expected:
            raise ValueError("Unexpected held-out row count")
        # numBins=0 disables ROC curve downsampling.
        auc = BinaryClassificationEvaluator(rawPredictionCol="p", metricName="areaUnderROC",
                                            numBins=0).evaluate(scored)
        pos_f1 = 2 * tp / (2 * tp + fp + fn)
        neg_f1 = 2 * tn / (2 * tn + fp + fn)
        return {"roc_auc": auc, "accuracy": (tp + tn) / expected, "f1": pos_f1,
                "weighted_f1": ((tp + fn) * pos_f1 + (tn + fp) * neg_f1) / expected,
                "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}
    finally:
        scored.unpersist()


def check_parity(model, sample, columns, n=1000):
    predictor = extract_model(model)
    # Keep the reference score and its raw inputs in the same bounded row.
    frame = model.transform(sample).select(
        *columns, vector_to_array("probability")[1].alias("p")
    ).limit(n + 1)
    reference = np.asarray([tuple(r) for r in frame.toLocalIterator()], dtype=np.float64)
    if len(reference) != n:
        raise ValueError(f"Expected {n} parity rows")
    predicted = predictor(reference[:, :-1])
    error = float(np.max(np.abs(predicted - reference[:, -1])))
    if not error < TOL:
        raise AssertionError(f"{predictor.kind} parity error {error}")
    return error


def check_constant(spark, config):
    # Change the constant at inference to exercise Spark's zero scale rule.
    base = spark.range(40, numPartitions=2).selectExpr(
        "double(id % 7) x00", "7.0D x01", "double(id % 7 >= 3) label"
    )
    fitted = make_pipeline("lr", 2, config).fit(base)
    probe = base.withColumn("x01", F.lit(99.0))
    observed = fitted.transform(probe).select(
        F.max(F.abs(vector_to_array("features")[1])).alias("max_abs")
    ).first().max_abs
    predictor = extract_model(fitted)
    if observed != 0 or predictor.scale[1] != 0:
        raise AssertionError("Constant column was not mapped to zero")
    return {"constant_std": float(fitted.stages[1].std[1]), "max_abs_scaled": observed,
            "numpy_scale": float(predictor.scale[1]), "rows": 40,
            "max_abs_diff": check_parity(fitted, probe, FEATURES[:2], n=40)}


def train_all(spark, config):
    audit = json.loads((RESULTS / "phase2_data.json").read_text())
    if (audit["status"] != "PASS" or audit["seeds"] != config["seeds"]
            or audit["data"] != config["data"]):
        raise ValueError("Run src.data_pipeline for these settings first")
    splits = read_data(spark, "splits")
    train = (splits.where("split = 'train'").drop("split")
             .repartition(config["spark"]["shuffle_partitions"], "row_id")
             .sortWithinPartitions("row_id").cache())
    test = splits.where("split = 'test'").drop("split")
    parity = read_data(spark, "parity")
    if train.count() != audit["splits"]["train"]["rows"]:
        raise ValueError("Training row count mismatch")
    test_count = audit["splits"]["test"]["rows"]
    report = {"status": "RUNNING", "spark_app": spark.sparkContext.applicationId,
              "splits": audit["splits"], "seeds": config["seeds"],
              "positive_cover_type": config["data"]["positive_class"],
              "f1_definition": "binary, positive class", "roc_num_bins": 0,
              "grouped": audit["grouped"], "model_config": config["models"],
              "parity_rows": 1000, "parity_tolerance": TOL, "models": []}
    write_json(LOG, report)
    report["zero_variance"] = check_constant(spark, config)
    print("Zero variance PASS", report["zero_variance"], flush=True)
    write_json(LOG, report)

    jobs = [(kind, d) for d in config["data"]["raw_dimensions"] for kind in ("lr", "rf")]
    if config["models"]["enable_mlp"]:
        jobs.insert(2, ("mlp", config["models"]["mlp"]["layers"][0]))
    for kind, d in jobs:
        print("Fitting", kind, d, flush=True)
        start = perf_counter()
        fitted = make_pipeline(kind, d, config).fit(train)
        fit_seconds = perf_counter() - start
        path = DATA / "models" / f"{kind}_d{d}"
        fitted.write().overwrite().save(str(path))
        model = PipelineModel.load(str(path))
        error = check_parity(model, parity, FEATURES[:d])
        print("Reloaded", path.name, "max |NumPy - MLlib| =", error, flush=True)
        metrics = evaluate(model, test, test_count)
        row = {"model": type(model.stages[-1]).__name__, "d": d,
               "path": str(path.relative_to(ROOT)), "fit_seconds": fit_seconds,
               "max_abs_diff": error, **metrics}
        report["models"].append(row)
        write_json(LOG, report)
        print(row, flush=True)
    train.unpersist()
    report["status"] = "PASS"
    write_json(LOG, report)
    print("Model  d  ROC-AUC  Accuracy  F1(positive)  Max absolute parity error")
    for row in report["models"]:
        print(*(row[key] for key in ("model", "d", "roc_auc", "accuracy", "f1", "max_abs_diff")))
    print("Phase 2 PASS", flush=True)


if __name__ == "__main__":
    session = create_spark("Phase 2 - MLlib training and extractor parity")
    try:
        train_all(session, load_config())
    finally:
        session.stop()
