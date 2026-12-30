"""Run with .venv/bin/python -m tests.smoke_spark from the project root."""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array

from src.spark_utils import (
    RESULTS, SPARK_TMP, create_spark, sql_shuffle_bytes, write_hardware_info,
)


def scores(model, df):
    rows = model.transform(df).select(
        "id", "prediction", vector_to_array("probability").alias("p")
    ).orderBy("id").toLocalIterator()
    return np.array([(r.id, r.prediction, *r.p) for r in rows])


def run_smoke(work: Path) -> dict:
    events = work / "events"
    spark = create_spark("PP-EB-SHAP Phase 1", event_dir=events)
    try:
        sc = spark.sparkContext
        hardware = write_hardware_info(spark)
        assert sys.version_info[:2] == (3, 11)
        assert hardware["java_home"] == os.environ["JAVA_HOME"]
        assert hardware["java_version"].startswith("17.")
        assert hardware["spark"] == hardware["pyspark"] == "3.5.3"
        assert sc.uiWebUrl
        workers = sc.parallelize([0, 1], 2).map(lambda _: sys.executable).distinct()
        assert list(workers.toLocalIterator()) == [sys.executable]
        report = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "application_id": sc.applicationId,
            "master": sc.master,
            "ui_url": sc.uiWebUrl,
            "driver_memory": sc.getConf().get("spark.driver.memory"),
            "worker_python": sys.executable,
        }
        print("Spark session", report, flush=True)

        # A tiny deterministic fixture, with both classes and nonseparable points.
        df = spark.range(32, numPartitions=2).selectExpr(
            "id", "double(id % 8) as x", "double(id % 5) as y",
            "double((id % 8 + id % 5 + id % 3) >= 7) as label",
        )
        parquet = str(work / "fixture.parquet")
        df.write.parquet(parquet)
        restored = spark.read.parquet(parquet)
        assert restored.dtypes == df.dtypes
        expected = list(df.orderBy("id").toLocalIterator())
        actual = list(restored.orderBy("id").toLocalIterator())
        assert len(expected) == 32 and actual == expected
        report["parquet"] = {"rows": len(actual), "dtypes_and_values_match": True}
        print("Parquet PASS", report["parquet"], flush=True)

        pipeline = Pipeline(stages=[
            VectorAssembler(inputCols=["x", "y"], outputCol="raw"),
            StandardScaler(inputCol="raw", outputCol="features", withMean=True),
            LogisticRegression(maxIter=20, regParam=0.1),
        ])
        fitted = pipeline.fit(restored)
        before = scores(fitted, restored)
        path = str(work / "pipeline")
        fitted.write().overwrite().save(path)
        loaded = PipelineModel.load(path)
        after = scores(loaded, restored)
        assert before.shape == after.shape == (len(actual), 4)
        assert np.isfinite(after).all() and set(after[:, 1]) == {0.0, 1.0}
        np.testing.assert_array_equal(before[:, :2], after[:, :2])
        max_diff = float(np.abs(before[:, 2:] - after[:, 2:]).max())
        assert max_diff < 1e-12
        report["mllib"] = {
            "stages": [type(stage).__name__ for stage in loaded.stages],
            "predictions_matched": len(after),
            "max_abs_probability_difference": max_diff,
        }
        print("MLlib PASS", report["mllib"], flush=True)
    finally:
        spark.stop()
    report.update(sql_shuffle_bytes(events / report["application_id"]))
    assert report["sql_shuffle_read_bytes"] > 0 and report["sql_shuffle_write_bytes"] > 0
    report["status"] = "PASS"
    return report


if __name__ == "__main__":
    SPARK_TMP.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=SPARK_TMP, prefix="smoke-") as directory:
        result = run_smoke(Path(directory))
    (RESULTS / "phase1_smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Phase 1 PASS")
