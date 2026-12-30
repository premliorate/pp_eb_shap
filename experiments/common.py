"""Run from the project root with .venv/bin/python -m experiments.<script>."""
import csv
import json
from contextlib import contextmanager

import numpy as np
from pyspark.ml import PipelineModel

from src.data_pipeline import DATA, FEATURES, read_data, write_json
from src.model_extractors import extract_model
from src.spark_utils import RESULTS, create_spark, load_config


@contextmanager
def session(name, cores=8):
    spark = create_spark(name, master=f"local[{cores}]")
    try:
        assert spark.sparkContext.master == f"local[{cores}]"
        yield spark
    finally:
        spark.stop()


class Log:
    """Truncate on the first record, then flush each completed observation."""
    def __init__(self, name):
        self.path = RESULTS / (name + ".csv")
        self.fields = None

    def __call__(self, **record):
        first = self.fields is None
        if first:
            self.fields = list(record)
        with self.path.open("w" if first else "a", newline="") as file:
            w = csv.DictWriter(file, self.fields)
            if first:
                w.writeheader()
            w.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v
                        for k, v in record.items()})


def sample(spark, name, n, d=10):
    df = read_data(spark, name).orderBy("row_id").limit(n).select("row_id", *FEATURES[:d])
    rows = np.asarray([tuple(r) for r in df.toLocalIterator()])
    assert len(rows) == n
    return rows[:, 0].astype(int), np.ascontiguousarray(rows[:, 1:])


def model(kind):
    pipeline = PipelineModel.load(str(DATA / "models" / f"{kind}_d10"))
    return pipeline, extract_model(pipeline)


def setup(idx):
    cfg = load_config()
    assert json.loads((RESULTS / "phase2_models.json").read_text())["status"] == "PASS"
    write_json(RESULTS / f"exp{idx}_config.json", cfg)
    return cfg


def check(stats, predictions):
    residual = float(np.max(np.abs(stats.mean.sum(axis=-1) + stats.mean_fz - predictions)))
    if not residual < 1e-10:
        raise AssertionError(f"Additivity error {residual}")
    return residual
