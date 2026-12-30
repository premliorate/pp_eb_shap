"""Prepare local Covertype splits and fixed samples with Spark.

Run from the repository root with .venv/bin/python -m src.data_pipeline.
"""

import json
from pathlib import Path

from pyspark.sql import DataFrame, functions as F

from src.spark_utils import ROOT, RESULTS, create_spark, load_config, write_hardware_info

DATA = ROOT / "data_cache" / "phase2"
FEATURES = [f"x{i:02d}" for i in range(54)]
TERRAIN = [
    "Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def grouped_metadata(config: dict) -> dict:
    ranges = config["data"]["semantic_groups"]
    groups = [[i] for i in range(10)] + [list(range(*v)) for v in ranges.values()]
    if list(map(len, groups)) != [1] * 10 + [4, 40] or sum(groups, []) != list(range(54)):
        raise ValueError("Groups must partition the 54 ordered input columns")
    return {"d": 54, "d_eff": len(groups), "columns": FEATURES,
            "names": TERRAIN + list(ranges), "feature_groups": groups}


def source_frame(spark, config: dict) -> DataFrame:
    # sklearn materializes its cache. Decode it once in a local Spark worker
    # and stream bounded Arrow batches to Spark, keeping D off the driver.
    home = str(ROOT / config["data"]["cache"])

    def decode(_):
        import numpy as np
        import pandas as pd
        from sklearn.datasets import fetch_covtype

        dataset = fetch_covtype(data_home=home, download_if_missing=True)
        if dataset.data.shape != (581012, 54):
            raise ValueError("Unexpected Covertype dimensions")
        for start in range(0, len(dataset.target), 8192):
            end = min(start + 8192, len(dataset.target))
            frame = pd.DataFrame(dataset.data[start:end], columns=FEATURES)
            frame.insert(0, "cover", dataset.target[start:end])
            frame.insert(0, "row_id", np.arange(start, end))
            yield frame

    schema = "row_id long, cover int, " + ", ".join(f"{c} double" for c in FEATURES)
    return spark.range(1, numPartitions=1).mapInPandas(decode, schema)


def split_source(spark, config: dict):
    cfg = config["data"]
    train, val, test = cfg["split_fractions"]
    if min(train, val, test) <= 0 or abs(train + val + test - 1) > 1e-12:
        raise ValueError("Invalid split fractions")
    # Original source offsets and seeded hash give partition-independent splits.
    u = F.pmod(F.xxhash64("row_id", F.lit(config["seeds"]["split"])), F.lit(10**9)) / 10**9
    split = F.when(u < train, "train").when(u < train + val, "val").otherwise("test")
    binary = (source_frame(spark, config).where(F.col("cover").isin(cfg["classes"]))
              .withColumn("label", (F.col("cover") == cfg["positive_class"]).cast("double"))
              .drop("cover").withColumn("split", split))
    (binary.repartition(config["spark"]["shuffle_partitions"], "row_id")
     .sortWithinPartitions("split", "row_id")
     .write.mode("overwrite").partitionBy("split").parquet(str(DATA / "splits")))


def read_data(spark, name: str) -> DataFrame:
    return spark.read.parquet(str(DATA / name))


def sample(df: DataFrame, size: int, seed: int) -> DataFrame:
    return df.orderBy(F.xxhash64("row_id", F.lit(seed)), "row_id").limit(size)


def stratified_background(train, size, seed, n_pos, n_train):
    positives = round(size * n_pos / n_train)
    pos = sample(train.where("label = 1"), positives, seed)
    neg = sample(train.where("label = 0"), size - positives, seed)
    return pos.unionByName(neg)


def prepare(spark, config):
    seeds, cfg = config["seeds"], config["data"]
    split_source(spark, config)
    data = read_data(spark, "splits")
    counts = {r.split: {"rows": r.n, "positive": int(r.pos)}
              for r in data.groupBy("split").agg(F.count("*").alias("n"),
                                                  F.sum("label").alias("pos")).toLocalIterator()}
    if (set(counts) != {"train", "val", "test"} or sum(c["rows"] for c in counts.values()) != 495141
            or data.select("row_id").distinct().count() != 495141):
        raise ValueError(f"Split cardinality or unique source IDs failed: {counts}")
    print("Verified distinct rows across splits", counts, flush=True)
    train = data.where("split = 'train'").drop("split")
    test = data.where("split = 'test'").drop("split")
    sizes = {"x_exp": config["exp4"]["k"], "parity": 1000,
             "background_exact": cfg["background_exact"],
             "background_scalability": cfg["background_scalability"]}
    audits = {}
    for name, size in sizes.items():
        is_bg = name.startswith("background")
        if is_bg:
            subset = stratified_background(train, size, seeds["background"],
                                            counts["train"]["positive"], counts["train"]["rows"])
        else:
            subset = sample(test, size, seeds["parity" if name == "parity" else "explanation"])
        subset.write.mode("overwrite").parquet(str(DATA / name))
        saved = read_data(spark, name)
        audit = saved.agg(F.count("*"), F.countDistinct("row_id"), F.sum("label")).first()
        parent = train if is_bg else test
        missing = saved.join(parent.select("row_id"), "row_id", "left_anti").count()
        if audit[0] != size or audit[1] != size or missing:
            raise ValueError(f"Invalid membership in {name}")
        audits[name] = {"rows": size, "positive": int(audit[2]),
                        "source": "train" if is_bg else "test", "outside_source": missing}
        if is_bg:
            x = F.broadcast(read_data(spark, "x_exp"))
            by_id = saved.join(x, "row_id").count()
            # Also exclude identical feature vectors, even at the narrowest d.
            by_value = saved.join(x, FEATURES[:10]).count()
            if by_id or by_value:
                raise ValueError(f"{name} overlaps X_exp")
            audits[name].update(x_exp_overlap_ids=by_id, x_exp_overlap_first_10=by_value)
        print(name, audits[name], flush=True)

    # Check one-hot semantics on the whole retained dataset.
    meta = grouped_metadata(config)
    for group in meta["feature_groups"][-2:]:
        cols = [F.col(FEATURES[i]) for i in group]
        valid = sum(cols) == 1
        for col in cols:
            valid = valid & col.isin(0, 1)
        if data.filter(~F.coalesce(valid, F.lit(False))).limit(1).count():
            raise ValueError("Invalid one-hot group")
    report = {"status": "PASS", "seeds": seeds, "data": cfg, "splits": counts,
              "unique_ids": 495141, "samples": audits, "grouped": meta}
    write_json(RESULTS / "phase2_data.json", report)
    print("Data gate PASS, validated groups", meta["d_eff"], flush=True)


if __name__ == "__main__":
    session = create_spark("Phase 2 - Covertype split")
    try:
        write_hardware_info(session)
        prepare(session, load_config())
    finally:
        session.stop()
