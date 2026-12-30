"""Local Spark setup, hardware logging and Spark listener metrics."""

import json
import os
import platform
import sys
from pathlib import Path

import psutil
import pyspark
import yaml
from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[1]
SPARK_TMP = ROOT / "_spark_tmp"
RESULTS = ROOT / "results"


def load_config(path: Path = ROOT / "configs" / "experiments.yaml") -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def create_spark(app_name: str, *, master: str | None = None,
                 event_dir: Path | None = None) -> SparkSession:
    """Start a local session. The caller must stop it in a finally block."""
    os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    config = load_config()["spark"]
    SPARK_TMP.mkdir(exist_ok=True)
    builder = (
        SparkSession.builder.appName(app_name)
        .master(master or config["master"])
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.local.dir", str(SPARK_TMP))
        .config("spark.driver.memory", config["driver_memory"])
        .config("spark.sql.shuffle.partitions", config["shuffle_partitions"])
    )
    if event_dir is not None:
        event_dir.mkdir(parents=True, exist_ok=True)
        builder = (
            builder.config("spark.eventLog.enabled", "true")
            .config("spark.eventLog.dir", event_dir.resolve().as_uri())
            .config("spark.eventLog.compress", "false")
            .config("spark.eventLog.rolling.enabled", "false")
        )
    return builder.getOrCreate()


def write_hardware_info(spark: SparkSession) -> dict:
    """Record the actual running JVM and Spark versions alongside host details."""
    system = spark.sparkContext._jvm.java.lang.System
    cpu = next(line.split(":", 1)[1].strip()
               for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    info = {
        "os": platform.freedesktop_os_release()["PRETTY_NAME"],
        "kernel": platform.release(),
        "cpu": cpu,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(),
        "ram_bytes": psutil.virtual_memory().total,
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "java_home": system.getProperty("java.home"),
        "java_version": system.getProperty("java.runtime.version"),
        "java_vm": system.getProperty("java.vm.name"),
        "pyspark": pyspark.__version__,
        "spark": spark.version,
        "seeds": load_config()["seeds"],
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "hardware_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def sql_shuffle_bytes(event_log: Path) -> dict[str, int]:
    """Sum SQL task traffic, including retries, from a closed Spark listener log.

    Pass event_dir / applicationId after spark.stop(). Do not infer Python
    reduction payload sizes from these counters.
    """
    sql_stages = set()
    read = written = 0
    with event_log.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            kind = event["Event"]
            if kind == "SparkListenerJobStart":
                if "spark.sql.execution.id" in (event.get("Properties") or {}):
                    sql_stages.update(event["Stage IDs"])
            elif kind == "SparkListenerTaskEnd" and event["Stage ID"] in sql_stages:
                metrics = event.get("Task Metrics") or {}
                reads = metrics.get("Shuffle Read Metrics", {})
                read += reads.get("Local Bytes Read", 0) + reads.get("Remote Bytes Read", 0)
                written += metrics.get("Shuffle Write Metrics", {}).get("Shuffle Bytes Written", 0)
    return {"sql_shuffle_read_bytes": read, "sql_shuffle_write_bytes": written}


def measured_action(sc, action, *, sql):
    """Isolate one SQL or RDD action in Spark's listener-backed status store.

    Read metrics before Spark evicts jobs. Fail on missing jobs instead of
    reporting unknown shuffle as zero. Each backend uses only one API here.
    """
    from uuid import uuid4

    group = str(uuid4())
    key = "spark.jobGroup.id"
    previous = sc.getLocalProperty(key)
    sc.setLocalProperty(key, group)
    try:
        value = action()
        jsc = sc._jsc.sc()
        jsc.listenerBus().waitUntilEmpty(30000)
        tracker = sc.statusTracker()
        jobs = tracker.getJobIdsForGroup(group)
        if not jobs:
            raise RuntimeError("No Spark listener jobs for measured action")
        stages = {idx for job in jobs for idx in tracker.getJobInfo(job).stageIds}
        store = jsc.statusStore()
        defaults = [getattr(store, f"stageData$default${i}")() for i in range(2, 6)]
        read = written = 0
        for idx in stages:
            attempts = store.stageData(idx, *defaults)
            for j in range(attempts.size()):
                data = attempts.apply(j)
                read += data.shuffleReadBytes()
                written += data.shuffleWriteBytes()
        return value, {"sql_shuffle_read_bytes": read if sql else 0,
                       "sql_shuffle_write_bytes": written if sql else 0,
                       "rdd_shuffle_read_bytes": 0 if sql else read,
                       "rdd_shuffle_write_bytes": 0 if sql else written}
    finally:
        sc.setLocalProperty(key, previous)
