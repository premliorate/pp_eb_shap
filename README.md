# PP-EB-SHAP on Apache Spark MLlib

Explain a binary classifier's fitted probability with permutation SHAP. Spark workers retain means, centred sums of squares and a sampled reference score. The driver converts the summaries into stage-blocked predictable plug-in empirical Bernstein confidence sequences. The point estimate stays additive at the actual stopping time.

**Start with the [case study preview](results/covertype_case_study.html)** or open the [executed notebook](notebooks/covertype_case_study.ipynb). The [academic report](docs/final_report_draft.md) contains the proofs, seven benchmark figures, literature matrix and 12 viva questions. See the [measurement protocol](experiments/PROTOCOL.md) for comparison rules and the [run logs](results/) for full precision. Download the HTML and open it locally if your repository viewer displays source.

## Findings from the saved runs

| Question | Evidence |
|---|---|
| How close was the estimate? | At 10,000 draws the ten-input RF had [MAE 0.000465](results/exp1_accuracy.csv) on a fixed held-out plot. |
| Did the confidence sequences cover? | [200/200](results/exp2_coverage.csv) trials covered all ten features at both adaptive endpoints. Unadjusted Wald covered throughout the repeated-look window in 2/200. |
| When did Spark help? | At 20 plots × 5,000 units [Backend B took 1.0201 s](results/exp3_parallel.csv) on eight threads and eight partitions. Sequential NumPy took 3.4396 s and won the two smaller workloads. |
| What did stopping buy? | At tolerance 0.02 the standard sign-or-precision rule [saved 87.5% of scores](results/exp4_adaptive.csv) against the full schedule. Strict precision saved none. At 0.01 all 50 strict runs exhausted the cap. Standard sampling gave lower mean radii than pairs at [all six matched budgets](results/exp4_matched.csv). |
| Did partitioning change the target? | The largest [matched-stream discrepancy](results/exp5_scalability.csv) across means, M2 and reference means was 1.4210854715202004e-14. All 20 scaling cells completed without a driver OOM. |

These are single-machine measurements. The coverage audit conditions on one trained RF, one test instance and one finite reference set. Timing cells have one observation each. The statistical guarantee addresses Monte Carlo error only.

## Ubuntu 24.04 environment

Run from the repository root using Bash. The recorded [host](results/hardware_info.json) used OpenJDK 17, CPython 3.11.18, PySpark 3.5.3, NumPy 1.26.4 and PyArrow 17.0.0. Use the existing virtual environment when available. For a fresh checkout with **uv** installed, create an isolated interpreter without changing Ubuntu's system Python.

```bash
sudo apt-get update
sudo apt-get install openjdk-17-jdk-headless
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
uv python install 3.11.18
uv venv --python 3.11.18 --seed .venv
.venv/bin/python -m pip install -r requirements.txt
```

Keep NumPy below 2.0 and PyArrow at 17.0.0. The installed PyArrow 27 build required NumPy 2. Reset these shell variables in each new shell. The project root on PYTHONPATH lets Jupyter and Spark workers import the same modules. The project pytest configuration excludes two ROS launch plugins compiled for system Python.

```bash
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export PATH="$PWD/.venv/bin:$JAVA_HOME/bin:$PATH" PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export JUPYTER_DATA_DIR="$PWD/_spark_tmp/jupyter" JUPYTER_RUNTIME_DIR="$PWD/_spark_tmp/runtime"
export MPLCONFIGDIR="$PWD/_spark_tmp/mpl" IPYTHONDIR="$PWD/_spark_tmp/ipython"
"$JAVA_HOME/bin/java" -version
.venv/bin/python -c 'import sys,numpy,pyspark,pyarrow; print(sys.executable,sys.version,numpy.__version__,pyspark.__version__,pyarrow.__version__)'
```

Spark and Jupyter require local socket access. Spark uses loopback, four GiB of driver heap and repository-local scratch space. Close other Spark jobs first. Reproduction replaces generated files, so keep a separate checkout if preserving this run.

## Reproduce the evidence

### 1. Smoke test, data and models

```bash
.venv/bin/python -m tests.smoke_spark
.venv/bin/python -m src.data_pipeline
.venv/bin/python -m src.train_mllib
```

The data pipeline reads the local scikit-learn Covertype cache first. An empty cache needs network access for the initial download. It keeps classes 1 and 2, assigns class 1 (Spruce/Fir) to label 1 and splits by seeded source ID before sampling or training. The training references contain 250 and 1,000 rows. The [split audit](results/phase2_data.json) and [model audit](results/phase2_models.json) are retained. Parquet, MLlib model directories and the downloaded data are regenerated under `data_cache/` and excluded from Git. Do not skip training on a fresh checkout.

### 2. Require all eight tests to pass

```bash
.venv/bin/pytest -v tests/test_correctness.py
```

The gate checks Chan reduction and predictable variation, partition allocation, seed streams and collisions, telescoping, backend agreement, interval construction and stopping, driver collection guards, and extractor parity for all nine saved fits including the constant-column fixture. See the [final transcript](results/phase5_pytest.txt). A third-party PySpark distutils deprecation warning can appear on Python 3.11.

### 3. Run experiments separately, in order

Wait for each command to finish successfully before starting the next. Experiment 2 validates the model UID and background IDs in Experiment 1's cache. After retraining, regenerate the cache. Experiment 3 starts each master in sequence. Experiment 5 trains temporary scaling-only models and leaves Phase 2 pipelines untouched.

```bash
.venv/bin/python -m experiments.run_exp1_accuracy
.venv/bin/python -m experiments.run_exp2_coverage
.venv/bin/python -m experiments.run_exp3_parallel
.venv/bin/python -m experiments.run_exp4_adaptive
.venv/bin/python -m experiments.run_exp5_scalability
.venv/bin/python -m experiments.plot_figures
```

The [configuration](configs/experiments.yaml) records seeds, dimensions, stage counts, tolerances and backend caps. The scripts write incremental CSVs and per-experiment configuration snapshots. The [figures](results/figures/) are generated from these logs. For fresh console transcripts, redirect each command separately using Bash pipefail and tee. The report describes the archived measurements and is not regenerated by the scripts.

### 4. Execute the held-out case study and export its preview

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/covertype_case_study.ipynb
.venv/bin/python notebooks/export_preview.py
```

The notebook checks its interpreter, reads the original Phase 2 test split and loads the saved 54-input RF and ten-input MLP. Exp 2 and its coverage figure must exist. The preview exporter validates execution order and outputs, preserves diagnostic streams in a separate log and embeds the charts in HTML. The [case directory](results/case_study/) contains the source IDs, terrain, signed intervals, sampled baselines, pilot repeats, stage traces and one-hot audit.

## Reading the ecological receipts

The RF test scores ranged from 0.125266 to 0.890848. The nearest points to the two extreme targets are therefore less extreme than requested. Each row below met a 0.02 symmetric precision target. The RF family controls all 36 contributions jointly. The MLP has a separate ten-feature guarantee.

| Plot | Source ID | RF P(Spruce/Fir) | Units | Positive / negative / ambiguous |
|---|---:|---:|---:|---:|
| [A](results/case_study/RF_A.png) | 557959 | 0.890848 | 2,000 | 6 / 0 / 6 |
| [B](results/case_study/RF_B.png) | 516093 | 0.509998 | 4,000 | 2 / 2 / 8 |
| [C](results/case_study/RF_C.png) | 18556 | 0.125266 | 4,000 | 1 / 4 / 7 |

The [MLP receipt](results/case_study/MLP_B.png) on B used 16,000 units. Grouping wilderness and soil kept all category blocks one-hot and used 18,500 scores versus 81,500 in the raw game. Grouping changes the estimand. The 495,000-row scaling fit uses a separate 141-row holdout, including all 50 explanation rows, and reuses some original validation and test observations. It is excluded from the entire held-out case study.

## Code map

- [Bounds and merge algebra](src/stats_bounds.py) and [adaptive controller](src/adaptive_controller.py) implement the pilot, predictable bets, confidence centres and retirement.
- [Exact](src/exact_shap.py) and [sequential](src/sequential_shap.py) implementations provide reference calculations.
- [Backend A](src/spark_shap_backend_a.py) uses native MLlib and SQL windows. [Backend B](src/spark_shap_backend_b.py) broadcasts [NumPy adapters](src/model_extractors.py) and merges moments via treeReduce.
- [Spark utilities](src/spark_utils.py) record the hardware and listener metrics. SQL and RDD counters and logical pickle payloads have separate meanings.
- [Survey and proposal](docs_input/) supply research context. See the report's journal appendix for the seven recent DOI records awaiting human verification.
