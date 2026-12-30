
## Partition-Parallel Predictable Plug-In Empirical-Bernstein Permutation SHAP on Apache Spark MLlib

You are a Principal Distributed Systems Engineer, Statistical Learning Theorist, and Reproducible ML Researcher executing natively on **Ubuntu 24.04 LTS**. Two foundational documents are in `docs_input/`:
1. `Partition_Parallel_SHAP_Literature_Survey-v2.docx` (20-paper 2020–2026 journal survey & problem formulation)
2. `PP_EB_SHAP_Project_Proposal_and_Case_Study_Plan.docx` (execution plan, dual-backend architecture, and UCI Forest Covertype case study)

Build the **complete, end-to-end, publication-grade, laptop-reproducible repository**, execute all automated tests, controlled benchmarks, and the supervisor case study **strictly on real logged runs**, and produce a clean academic deliverable package.

---

## 0. UBUNTU 24 + CODEX EXECUTION RULES (STRICTLY ENFORCED)
1. **Verified Environment & Interpreter Hygiene:**
   - Executing natively on **Ubuntu 24.04 (bash)**. Always run commands with `.venv/bin/python` (Python 3.11) and never modify Ubuntu's system Python 3.12.
   - Dependencies are already pre-installed in `.venv` (`pyspark==3.5.3`, `numpy>=1.26,<2.0`, `scipy`, `pandas`, `pyarrow`, `scikit-learn`, `matplotlib`, `pyyaml`, `psutil`, `pytest`, `nbformat`, `nbconvert`, `ipykernel`, `python-docx`). Keep `numpy<2.0` pinned.
   - Use `JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64` (OpenJDK 17 is verified and required for PySpark 3.5.3; never fall back to Java 21).
   - Check `./data_cache` first for UCI Covertype (`fetch_covtype(data_home="./data_cache", download_if_missing=True)`).
2. **PySpark 3.5.3 Linux Configuration (`src/spark_utils.py`):**
   - Explicitly set `os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"`, `os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"`, `os.environ["PYSPARK_PYTHON"] = sys.executable`, and `os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable` BEFORE creating `SparkSession`.
   - Configure `spark.driver.host=127.0.0.1`, `spark.driver.bindAddress=127.0.0.1`, `spark.ui.showConsoleProgress=false`, `spark.sql.execution.arrow.pyspark.enabled=true`, `spark.local.dir=<repo_root>/_spark_tmp`, and `spark.driver.memory=4g` (configurable in `configs/experiments.yaml`).
   - Verify Parquet write/read and MLlib `PipelineModel.write().overwrite().save()` in Phase 1.
3. **Timeout-Safe Execution:**
   - Run Experiments 1–5 one script at a time with incremental CSV/JSON writes to `results/`, and always close `SparkSession` inside `try/finally` blocks.

---

## 1. MANDATORY RESEARCH & MATH CORRECTIONS OVER THE UPLOADED DOCUMENTS
Treat this section as authoritative whenever it conflicts with either `.docx`:

1. **Upgrade Primary Bound to `Block-PrPl-EB` (Unifying Survey Refs [7] & [8] with Chan–Welford):**
   - Keep Fixed Hoeffding and Maurer–Pontil Empirical Bernstein (single-stage T=1 and union-bound T=6, delta_t = delta/T) as **ablation baselines**.
   - Document explicitly why Maurer–Pontil at K=50, d=10, T=6, delta=0.05 has a zero-variance O(1/m) floor of 0.1159 at m=500 and 0.0579 at m=1000 (making early retirement impossible at tau in {0.03, 0.02, 0.01}).
   - Implement **Stage-Blocked Predictable Plug-In Empirical Bernstein (`Block-PrPl-EB`)** as the **primary proposed bound**, directly linking Howard et al. (2021) [7] and Waudby-Smith & Ramdas (2024) [8] to Chan–Welford reduction:
     - Rescale marginals Delta in [-1, 1] to Delta_tilde = (Delta + 1)/2 in [0, 1] on the driver from Chan stats: mean_tilde_s = (mean_s + 1)/2, M2_tilde_s = M2_s / 4.
     - **Stage 0 Pilot** (m_0 = 100): set lambda_0 = 0 (contributes exp(0)=1, zero penalty) purely to initialize predictable mu_hat_0 = mean_tilde_0 and regularized sigma_hat_0^2 = (0.25 + M2_tilde_0) / (m_0 + 1).
     - **Stages s = 1, ..., T** (default cumulative schedule: `m_schedule = [100, 500, 1000, 2000, 4000, 8000, 16000]`):
       - Exact sample-level predictable quadratic variation via the **parallel-axis identity** (zero raw samples shuffled):
         v_s = M2_tilde_s + delta_m_s * (mean_tilde_s - mu_hat_{s-1})^2
       - Predictable betting fraction (cap `eb_c = 0.75`, L = ln(2 * K_scope * d_eff / delta) where K_scope = K for batch-simultaneous FWER or 1 for single-instance mode — always log which scope is active):
         lambda_s = min(eb_c, sqrt(2 * L / (sigma_hat_{s-1}^2 * (m_s - m_0)))),   psi_E(lambda) = -ln(1 - lambda) - lambda
       - Accumulate scalar sums per (k, i): W_t = sum_{s=1}^t lambda_s * delta_m_s, U_t = sum_{s=1}^t lambda_s * delta_m_s * mean_tilde_s, P_t = sum_{s=1}^t psi_E(lambda_s) * v_s.
       - Update predictable estimates **strictly after** stage s: mu_hat_s = mean_tilde_cum_s, sigma_hat_s^2 = (0.25 + M2_tilde_cum_s) / (m_cum_s + 1).
       - Exact anytime-valid confidence interval in original Delta in [-1, 1] units (zero ln(T) union-bound penalty):
         mu_w_t = 2 * (U_t / W_t) - 1,   eps_PrPl_EB_t = 2 * (L + P_t) / W_t,   CI_t = [mu_w_t - eps_PrPl_EB_t, mu_w_t + eps_PrPl_EB_t]
       - Keep the **unweighted** Chan-merged mean phi_hat_{k,i} as the point estimate (preserving exact < 1e-10 telescoping additivity). When reporting a symmetric radius centered at phi_hat_{k,i}, report eps_sym_t = eps_PrPl_EB_t + |mu_w_t - phi_hat_{k,i}| (exact by triangle inequality).

2. **Track Sampled Baseline phi_hat_{0, m_k} Inside Partition Reduction:**
   - Accumulate `(count, mean_fz)` for f(z_r) inside every partition summary and merge via Chan's mean update so Test T4 additivity and waterfall baselines are exact.
   - Distribute remainder samples deterministically when `delta_m % P != 0` so sum_p m_p == delta_m_t identically.

3. **Consistent Communication Complexity & Honest Backend A Shuffle Measurement:**
   - Backend B reduction traffic is O(T * P * K * d_eff) (and O(P * K * d_eff) per checkpoint), plus broadcast cost O(P * (|B|*d + |f| + T*K*d)).
   - Do **not** label Backend A as zero-shuffle. Backend A invokes `mllib_model.transform()` and computes telescoping diffs via Spark SQL `Window.partitionBy("k", "sample_id").orderBy("step")`, which triggers an O(m * K * d) shuffle — measure and report it honestly against Backend B.
   - In `local[*]` mode, RDD `treeReduce` payloads do not appear in SQL Shuffle Read/Write counters; log **both**: (a) Spark listener SQL Shuffle Read/Write bytes and (b) explicit `len(pickle.dumps(...))` reduction-edge bytes vs. the raw-sample counterfactual (m * K * d_eff * 8 bytes).

4. **Fix Test T3 (Birthday Paradox) & Add Test T8 (Extractor Parity):**
   - **Never** assert "zero duplicate permutations across partitions" (at d=10, m=5000, birthday collisions occur ~96.8% of the time under perfect independence). Verify disjoint `SeedSequence([master_seed, stage_id, partition_id])` states AND check that empirical cross-partition duplicate rate is statistically consistent with uniform 1/d! sampling.
   - Add **T8**: assert max |f_Backend_B(X) - f_MLlib(X)| < 1e-6 for every supported MLlib model (`LogisticRegression`, `RandomForestClassifier`, and `MultilayerPerceptronClassifier` if enabled), including a zero-variance `StandardScaler` edge case.

5. **Fix One-Hot Encoding Trap in UCI Covertype Tier 2:**
   - Support `feature_groups: List[List[int]]` across exact SHAP, sequential SHAP, Backend A, and Backend B:
     - **Raw mode** (`d = 10, 14, 30, 54`): used strictly for computational scalability stress tests (Exp 5).
     - **Grouped semantic mode** (`d_eff = 12`: 10 continuous features + 1 `Wilderness_Area` 4-col group + 1 `Soil_Type` 40-col group): used for ecologically valid Case Study explanations.

6. **Prevent Leakage & Keep Laptop Runtime Realistic:**
   - Split train/val/test BEFORE fitting `StandardScaler` or sampling `B`. Draw `B` strictly from the training split with zero overlap against `X_exp`.
   - Select Case Study Archetypes A (P approx 0.95), B (P approx 0.51), and C (P approx 0.06) **programmatically** from the held-out test set closest to those predicted probabilities.
   - Use B = 250–500 (configurable) for brute-force 2^10 * |B| exact SHAP audits so CPU runtime stays fast, and B = 1,000 for Tier 2 scalability tests.

7. **Upgraded Coverage Audit & High-Novelty Ablation Toggles:**
   - Run **Exp 2** with R = 200 independent seeded runs + Wilson 95% CIs across: (a) fixed-m coverage, (b) adaptive checkpoint-stopped `Block-PrPl-EB` coverage, and (c) a **failing naive continuous-peeking Wald 95% CI** baseline showing empirically why unadjusted peeking breaks 95% coverage.
   - Support clean toggles in `configs/experiments.yaml`:
     - `stop_mode`: `"precision"` (primary: max_i eps_{k,i} <= tau) vs. `"sign_or_precision"` (retire once every feature is either sign-certified 0 not in CI_{k,i} or precision-certified eps_{k,i} <= tau).
     - `use_antithetic`: `false` (primary) vs. `true` (pairs pi_r and pi_r^rev on shared z_r as one i.i.d. unit in [-1, 1]; always compare at **matched total f(.) evaluations**).
     - Optional 3rd model: Spark MLlib `MultilayerPerceptronClassifier` (`[d, 16, 2]`) with vectorized NumPy forward pass in `model_extractors.py` to prove genuine non-tree model-agnosticism where TreeSHAP cannot apply.

8. **Foundational Citations Note:**
   - In `docs/final_report_draft.md`, keep the 20-paper 2020–2026 journal matrix intact while citing foundational pre-2020 works separately: Lundberg & Lee (2017), Welford (1962), Chan, Golub & LeVeque (1983), and Maurer & Pontil (2009). Never fabricate DOIs.

---

## 2. TARGET REPOSITORY ARCHITECTURE
```text
pp_eb_shap/
├── README.md                        # Setup, exact commands, repro guide
├── requirements.txt                 # Pinned dependencies (pyspark==3.5.3, numpy>=1.26,<2.0, etc.)
├── configs/
│   └── experiments.yaml             # Master seeds, checkpoints, partition grids, eb_c, feature modes, Backend A caps
├── src/
│   ├── __init__.py
│   ├── spark_utils.py               # SparkSession builder (JAVA_HOME, SPARK_LOCAL_IP, PYSPARK_PYTHON), hardware logger, Shuffle listener
│   ├── data_pipeline.py             # Covertype load (./data_cache first), binary filter (Classes 1 & 2 = 495,141), Parquet split, train-only stratified B
│   ├── train_mllib.py               # Spark MLlib Pipelines: LogisticRegression, RandomForestClassifier, optional MLP; zero full .collect()
│   ├── model_extractors.py          # Vectorized NumPy adapters (Scaler+LR, flat-array RF via _java_obj.rootNode(), optional MLP)
│   ├── stats_bounds.py              # Welford online update, Chan merge, parallel-axis v_s, Hoeffding, Maurer-Pontil EB, Block-PrPl-EB, Wald peeking
│   ├── exact_shap.py                # Brute-force 2^{d_eff} * |B| interventional SHAP (guard d_eff <= 12)
│   ├── sequential_shap.py           # Single-worker NumPy permutation baseline (standard & antithetic, grouped players)
│   ├── spark_shap_backend_a.py      # Native Spark MLlib DataFrame path (mapInPandas + mllib_model.transform + SQL Window + agg)
│   ├── spark_shap_backend_b.py      # Broadcast vectorized mapPartitions + Welford + Chan treeReduce + payload byte counter
│   └── adaptive_controller.py       # Geometric checkpoint loop, Stage-0 pilot, early retirement (precision & sign_or_precision), sign receipts
├── experiments/
│   ├── run_exp1_accuracy.py         # Convergence vs exact phi, Block-PrPl-EB vs Maurer-Pontil vs Hoeffding tightness
│   ├── run_exp2_coverage.py         # R=200 audit: fixed-m, adaptive Block-PrPl-EB, & failing Wald peeking; Wilson 95% CIs
│   ├── run_exp3_parallel.py         # local[1,2,4,8], P in {1,2,4,8,16,32}, physical vs logical cores, Backend A vs B, shuffle & payload bytes
│   ├── run_exp4_adaptive.py         # K=50 plots, tau in {0.03,0.02,0.01}, precision vs sign_or_precision, matched-eval antithetic toggle
│   ├── run_exp5_scalability.py      # Rows 50k->495k, raw d in {10,14,30,54} + grouped d_eff=12, peak driver RSS (psutil)
│   └── plot_figures.py              # 300-DPI colorblind-safe Matplotlib figures
├── notebooks/
│   └── covertype_case_study.ipynb   # Executed notebook: 3 programmatic archetypes, waterfall receipts, m=100 rank-flip, Wald peeking demo, grouped vs raw check
├── results/                         # Auto-generated raw CSV/JSON logs, hardware_info.json, figures/*.png
├── docs/
│   └── final_report_draft.md        # Methodology, proofs, complexity table, REAL logged results, honest limitations, viva Q&A
└── tests/
    └── test_correctness.py          # Automated pytest gate covering T1–T8
```

---

## 3. MANDATORY AUTOMATED TEST GATE (`tests/test_correctness.py`)
All 8 tests **must pass** before running Experiments 1–5:
- **T1 (Chan & Parallel-Axis Equivalence):** Spark `treeReduce` global mean/variance matches `np.var(..., ddof=1)` within `< 1e-10`; parallel-axis `v_s` matches brute-force sum((Delta_tilde_r - a)^2) within `< 1e-10`.
- **T2 (Partition-Count Invariance):** Across `P in {1, 2, 4, 8}`, sum_p m_p == delta_m_t identically (including non-divisible `delta_m = 503`), and unbiased phi_hat agrees within MC SE.
- **T3 (PRNG Independence — No Birthday Bug):** Assert all `SeedSequence([master_seed, stage_id, partition_id]).generate_state(4)` tuples are strictly unique across `(stage, partition)`, and verify empirical cross-partition duplicate rate is statistically consistent with uniform 1/d! sampling.
- **T4 (Exact Telescoping Additivity):** Assert |sum_i phi_hat_{k,i} - (f(x_k) - phi_hat_{0, m_k})| < 1e-10 across raw/grouped and standard/antithetic modes.
- **T5 (Backend Consistency):** Assert Backend A, Backend B, and sequential baseline agree with exact phi and each other within theoretical 4 * SE.
- **T6 (Bound Ordering & Shrinkage):** Assert Hoeffding, Maurer–Pontil EB, and `Block-PrPl-EB` shrink monotonically with m and satisfy eps_PrPl_EB < eps_MP_EB << eps_Hoeff on a low-variance synthetic predictor.
- **T7 (Zero Driver Collection Guard):** Static AST check on `data_pipeline.py` and `train_mllib.py` + runtime check confirming `.collect()` / `.toPandas()` is never called on full dataset D or raw marginal draws.
- **T8 (Model-Extractor Parity):** Assert max |f_Backend_B(X) - f_MLlib(X)| < 1e-6 for `LogisticRegression`, `RandomForestClassifier` (and `MLP` if enabled), including a zero-variance `StandardScaler` edge case.

---

## 4. KEY IMPLEMENTATION & INTEGRITY RULES
1. **Vectorized RF Extraction (`model_extractors.py`):** Traverse `tree._java_obj.rootNode()` once on the driver into contiguous NumPy arrays (`left`, `right`, `feat`, `thresh`, `prob_pos`). Spark MLlib `RandomForestClassificationModel` averages **normalized leaf class-probability distributions** across trees (not majority vote). Score chunks via vectorized NumPy indexing (zero Python per-row recursion).
2. **Backend B Streaming:** Process chains in vectorized chunks (`chunk_size = 64` or `128`), reuse f(z_r) across active instances k in A, update Welford `(m_p, mean_p, M2_p)` in `float64`, and discard raw draws immediately.
3. **Backend A Caps:** Set explicit laptop-safe caps in `configs/experiments.yaml` (e.g., d=10, K <= 20, m <= 5000 in Exp 3) and document any capped regime transparently.
4. **Zero Fabrication Policy:** NEVER invent, estimate, or round upward any metric. Log exact Ubuntu OS, CPU model, physical vs. logical cores, RAM, Python, Java, PySpark versions, and master seeds into `results/hardware_info.json`. Honestly report small-budget Spark stage-launch overhead crossover points (where NumPy beats Spark) and TreeSHAP's tree-only speed advantage.

---

## 5. STAGED EXECUTION WORKFLOW
Execute one phase at a time; pause and report real command outputs at each milestone gate:
- **Phase 1 (Scaffold & Linux Spark Smoke Test):** Verify `.venv/bin/python`, `JAVA_HOME`, `pyspark`, `./data_cache`; create repo tree, `requirements.txt`, `configs/experiments.yaml`, and `src/spark_utils.py`. Run a Spark smoke test verifying `SparkSession`, Parquet write/read, and MLlib model save/load.
- **Phase 2 (Data, Models & Extractors):** Implement `data_pipeline.py`, `train_mllib.py`, and `model_extractors.py`. Run on Covertype binary dataset and log real ROC-AUC/accuracy/F1 for `d=10`, `d=14/30/54`, and grouped check.
- **Phase 3 (Math, Exact, Sequential & Dual Spark Backends):** Implement `stats_bounds.py`, `exact_shap.py`, `sequential_shap.py`, `spark_shap_backend_a.py`, `spark_shap_backend_b.py`, and `adaptive_controller.py`. Run `.venv/bin/pytest -v tests/test_correctness.py` until **8/8 tests (T1–T8) pass cleanly**.
- **Phase 4 (Controlled Experiments & Plotting):** Run `run_exp1_accuracy.py` through `run_exp5_scalability.py` one script at a time, inspect logged CSV/JSON outputs, then run `plot_figures.py`.
- **Phase 5 (Case Study, Final Report & Viva Pack):** Build and execute `notebooks/covertype_case_study.ipynb` via `nbconvert --execute`, then generate `README.md` and `docs/final_report_draft.md` populated strictly from real logged results in `results/`.
