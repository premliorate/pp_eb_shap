# Phase 4 measurement protocol

Use the saved Phase 2 splits and pipelines. Run each command separately from the repository root, in order. The scripts replace their own result files. The first five write a copy of the active configuration under results. The Spark master for each run is set in the script. The settings below were used for these measurements.

```bash
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
.venv/bin/python -m experiments.run_exp1_accuracy
.venv/bin/python -m experiments.run_exp2_coverage
.venv/bin/python -m experiments.run_exp3_parallel
.venv/bin/python -m experiments.run_exp4_adaptive
.venv/bin/python -m experiments.run_exp5_scalability
.venv/bin/python -m experiments.plot_figures
```

The numeric tables are the CSVs in results. Their model evaluations count rows scored by the explanation algorithm, excluding external checks and model fitting. Reported wall times are single observations on this laptop. The local Spark scheduler can place tasks on any of the 4 performance and 4 efficiency cores. There are 12 logical processors. No core affinity was imposed. Hardware details are in exp3_host.json.

## 1. Errors and radii

Take the first row of the frozen explanation set sorted by source ID. Hold the finite 250-row training background fixed. Enumerate 1,024 coalitions per model. The exact JSON caches include the row ID, reference IDs, model UID and single-draw variance. Estimate attributions for the three fixed models using nested cumulative samples, the same seeds and eight partitions on local[8]. Error metrics use the unweighted point estimates. Bound summaries average over the ten features. Tightening ratios divide the means. Blank Block entries mark the zero-bet pilot. The six-look MP guarantee covers the six post-pilot checkpoints only. The pilot MP number uses the same formula for reference.

## 2. Coverage

Condition on the RF, instance, features and background in the RF cache. Each of 200 independently spawned seeds runs one path in one Spark task, in five batches of 40 tasks in one local[8] session. Workers use the same draw_chunks function and Welford updates as Backend B. Each stage has a distinct RNG stream. The driver receives only outcomes. Methods on a trial share the same draws. The fixed look is 2,000. Both adaptive rules use the full configured checkpoint schedule and the original 10-feature family at tolerance 0.02. Coverage checks the weighted interval, while precision uses the radius about the unweighted mean. Reaching the cap without meeting the stopping target is flagged separately.

The Wald anytime event requires coverage at **every integer** from 100 to 2,000. First misses are diagnostics using known truth. They are not a deployable stopping rule. Unadjusted Wald is pointwise 95% per coordinate. Compare its fixed-look joint coverage with repeated looks, with Bonferroni across features only, and with elevation alone. Wilson intervals are two-sided 95% intervals across trials for each event. This conditional audit cannot establish performance on other plots or predictors.

## 3. Scaling

Each master gets an untimed warm-up for each implementation. Time the explanation call including broadcast, computation, reductions and metric collection. Exclude loading, model extraction, JVM startup and external accuracy checks. For each backend and master, divide its P=1 time by the time at P. Divide again by P for efficiency. The vs_local1 column uses the same backend's local[1], P=1 time. For crossover use one single-threaded NumPy time per workload and the local[8], P=8 Spark times. The master column for NumPy records the surrounding session.

K and m match. Native MLlib scores K × m × 11 inputs. NumPy and Backend B score m × (1 + 10K) because they share background scores. A and B agree on identical draws within 1e-10. The SQL window can avoid a shuffle with a single input partition. Read and write are separate listener counters. Serialized summary sizes are logical pickle payloads, distinct from Spark RDD shuffle bytes and from the hypothetical raw double array.

## 4. Stopping

Every rule runs afresh on all 50 held-out plots. Keep K_scope=50 throughout. Compare elapsed time and score counts to an independently timed seven-stage full run with the same sampler. The Hoeffding counts are analytic ceilings only. No runtime is inferred from those ceilings. Histograms count independent units, including capped rows. Inspect certified before claiming a target was met. A sign certificate excludes zero from the native interval. A sign-or-precision receipt can have features wider than the precision tolerance.

Standard and paired units have different costs. A pair uses a common start and endpoint, contributes one averaged marginal vector and represents two permutations. Allocate each shared background score evenly across active instances when reporting individual costs. The adaptive tables describe each sampler's own stopping costs. Use **exp4_matched.csv** for direct standard versus paired comparisons. It keeps all 50 plots active, retains a 100-unit pilot and uses six checkpoint budgets at common multiples of 501 and 951 actual scores. It reports certification counts at each look, without retiring rows.

## 5. Scalability

Train new RF pipelines for computation only. The first three nested sets come from the original training split. For 495,000 unique training rows, reserve a separate 141-row holdout from the 495,141 binary rows, including the full 50-plot explanation batch. That fit reuses some original validation and test rows. Never use it for predictive evaluation or case-study explanations. Check membership of all 1,000 reference rows and exclusion of all explanation IDs at every size. Reuse the 54-column model for the grouped path.

For each fit time training on a materialized Spark frame, extraction and the Backend B call separately. The total sums these three components. Peak driver RSS samples the Python driver and local JVM together every 20 ms during fit, extraction and explanation. It excludes Python workers, may miss short peaks and includes JVM memory retained between cells. Spark fit and SHAP are compared at fixed K=5 and m=500. Two independent P=4 and P=8 runs measure Monte Carlo variation. An additional untimed control maps the same eight logical streams to four physical partitions and checks means, M2 and sampled baselines against eight physical partitions at 1e-10 absolute tolerance.
