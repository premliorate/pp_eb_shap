# Partition-parallel permutation SHAP with predictable empirical Bernstein confidence sequences

**A reproducible Apache Spark MLlib study of forest cover classification**  
Prem Santh C K and Saran Karthik · Research draft for supervisor review

[Case study](../notebooks/covertype_case_study.ipynb) · [Rendered notebook](../results/covertype_case_study.html) · [Measurement protocol](../experiments/PROTOCOL.md) · [Run records](../results/)

## 1. Executive summary

How many perturbations does a local explanation need, and which information must move between Spark workers to justify stopping? We answer these questions for binary probabilities. A worker retains the count, mean, centred sum of squares and sampled background mean. A driver uses these summaries to reconstruct the exact sample-level variance penalty for bets fixed before each stage. This permits simultaneous uncertainty statements at adaptive stopping times without transmitting individual feature marginals.

On one fixed ten-feature plot, the random forest's mean symmetric radius at 10,000 units was 0.004053, against 0.034616 for fixed Hoeffding. All 200 independent RF trials covered all ten features at the adaptive endpoint. Only 2 of 200 paths kept all ten unadjusted Wald intervals valid throughout the repeated-look audit. At the largest crossover workload, the NumPy partition backend took 1.0201 seconds on eight local threads, compared with 3.4396 seconds sequentially. The sequential path won both smaller workloads.

The principal qualification concerns **what a certificate promises**. At tolerance 0.01 none of the 50 plots met strict precision by 16,000 standard draws. All met the alternative rule that accepts a definite direction in place of a narrow interval. Paired permutations produced wider mean radii at every matched budget. These observations delimit the practical value of the method.

## 2. Problem, evidence and estimand

The supplied survey connects the complexity of empirical SHAP [3,4], tree-specific acceleration [2,15], distributed feature computation [6,17,18] and sequential concentration [7,8]. The proposal motivates two execution paths. The contribution evaluated here is a stagewise implementation of existing confidence-sequence theory using mergeable moments. We retain the proposal's checkpoint Bonferroni bound as an ablation. We make no priority claim for a new concentration inequality. The survey matrix and citation numbering are preserved in Appendix A.

Fix a fitted score $f$ in $[0,1]$, a finite training reference $B$, and $K$ held-out inputs. Let $q=d_{\mathrm{eff}}$ players partition the $d$ columns. For a coalition $S$, $x_S:z_{-S}$ takes every column of each selected player from $x$ and the rest from the **same** reference row $z$. The target of the explanation [F1] is

$$
v_k(S)=|B|^{-1}\sum_{z\in B} f(x_{k,S}:z_{-S}),\qquad
\phi_{ki}=\sum_{S\subseteq[q]\setminus\{i\}}
\frac{v_k(S\cup\{i\})-v_k(S)}{q{q-1\choose |S|}} .
$$

A uniform permutation puts exactly the set $S$ before $i$ with probability $|S|!(q-|S|-1)!/q!$, the weight above. Sampling that permutation and an independent uniform row of $B$ with replacement therefore gives a marginal $\Delta_{ki}\in[-1,1]$ of mean $\phi_{ki}$. This proves unbiasedness for a fixed sample size. Adaptive stopping need not preserve unbiasedness. The sequential guarantee concerns coverage.

The design seeks low elapsed time and communication subject to simultaneous coverage at least $1-\delta$ and a declared stopping rule. Random streams are keyed by master seed, stage and partition. We model new independent units as conditionally fresh given all past stages. Dependence across features and plots within a unit is allowed. Common reference draws reduce scoring work. A permutation and its reversal on the same row count as one independent unit after averaging. Their marginals have identical expectations by reversal symmetry.

The intervals condition on the training outcome, reference, selected plots and game. They do not account for model misspecification, reference selection, spatial dependence, calibration or off-manifold substitutions [9,10]. A cover prediction is an association. It cannot establish an ecological intervention effect.

## 3. Statistical construction and proofs

### 3.1 Exact sufficient statistics

Suppress the instance and feature indices. For a set $A$ define $a=|A|$, $u_A$ its mean and $M_A=\sum_{j\in A}(x_j-u_A)^2$. Let $B'$ be a disjoint block of size $b$ with mean $u_B$ and sum $M_B$. Set $n=a+b$ and $h=u_B-u_A$. Empty blocks act as identities. Summing all observations gives $u=u_A+bh/n$. Expanding about each local mean eliminates the cross term because local residuals sum to zero. Hence

$$
M=M_A+M_B+a(u_A-u)^2+b(u_B-u)^2
=M_A+M_B+\frac{ab^2+ba^2}{n^2}h^2
=M_A+M_B+\frac{ab}{n}h^2 .
$$

This proves the Chan merge [F3] for arbitrary partitions by induction. For a singleton $b=1$, $M_B=0$ and the correction is $(x-u_A)(x-u)$, exactly Welford's recurrence [F2]. Thus $M/(n-1)$ is the usual sample variance for $n>1$. Exactness is algebraic. Floating-point reduction order can change the last bits. Apply the same mean merge to $f(z)$, with one value per unit for each active instance.

### 3.2 Predictable blocking and parallel-axis identity

Write $Y=(\Delta+1)/2$, $\theta=(\phi+1)/2$. For a **new** block of $b_s=m_s-m_{s-1}$ units, let $\bar Y_s=(1+\bar\Delta_s)/2$ and $Q_s=M_s/4$. The pilot $m_0=100$ has $\lambda_0=0$ and contributes nothing to $W,U,P$. With cumulative moments through the preceding stage, set

$$
a=\widehat\mu_{s-1}=\bar Y_{\rm cum},\qquad
\widehat\sigma^2_{s-1}=\frac{0.25+Q_{\rm cum}}{m_{s-1}+1},\quad
L=\log\frac{2K_{\rm scope}q}{\delta},\quad
\lambda_s=\min\left(0.75,\sqrt{\frac{2L}{\widehat\sigma^2_{s-1}(m_s-m_0)}}\right).
$$

$K_{\rm scope}$ is the **original** batch size or one for an individual guarantee. The driver fixes $a,\lambda_s$ and the block size before sampling. For every reference point $a$,

$$
\sum_{j\in s}(Y_j-a)^2
=Q_s+2(\bar Y_s-a)\underbrace{\sum_{j\in s}(Y_j-\bar Y_s)}_{0}
+b_s(\bar Y_s-a)^2
= v_s .
$$

This is the parallel-axis identity. It recovers every unit's squared deviation from the predictable centre, even though workers transmit only block statistics. Set $\psi(\lambda)=-\log(1-\lambda)-\lambda$ and accumulate

$$
W=\sum_s b_s\lambda_s,\qquad U=\sum_s b_s\lambda_s\bar Y_s,\qquad
P=\sum_s\psi(\lambda_s)v_s .
$$

Only after this update may the new block change the cumulative moments for the next prediction. The pilot stays in the point estimate. There is no interval when $W=0$.

### 3.3 Why the confidence sequence is valid

Here is a direct derivation of the bounded-mean argument underlying [7,8]. For $|x|\le1$ and $0\le\lambda<1$, the absolutely convergent series for $\lambda x-\log(1+\lambda x)$ is bounded above by $\sum_{j\ge2}\lambda^j|x|^j/j\le x^2\psi(\lambda)$. Thus $\exp(\lambda x-\psi(\lambda)x^2)\le1+\lambda x$. Take $x=Y-a$ and condition on the history immediately before the draw. Since $\mathbb E[Y\mid\mathcal F_-]=\theta$ and $a,\lambda$ are predictable,

$$
\mathbb E_-\exp\{\lambda(Y-\theta)-\psi(\lambda)(Y-a)^2\}
\le e^{-\lambda(\theta-a)}[1+\lambda(\theta-a)]\le1 .
$$

Reflection $Y\mapsto1-Y$, $a\mapsto1-a$ proves the other tail with the same penalty. Bets held constant over a block remain predictable for each draw. Freezing the process on retirement is equivalent to setting future bets to zero.

**Three-line Ville argument.**

1. Multiplying the conditional factors yields two nonnegative supermartingales $M_t^\pm=\exp\{\pm(U_t-\theta W_t)-P_t\}$ with initial value one at the pilot.
2. For either process let $H$ be its first crossing of $e^L$. Summing the conditional increment inequalities multiplied by the predictable indicator of no previous crossing gives $e^L\Pr(H\le n)\le\mathbb E M_{H\wedge n}\le1$. Let $n$ increase without bound.
3. Union over two tails and all $K_{\rm scope}q$ coordinates costs at most $2K_{\rm scope}q e^{-L}=\delta$. Outside that event, $|U_t-\theta W_t|\le L+P_t$ simultaneously at every reported time.

No independence between coordinates is required. There is no $\log T$ charge. Inverting in the original units gives

$$
\mu_w=2U/W-1,\qquad \epsilon_{\rm PrPl}=2(L+P)/W,\qquad
I=[\mu_w-\epsilon_{\rm PrPl},\mu_w+\epsilon_{\rm PrPl}] .
$$

For $\widehat\phi$ the unweighted cumulative mean, the triangle inequality gives $|\widehat\phi-\phi|\le|\widehat\phi-\mu_w|+\epsilon_{\rm PrPl}=\epsilon_{\rm sym}$. The farther endpoint of $I$ attains that distance, so this is the smallest symmetric radius about $\widehat\phi$ containing the entire untruncated interval. A positive sign requires the native lower endpoint above zero. A negative sign requires the upper endpoint below zero. Otherwise the sign is ambiguous.

### 3.4 Local accuracy, stopping and baselines

Along any complete path the successive differences cancel, leaving $f(x_k)-f(z_r)$. Both directions of a pair share these endpoints, hence their average has the same sum. At the actual stopping count $m_k$ linearity gives

$$
\sum_i\widehat\phi_{ki} = f(x_k)-m_k^{-1}\sum_{r=1}^{m_k} f(z_r)
=f(x_k)-\widehat\phi_{0,m_k}.
$$

This holds pathwise at any stopping time. Feature-specific betting weights need not preserve it. Replacing the sampled baseline by the full-background mean would introduce a sample discrepancy. We test floating-point implementations against an absolute tolerance of $10^{-10}$. The [T4 log](../results/phase3_additivity.json) records a worst discrepancy of $2.220446049250313\times10^{-16}$.

Strict precision requires every symmetric radius at most $\tau$. Sign-or-precision accepts each feature with either that precision or a certified sign. At the last checkpoint the code records whether the rule succeeded. Write $D=K_{\rm scope}q$, $V=M/(m-1)$ and $C=\log(4TD/\delta)$. The fixed Hoeffding and two-sided Maurer–Pontil [F4] comparators for range length two are

$$
h_m=\sqrt{2\log(2D/\delta)/m},\qquad
b_m=\sqrt{2VC/m}+\frac{14C}{3(m-1)}.
$$

MP1 uses one fixed look. MP6 splits the failure probability across the six post-pilot looks. For $K=50,q=10,T=6,\delta=0.05$, $C=\log(240000)$. Even with $V=0$ the second term is approximately 0.1159 at 500 and 0.0579 at 1,000. This lower bound on the MP radius exceeds every tested tolerance, ruling out strict retirement at those looks.

The naive pointwise Wald comparator uses $\widehat\phi\pm z_{0.975}\sqrt{V/m}$ without a guarantee under repeated looks. The two-sided Wilson interval for $h$ hits among $R$ trials uses $p=h/R$ and endpoints $(p+z^2/(2R)\pm z\sqrt{p(1-p)/R+z^2/(4R^2)})/(1+z^2/R)$.

## 4. Execution and communication

Backend A emits the raw scalar columns in the saved VectorAssembler order, invokes the fitted MLlib pipeline, orders each plot and sample by step in a SQL window, and aggregates marginal means and sample variances. Backend B broadcasts a vectorized scorer and reference, scores bounded chunks inside partitions, and merges only summaries with treeReduce. The forest averages normalized leaf probabilities. The MLP reconstructs column-major affine weights, logistic hidden units and a two-class softmax. Zero standard deviation maps to zero scale.

For cumulative budget $m$, $P$ partitions, $K$ original plots and $T$ checkpoints, the following are upper bounds. The pilot contributes one more constant stage. Model size is $|f|$. The formulas count scalar payloads or rows with fixed-size score keys.

| Path | Scoring work | Data movement | Driver state |
|---|---|---|---|
| Exact finite game | $K 2^q$ times background size | Local cached reference | Coalition scores held for one plot, exponential in $q$ |
| A, native | $mK(q+1)$ rows | SQL window exchange $O(mKq)$ scored rows, $O(mKd)$ in raw mode, plus aggregation | $O(Kq)$ summaries and pipeline |
| B, reduction | $m(1+Kq)$ scores with all rows active | $O(PKq)$ per checkpoint, $O(TPKq)$ total | $O(Kq)$ cumulative statistical state plus final partials |
| B, broadcast | Reuse model and background across stages | $O(P(\lvert B\rvert d+\lvert f\rvert+TKd))$ | Model, reference and active inputs |
| B, paired | $m[1+K(2q-1)]$ scores | Same summary and broadcast orders as B | One mean and variance per averaged pair coordinate |

With retirement replace $K$ inside each stage's work by the active count and $m$ by its increment. Backend B therefore has reduction complexity $O(T P K d_{\mathrm{eff}})$ plus broadcast $O(P(|B|d+|f|+T K d))$. Counts bound logical traffic. RDD exchange, compression, local task results, Python serialization and the SQL listener measure different quantities. Backend A can avoid an exchange at one input partition. No physical network transfer is inferred from local counters.

## 5. Data and validation

The [data audit](../results/phase2_data.json) contains 495,141 distinct binary Covertype IDs. A seeded hash assigned 347,233 to training, 73,854 to validation and 74,054 to test before fitting scalers or sampling references. Class 1, Spruce/Fir, is positive. Stratified backgrounds of 250 and 1,000 use training rows only. No IDs or ten-column vectors overlapped the original 50 explanation rows. The notebook independently verifies its selected IDs.

[Held-out metrics](../results/phase2_models.json) use the complete test split. Max Δp is the largest absolute probability discrepancy on the [1,000-row parity sample](../results/phase3_parity.json). Decimal display truncates selected values. Linked logs retain full precision.

| Fit | Inputs | ROC–AUC | Accuracy | F1 (+) | Max Δp |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR | 10 | 0.836966 | 0.766643 | 0.724513 | 2.220446049250313e-16 |
| RF | 10 | 0.875980 | 0.795757 | 0.757172 | 3.3306690738754696e-16 |
| MLP | 10 | 0.854541 | 0.781281 | 0.742081 | 4.440892098500626e-16 |
| LR | 14 | 0.837591 | 0.768398 | 0.727272 | 2.220446049250313e-16 |
| RF | 14 | 0.875404 | 0.794960 | 0.754796 | 2.220446049250313e-16 |
| LR | 30 | 0.838583 | 0.768142 | 0.728150 | 3.3306690738754696e-16 |
| RF | 30 | 0.855403 | 0.773138 | 0.725588 | 3.3306690738754696e-16 |
| LR | 54 | 0.849033 | 0.775839 | 0.733179 | 3.3306690738754696e-16 |
| RF | 54 | 0.857526 | 0.782996 | 0.744815 | 2.220446049250313e-16 |

[Hardware](../results/exp3_host.json) was Ubuntu 24.04.4 LTS, an i5-13420H with 8 physical and 12 logical cores, 16,443,658,240 bytes RAM, Python 3.11.18, Spark 3.5.3 and OpenJDK 17. The configured driver heap is 4g. Master seed 2026 controls the main runs. Separate split, reference, model, coverage, explanation and parity seeds are recorded in the run configurations. See the [protocol](../experiments/PROTOCOL.md) for exact workloads and the [test transcript](../results/phase5_pytest.txt) for the final gate.

## 6. Controlled results

### 6.1 Experiment 1 · Accuracy and width

The first explanation row by source ID, 19120, was held fixed. For each classifier, the [RF](../results/exact_rf_d10.json), [LR](../results/exact_lr_d10.json) and [MLP](../results/exact_mlp_d10.json) caches contain 256,000 evaluations of the 1,024 coalitions on 250 training rows. There is one nested trajectory per model. Absolute errors use the unweighted estimate. H, MP1, MP6, weighted and symmetric columns give mean radii across ten features in probability units. H ÷ sym divides the means. A dash indicates the pilot. MP6 at the pilot is a formula comparison outside its six planned looks.

| Fit | m | MAE | RMSE | Max error | H | MP1 | MP6 | Weighted | Symmetric | H ÷ sym |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF | 100 | 0.004383 | 0.007867 | 0.023503 | 0.346163 | 0.337308 | 0.424567 | — | — | — |
| RF | 250 | 0.003202 | 0.004342 | 0.011127 | 0.218933 | 0.140173 | 0.175631 | 0.110587 | 0.114349 | 1.91 |
| RF | 500 | 0.002270 | 0.003570 | 0.008395 | 0.154809 | 0.072998 | 0.091076 | 0.043842 | 0.045316 | 3.41 |
| RF | 1000 | 0.000894 | 0.001411 | 0.003796 | 0.109466 | 0.038602 | 0.047902 | 0.021562 | 0.022119 | 4.94 |
| RF | 2500 | 0.001012 | 0.001401 | 0.002893 | 0.069232 | 0.017145 | 0.021079 | 0.009842 | 0.010058 | 6.88 |
| RF | 5000 | 0.000833 | 0.001451 | 0.004108 | 0.048954 | 0.009558 | 0.011649 | 0.006018 | 0.006276 | 7.79 |
| RF | 10000 | 0.000465 | 0.000597 | 0.001247 | 0.034616 | 0.005469 | 0.006602 | 0.003988 | 0.004053 | 8.53 |
| LR | 100 | 0.003211 | 0.005632 | 0.016273 | 0.346163 | 0.337569 | 0.424862 | — | — | — |
| LR | 250 | 0.003889 | 0.006081 | 0.013564 | 0.218933 | 0.139456 | 0.174824 | 0.111242 | 0.113382 | 1.93 |
| LR | 500 | 0.002402 | 0.004687 | 0.013080 | 0.154809 | 0.072636 | 0.090669 | 0.044554 | 0.045507 | 3.40 |
| LR | 1000 | 0.001190 | 0.001718 | 0.004123 | 0.109466 | 0.038257 | 0.047514 | 0.022191 | 0.022531 | 4.85 |
| LR | 2500 | 0.001132 | 0.002354 | 0.007221 | 0.069232 | 0.016938 | 0.020845 | 0.010224 | 0.010348 | 6.69 |
| LR | 5000 | 0.000582 | 0.000804 | 0.001639 | 0.048954 | 0.009383 | 0.011452 | 0.006229 | 0.006486 | 7.54 |
| LR | 10000 | 0.000360 | 0.000662 | 0.001825 | 0.034616 | 0.005349 | 0.006466 | 0.004090 | 0.004224 | 8.19 |
| MLP | 100 | 0.006455 | 0.009062 | 0.018739 | 0.346163 | 0.349882 | 0.438727 | — | — | — |
| MLP | 250 | 0.007096 | 0.009388 | 0.020299 | 0.218933 | 0.148030 | 0.184479 | 0.113726 | 0.117280 | 1.86 |
| MLP | 500 | 0.003611 | 0.004975 | 0.011221 | 0.154809 | 0.078401 | 0.097161 | 0.046580 | 0.048486 | 3.19 |
| MLP | 1000 | 0.002465 | 0.003497 | 0.009568 | 0.109466 | 0.042189 | 0.051942 | 0.024033 | 0.024863 | 4.40 |
| MLP | 2500 | 0.001079 | 0.001735 | 0.004598 | 0.069232 | 0.019447 | 0.023671 | 0.012063 | 0.012382 | 5.59 |
| MLP | 5000 | 0.000867 | 0.001502 | 0.003751 | 0.048954 | 0.011155 | 0.013447 | 0.007935 | 0.008226 | 5.95 |
| MLP | 10000 | 0.000554 | 0.000820 | 0.001745 | 0.034616 | 0.006611 | 0.007888 | 0.005578 | 0.005722 | 6.04 |

![Figure 1. Error curves for all three fits and mean RF radii against cumulative samples.](../results/figures/exp1_accuracy.png)

**Figure 1.** Error need not decline at every realization. For example, RF MAE increases from 1,000 to 2,500 before falling again. At 10,000 H exceeded the RF mean symmetric radius by a factor of 8.53. The maximum RF symmetric radius was 0.015981, exceeding the maximum MP6 radius of 0.014645. Averages alone therefore cannot predict when all features will meet a tolerance. The largest [logged additivity discrepancy](../results/exp1_accuracy.csv) was $1.1102230246251565\times10^{-16}$. The [feature records](../results/exp1_features.csv) preserve centres, bets, variances and both radii.

### 6.2 Experiment 2 · Simultaneous coverage

One local Spark session processed five batches of 40 independent seeds. A worker ran a complete RF trial using the Backend B sampling kernel against the fixed Experiment 1 truth. Only [trial outcomes](../results/exp2_trials.csv) returned. Each seed supplied common draws to all methods, so rows of the following [summary](../results/exp2_coverage.csv) are paired comparisons. The 95% Wilson limits describe variation over seeds for each event. Fixed looks use 2,000 units. The two adaptive rules use $\tau=0.02$.

| Method | Hits of 200 | Coverage | 95% Wilson limits | Mean m |
| --- | ---: | ---: | ---: | ---: |
| Wald · fixed | 129 | 0.645 | 0.5765 – 0.7080 | 2000 |
| Wald · every look | 2 | 0.01 | 0.0027 – 0.0357 | 2000 |
| Bonferroni Wald · fixed | 195 | 0.975 | 0.9428 – 0.9892 | 2000 |
| Bonferroni Wald · every look | 100 | 0.5 | 0.4313 – 0.5686 | 2000 |
| Elevation · fixed | 189 | 0.945 | 0.9042 – 0.9690 | 2000 |
| Elevation · every look | 139 | 0.695 | 0.6280 – 0.7546 | 2000 |
| Hoeffding · fixed | 200 | 1.0 | 0.9811 – 1.0000 | 2000 |
| MP1 · fixed | 200 | 1.0 | 0.9811 – 1.0000 | 2000 |
| Block · fixed | 200 | 1.0 | 0.9811 – 1.0000 | 2000 |
| Block · sign or precision | 200 | 1.0 | 0.9811 – 1.0000 | 1995 |
| Block · precision | 200 | 1.0 | 0.9811 – 1.0000 | 8120 |

![Figure 2. Wilson intervals for ten-feature coverage and the effects of repeated Wald looks.](../results/figures/exp2_coverage.png)

**Figure 2.** The left panel magnifies the upper end of the probability scale. The dashed line marks 95%. Block rows are endpoint audits. Every-look Wald coverage requires containment at every integer from 100 to 2,000. It is a pathwise event and does not prescribe a practicable stopping rule that knows the truth.

**Multiplicity.** At the fixed look, elevation alone covered 189 times. Requiring ten unadjusted intervals simultaneously reduced the count to 129. Feature-wise Bonferroni increased it to 195. The features share draws, so multiplying ten nominal coverage probabilities would assume unjustified independence.

**Peeking.** For elevation alone the count fell from 189 to 139. Even after accounting for ten features, coverage fell from 195 to 100 when all looks were required. Unadjusted joint Wald coverage survived every look in only two paths. Thus multiplicity explains part of the loss, and repeated inspection introduces another failure. All 200 stopped Block intervals covered. A perfect observed count is compatible with conservatism and cannot prove a universal guarantee. Section 3.3 establishes time-uniform validity.

### 6.3 Experiment 3 · Parallel scaling and crossover

The RF workload used 20 plots, 5,000 permutations, ten inputs and the same 250-row reference. Each master received an untimed warm-up. Timings include the explanation action, broadcasts, reduction and counter retrieval. They exclude JVM startup and extraction. For each master and path use $S_P=T_1/T_P$ and $E_P=S_P/P$. Times are seconds. SQL read/write and serialized summary payload are bytes. See [all timings, cross-master ratios and evaluation counts](../results/exp3_parallel.csv).

| Threads | P | A s | A S | A E | B s | B S | B E | SQL A read | SQL A write | B payload |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 3.959 | 1.000 | 1.000 | 3.543 | 1.000 | 1.000 | 0 | 0 | 3583 |
| 1 | 2 | 4.659 | 0.849 | 0.424 | 3.656 | 0.969 | 0.484 | 16532316 | 16532316 | 7166 |
| 1 | 4 | 4.555 | 0.869 | 0.217 | 3.962 | 0.894 | 0.223 | 16532343 | 16532343 | 14332 |
| 1 | 8 | 4.713 | 0.839 | 0.104 | 4.812 | 0.736 | 0.092 | 16528162 | 16528162 | 35830 |
| 1 | 16 | 5.354 | 0.739 | 0.046 | 6.127 | 0.578 | 0.036 | 16529979 | 16529979 | 71660 |
| 1 | 32 | 6.647 | 0.595 | 0.018 | 8.785 | 0.403 | 0.012 | 16533475 | 16533475 | 132539 |
| 2 | 1 | 3.709 | 1.000 | 1.000 | 3.499 | 1.000 | 1.000 | 0 | 0 | 3583 |
| 2 | 2 | 2.339 | 1.585 | 0.792 | 1.873 | 1.867 | 0.933 | 16546344 | 16546344 | 7166 |
| 2 | 4 | 2.397 | 1.547 | 0.386 | 1.987 | 1.760 | 0.440 | 16557434 | 16557434 | 14332 |
| 2 | 8 | 2.860 | 1.296 | 0.162 | 2.390 | 1.463 | 0.182 | 16553304 | 16553304 | 35830 |
| 2 | 16 | 3.000 | 1.235 | 0.077 | 3.055 | 1.145 | 0.071 | 16555153 | 16555153 | 71660 |
| 2 | 32 | 3.577 | 1.036 | 0.032 | 4.367 | 0.801 | 0.025 | 16558585 | 16558585 | 132539 |
| 4 | 1 | 3.766 | 1.000 | 1.000 | 3.492 | 1.000 | 1.000 | 0 | 0 | 3583 |
| 4 | 2 | 2.409 | 1.562 | 0.781 | 1.859 | 1.877 | 0.938 | 16568610 | 16568610 | 7166 |
| 4 | 4 | 1.638 | 2.297 | 0.574 | 1.025 | 3.406 | 0.851 | 16579789 | 16579789 | 14332 |
| 4 | 8 | 1.654 | 2.276 | 0.284 | 1.296 | 2.694 | 0.336 | 16575561 | 16575561 | 35830 |
| 4 | 16 | 1.817 | 2.071 | 0.129 | 1.626 | 2.146 | 0.134 | 16577479 | 16577479 | 71660 |
| 4 | 32 | 2.139 | 1.760 | 0.055 | 2.305 | 1.514 | 0.047 | 16591930 | 16591930 | 132539 |
| 8 | 1 | 3.963 | 1.000 | 1.000 | 3.505 | 1.000 | 1.000 | 0 | 0 | 3583 |
| 8 | 2 | 2.650 | 1.495 | 0.747 | 1.860 | 1.884 | 0.942 | 16613157 | 16613157 | 7166 |
| 8 | 4 | 1.630 | 2.431 | 0.607 | 1.031 | 3.398 | 0.849 | 16613088 | 16613088 | 14332 |
| 8 | 8 | 1.352 | 2.930 | 0.366 | 1.020 | 3.436 | 0.429 | 16609023 | 16609023 | 35830 |
| 8 | 16 | 1.431 | 2.769 | 0.173 | 1.226 | 2.857 | 0.178 | 16610821 | 16610821 | 71660 |
| 8 | 32 | 1.787 | 2.217 | 0.069 | 1.753 | 1.999 | 0.062 | 16614278 | 16614278 | 132539 |

![Figure 3. Partition speedups on one, two, four and eight local threads.](../results/figures/exp3_speedup.png)

**Figure 3.** The best four-thread B observation at four partitions was 1.0251 s. Eight threads and eight partitions took 1.0201 s. The i5-13420H combines four performance cores with simultaneous multithreading and four efficiency cores. Its twelve logical CPUs have unequal capacity. Contention, launch overhead and memory bandwidth are plausible explanations for the plateau. There was no affinity pinning or counter experiment to identify a hardware cause. More tasks also cost time on a single worker.

The crossover comparison uses local eight-thread Spark with eight partitions and a single-threaded NumPy path. Calls count actual scored rows, including shared background evaluations.

| K | m | Sequential s | A s | B s | Calls A | Calls B and sequential |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 200 | 0.0413 | 0.3761 | 0.3941 | 2200 | 2200 |
| 5 | 500 | 0.1483 | 0.5302 | 0.4299 | 27500 | 25500 |
| 20 | 5000 | 3.4396 | 1.3528 | 1.0201 | 1100000 | 1005000 |

![Figure 4. Crossover at three workload sizes and communication measurements for the largest workload.](../results/figures/exp3_crossover.png)

**Figure 4.** At five plots and 500 units the sequential path still won. At 20 and 5,000 both Spark paths won. These cells bracket a crossover along the measured workloads. They do not identify an exact threshold because both dimensions changed. A and B match permutation counts, while B saves repeated background evaluations.

At eight partitions under eight threads A recorded 16,609,023 SQL bytes in each direction. B recorded zero SQL exchange, 28,276 RDD shuffle bytes in each direction and 35,830 logical pickle bytes across reduction edges. The hypothetical raw marginal array would occupy 8,000,000 bytes. These counters are separate views and must not be added together. At one partition the SQL exchange was avoidable, as shown explicitly in the figure.

### 6.4 Experiment 4 · Retirement and matched evaluations

The 50 held-out plots use batch scope throughout. The [theoretical Hoeffding budgets](../results/exp4_hoeffding.csv) from $\lceil 2\log(2Kq/\delta)/\tau^2\rceil$ are 22,008, 49,518 and 198,070 per plot at 0.03, 0.02 and 0.01 respectively. These are analytic sample counts, with no timing extrapolation.

The table gives independent units, actual scored inputs, number of plots meeting the rule, percentage of features with certified direction, seconds and savings relative to the same sampler's measured full schedule. **Prec** requires strict precision. **Sign** allows sign or precision. The paired sampler traverses two permutations per unit. Its full run used 15,216,000 scores versus 8,016,000 standard. Compare the two samplers directly only in the equal-cost table below.

| Sampler | τ | Rule | Mean m | Median m | Evaluations | Met | Signs % | s | Saved calls % | Saved time % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 0.03 | MP6 | 8000 | 8000 | 4008000 | 50 | 53.2 | 4.4408 | 50.00 | 37.60 |
| Standard | 0.03 | Prec | 6880 | 8000 | 3448000 | 50 | 63.8 | 4.2011 | 56.98 | 40.97 |
| Standard | 0.03 | Sign | 2000 | 2000 | 1002000 | 50 | 43.4 | 2.2024 | 87.50 | 69.05 |
| Standard | 0.02 | MP6 | 15840 | 16000 | 7936000 | 50 | 63.2 | 7.1217 | 0.99 | -0.05 |
| Standard | 0.02 | Prec | 16000 | 16000 | 8016000 | 50 | 76.4 | 7.3221 | 0.00 | -2.87 |
| Standard | 0.02 | Sign | 2000 | 2000 | 1002000 | 50 | 43.4 | 2.1351 | 87.50 | 70.00 |
| Standard | 0.01 | MP6 | 16000 | 16000 | 8016000 | 0 | 63.2 | 7.1765 | 0.00 | -0.82 |
| Standard | 0.01 | Prec | 16000 | 16000 | 8016000 | 0 | 76.4 | 7.3819 | 0.00 | -3.71 |
| Standard | 0.01 | Sign | 4080 | 4000 | 2048000 | 50 | 55.8 | 3.5436 | 74.45 | 50.21 |
| Pairs | 0.03 | MP6 | 8000 | 8000 | 7608000 | 50 | 54.0 | 6.2226 | 50.00 | 41.90 |
| Pairs | 0.03 | Prec | 6240 | 8000 | 5936000 | 50 | 63.8 | 5.3963 | 60.98 | 49.61 |
| Pairs | 0.03 | Sign | 1980 | 2000 | 1883000 | 50 | 43.8 | 2.5389 | 87.62 | 76.29 |
| Pairs | 0.02 | MP6 | 15520 | 16000 | 14760000 | 50 | 64.2 | 10.3732 | 2.99 | 3.15 |
| Pairs | 0.02 | Prec | 15200 | 16000 | 14456000 | 50 | 76.6 | 10.2535 | 4.99 | 4.27 |
| Pairs | 0.02 | Sign | 2000 | 2000 | 1902000 | 50 | 43.8 | 2.4332 | 87.50 | 77.28 |
| Pairs | 0.01 | MP6 | 16000 | 16000 | 15216000 | 0 | 64.6 | 10.6094 | 0.00 | 0.94 |
| Pairs | 0.01 | Prec | 16000 | 16000 | 15216000 | 0 | 77.6 | 10.5810 | 0.00 | 1.21 |
| Pairs | 0.01 | Sign | 4000 | 4000 | 3804000 | 50 | 57.0 | 3.9197 | 75.00 | 63.40 |

![Figure 5. Histograms of independent units at retirement or budget exhaustion.](../results/figures/exp4_stopping.png)

**Figure 5.** At 0.03 the standard precision controller retired 14 plots at 4,000 and 36 at 8,000. At 0.02 all 50 needed 16,000 for precision. Sign-or-precision stopped every plot at 2,000, saving 87.5% of evaluations, but only 43.4% of features then had certified direction. A narrow interval containing zero can satisfy the remaining features. At 0.01 both MP6 and strict Block exhausted the budget on every plot with zero successes. Under the alternative rule, 49 reached the target at 4,000 and one at 8,000. Negative measured time savings reflect timing variation and overhead. The [summary](../results/exp4_adaptive.csv), [900 instance receipts](../results/exp4_instances.csv) and [stage logs](../results/exp4_stages.csv) distinguish actual retirement from censoring.

**Matched costs.** With 50 active rows each standard draw costs $1+50(10)=501$ scores. A pair costs $1+50(19)=951$. The [equal-budget run](../results/exp4_matched.csv) uses common multiples, keeps all plots active, and compares mean symmetric radii and counts passing strict precision at 0.02 at that look.

| Evaluations | Standard units | Pair units | Standard radius | Pair radius | Standard met | Paired met |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 317634 | 634 | 334 | 0.054019 | 0.118080 | 0 | 0 |
| 635268 | 1268 | 668 | 0.026679 | 0.050442 | 0 | 0 |
| 1270536 | 2536 | 1336 | 0.014498 | 0.024834 | 0 | 0 |
| 2541072 | 5072 | 2672 | 0.008381 | 0.013376 | 0 | 0 |
| 5082144 | 10144 | 5344 | 0.005283 | 0.007766 | 12 | 0 |
| 7940850 | 15850 | 8350 | 0.004008 | 0.005505 | 50 | 8 |

![Figure 6. Evaluation savings within the standard sampler and symmetric radii at equal score budgets.](../results/figures/exp4_savings.png)

**Figure 6.** The paired mean radius was wider at all six costs. If the forward and reverse contributions have variance $\sigma^2$ and correlation $\rho$, their average has variance $\sigma^2(1+\rho)/2$. Sharing a background can preserve positive covariance. At fixed cost the number of independent units falls by the ratio $501/951$. For capped bets $W=c(m-m_0)$, so the range component $2L/W$ scales as $L/(m-m_0)$. Halving post-pilot units doubles this component. With 15,850 versus 8,350 units at the last budget, the pilot further accentuates the effective count difference. With uncapped bets the exact expression remains $2L/W$. The empirical penalty and centre correction also vary. The logs establish the total width disadvantage here, without identifying covariance as its sole cause.

### 6.5 Experiment 5 · Training size, representation and memory

We trained fresh scaling-only RF models. All sizes include the 1,000 training references and exclude the 50 explanation IDs. The first three sizes are nested within the Phase 2 training set. **The 495,000-row fit reserves a separate 141-row holdout from the 495,141 binary rows.** It reuses some original validation and test observations. It contributes no predictive scores or case-study explanations.

Each workload explains five plots with 500 units. Training uses a materialized Spark frame. Times separate fitting, extraction and explanation under four and eight partitions. Total includes the three components at eight partitions. The 54-column fit is shared with the grouped game. Peak RSS sums Python driver and JVM resident bytes at the same sampled instant. The [raw table](../results/exp5_scalability.csv) retains both partition counts and components.

| Training rows | Players | Fit s | Extract s | P4 SHAP s | P8 SHAP s | P8 total s | P8 peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50000 | 10 raw | 3.7202 | 1.1231 | 0.6216 | 0.5024 | 5.3458 | 1.3961 |
| 50000 | 14 raw | 1.7744 | 1.0463 | 0.2000 | 0.4836 | 3.3044 | 1.4264 |
| 50000 | 30 raw | 1.5592 | 0.6599 | 0.3117 | 0.5595 | 2.7786 | 1.6080 |
| 50000 | 54 raw | 1.6395 | 0.4850 | 0.3177 | 0.6240 | 2.7486 | 2.1215 |
| 50000 | 12 grouped | 1.6395 | 0.4850 | 0.1183 | 0.3999 | 2.5245 | 2.1215 |
| 100000 | 10 raw | 1.9277 | 1.0302 | 0.1214 | 0.4082 | 3.3662 | 2.3185 |
| 100000 | 14 raw | 1.5528 | 0.7582 | 0.1242 | 0.4167 | 2.7277 | 1.7779 |
| 100000 | 30 raw | 1.6126 | 0.5101 | 0.1866 | 0.5228 | 2.6456 | 2.6884 |
| 100000 | 54 raw | 1.4990 | 0.4850 | 0.2877 | 0.5636 | 2.5477 | 2.7145 |
| 100000 | 12 grouped | 1.4990 | 0.4850 | 0.1216 | 0.4255 | 2.4096 | 2.7170 |
| 250000 | 10 raw | 2.5619 | 0.8787 | 0.1339 | 0.4949 | 3.9356 | 2.7776 |
| 250000 | 14 raw | 2.3496 | 0.8509 | 0.2032 | 0.4337 | 3.6342 | 2.9958 |
| 250000 | 30 raw | 2.3318 | 0.5497 | 0.2618 | 0.4826 | 3.3642 | 2.3322 |
| 250000 | 54 raw | 2.2246 | 0.4092 | 0.2534 | 0.5878 | 3.2217 | 2.5196 |
| 250000 | 12 grouped | 2.2246 | 0.4092 | 0.1436 | 0.4373 | 3.0711 | 2.5196 |
| 495000 | 10 raw | 3.9362 | 0.8261 | 0.1290 | 0.4448 | 5.2072 | 3.4764 |
| 495000 | 14 raw | 3.5350 | 0.7657 | 0.1257 | 0.4155 | 4.7163 | 3.0621 |
| 495000 | 30 raw | 3.5019 | 0.5629 | 0.2350 | 0.4960 | 4.5610 | 3.5666 |
| 495000 | 54 raw | 3.5581 | 0.4250 | 0.2657 | 0.5635 | 4.5467 | 3.5925 |
| 495000 | 12 grouped | 3.5581 | 0.4250 | 0.1224 | 0.4379 | 4.4211 | 3.5925 |

![Figure 7. RF fitting, fixed-workload Backend B time and peak driver RSS at eight partitions.](../results/figures/exp5_scalability.png)

**Figure 7.** All [20 configurations completed](../results/exp5_completion.json) without driver OOM. Peak sampled combined RSS was 3,857,453,056 bytes. Polling every 20 ms can miss brief spikes. Worker processes are excluded, and the JVM retains memory between cells. The first 50,000-row fit includes initialization effects. Fixed-reference explanation does not scan the entire training data, which helps explain why SHAP time varied less than fit time. These observations do not establish linear wall-time scaling.

In a separate control the same eight logical streams were assigned to four physical partitions. The maximum discrepancy across means, centred sums of squares and baselines was $1.4210854715202004\times10^{-14}$. Fresh-stream differences stayed within four estimated combined standard errors across the logged cells. Only the matched-stream control isolates reduction order.

## 7. Held-out ecological audit

The [executed notebook](../notebooks/covertype_case_study.ipynb) loads only the original Phase 2 models. The [run manifest](../results/case_study/run.json) records pipeline UIDs and all reference IDs. The 54-column RF score range on the held-out test set was 0.12526605714472555 to 0.8908481831539886. The outer targets 0.95 and 0.06 were unattainable. Ordering by distance to target and then source ID returned the nearest available plots. The MLP explains the same borderline row using ten terrain inputs. Each family has its own 95% guarantee.

| Model | Plot | Source ID | Score | Sampled base | Stage | m | Max sym | Positive | Negative | Ambiguous |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF | A | 557959 | 0.89084818 | 0.43536957 | 3 | 2000 | 0.018525 | 6 | 0 | 6 |
| RF | B | 516093 | 0.50999828 | 0.43805168 | 4 | 4000 | 0.015882 | 2 | 2 | 8 |
| RF | C | 18556 | 0.12526605 | 0.43805168 | 4 | 4000 | 0.015982 | 1 | 4 | 7 |
| MLP | B | 516093 | 0.74251195 | 0.43091527 | 6 | 16000 | 0.017834 | 6 | 2 | 2 |

**A · High predicted Spruce/Fir.** Row 557959 is at 3,295 m and its observed cover is Spruce/Fir. Soil type and elevation both contributed positively. Their overlapping intervals caution against treating their point ranking as certified. [RF A waterfall](../results/case_study/RF_A.png)

**B · Transition zone.** Row 516093 is at 3,100 m. Its RF probability of 0.50999828 lies just above the default decision boundary, while the observed label is Lodgepole Pine. Elevation contributes +0.115622 in the RF game, offset in part by soil type and road distance. The MLP gives 0.74251195. Its prominent elevation effect has the same direction but the game and predictor differ. Both models can have accurate attribution estimates and still miss the measured class. [RF B waterfall](../results/case_study/RF_B.png) · [Neural network waterfall](../results/case_study/MLP_B.png)

**C · High predicted Lodgepole Pine.** Row 18556 is at 2,684 m. Elevation and soil type both lower the model's Spruce/Fir score. The observed class is Lodgepole Pine. [RF C waterfall](../results/case_study/RF_C.png)

All four [stopping records](../results/case_study/allocation.csv) met precision 0.02. Their [feature receipts](../results/case_study/receipts.csv) include the weighted centre, both native limits and the symmetric radius. See the [terrain inventory](../results/case_study/archetypes.csv) for aspect, slope, distances, hillshade and category indices.

**Pilot stability.** The original pilots retained all three ordered triples. Horizontal distance to hydrology on B and noon hillshade on C changed point-estimate signs. Both final directions remained ambiguous. In [20 additional pilots per plot](../results/case_study/pilot_repeats.csv), the ordered top three differed from the stopped estimate 9, 1 and 8 times on A, B and C. Membership changed 5, 1 and 8 times. For example, at seed 2027 the pilot on A selected elevation, soil type and wilderness. The stopped ordering was soil type, elevation and distance to fire points. The stopped ranking is itself an estimate. [Original ranks](../results/case_study/ranks.csv) · [Pilot comparison](../results/case_study/pilot.png)

**Why groups matter.** On the same three rows at 500 draws each, [replayed input states](../results/case_study/grouping.csv) counted 11,734 raw inputs with no soil and 13,217 with multiple soils. Wilderness violations were 9,850 and 8,643 respectively. All four counts were zero with intact groups. The evaluation ratio was $81{,}500/18{,}500=4.4054\ldots$ because the background score is shared. This is a ratio of evaluations. It does not measure time saved. Grouping preserves category membership within each block while changing the Shapley game. It does not eliminate all ecological extrapolation.

## 8. Limitations and conclusions

The evidence is strongest for numerical agreement, bounded communication of summaries and conditional precision control. The local timings are single observations, without repeated-run uncertainty estimates, a cluster network, CPU affinity or a spatially independent test region. The labels came from a seeded row split. Calibration and field generalization were not tested. The forest used continuous numeric splits. A new pipeline requires either native DataFrame scoring or a separately validated adapter. The guarantee assumes bounded probabilities, a fixed game and fresh units. An arbitrarily unbounded regressor would require a different argument.

TreeSHAP [2] has a structural speed advantage for supported pure tree ensembles and can compute exact values efficiently for compatible games. We did not time a TreeSHAP implementation, and make no speed comparison to it. The practical reason for the permutation path is a common estimator for trees, logistic regression and a neural network. On these data a looser stopping objective often saved more than changing bounds alone. The scientific decision is whether a reliable direction answers the question or a narrow magnitude interval is essential.

## 9. Supervisor and viva defense

1. **What is the contribution?** A precommitted block bet turns the same Chan summaries used for parallel means into an exact predictable variance penalty. Its confidence sequence survives adaptive retirement.
2. **What quantity does 95% refer to?** It refers to joint Monte Carlo coverage of the fixed empirical-reference attributions for the declared family. Plot B illustrates the distinction.
3. **Why not shuffle every path?** At eight threads and eight partitions the B summaries occupied 35,830 logical bytes against 8,000,000 hypothetical marginal bytes. The full raw paths contain no additional information needed for this bound.
4. **Why retain two centres?** Weighted bets determine the confidence limits. The unweighted mean telescopes to the score minus the sampled baseline. The absolute centre difference pays for reporting a symmetric radius there.
5. **Why is the pilot free of evidence?** A zero bet makes its factor exactly one. Its observations initialize the next prediction and enter the point estimate without being used to choose a bet on themselves.
6. **Do equal permutations invalidate independence?** No. Independent draws can collide. T3 checks seeded states and equal-pair frequency against the uniform permutation law. That diagnostic cannot establish PRNG independence by itself.
7. **What did Wald teach us?** Adjusting ten features improved fixed coverage from 129 to 195 hits. Repeated looks still reduced the adjusted count to 100. Multiplicity and time are separate issues.
8. **Why did eight threads yield little over four?** The best B observations differed little on a hybrid processor. Work scheduling and shared resources can limit scaling. The measurements cannot attribute the gap to a particular core type.
9. **Did strict precision always work?** No. At 0.01 every strict RF run reached the cap without certification. A budget exhaustion flag must accompany that result.
10. **Why did reversals disappoint?** A pair costs 951 scores per 50-plot unit against 501. Fewer independent units increase the range penalty. The observed variance benefit did not compensate in mean width.
11. **Why group the indicator columns?** Partial substitutions created missing and multiple soil states. Intact groups eliminated those states and reduced evaluations by a factor above four. They define a different game.
12. **Could the scaling fit leak into the case study?** The largest timing fit uses a separate holdout and never supplies predictions to the notebook. The notebook reads Phase 2 pipeline paths and validates the background against the original training IDs.

## Appendix A. Journal survey, 2020–2026

The supplied [literature survey](../docs_input/Partition_Parallel_SHAP_Literature_Survey-v2.docx) identifies the following 20 journal papers as verified. The matrix retains its thematic order, methodologies, gaps and reported findings. Results in this literature matrix are statements from that survey, separate from our run measurements. Reference numbers follow the survey's order of first citation. The [proposal](../docs_input/PP_EB_SHAP_Project_Proposal_and_Case_Study_Plan.docx) supplies the study design. The implemented protocol supersedes its preliminary trial counts and stopping method.

| S.No. | Title [Ref.] | Year | Methodology | Research Gap | Results Obtained |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Theme 1: SHAP Foundations, Tractability, and Taxonomies** |  |  |  |  |  |
| 1 | Explainable Artificial Intelligence (XAI): What we know and what is left to attain Trustworthy Artificial Intelligence [1] | 2023 | Four-axis XAI taxonomy (data, model, post-hoc, evaluation). | Survey only; notes open scalability and reliability gaps. | Mapped XAI capabilities and barriers to trustworthy AI. |
| 2 | From local explanations to global understanding with explainable AI for trees [2] | 2020 | Exact polynomial TreeSHAP (O(TLD²)) and tree interactions. | Restricted to tree models; not distributed on Spark. | Enabled exact clinical tree explanations over heuristics. |
| 3 | Algorithms to estimate Shapley value feature attributions [3] | 2023 | Unified taxonomy by feature-removal rule and solver. | No distributed Spark engine or finite-sample bounds. | Clarified bias–variance–runtime trade-offs across SHAP. |
| 4 | On the tractability of SHAP explanations [4] | 2022 | Formal complexity analysis of exact SHAP across distributions. | Theoretical only; no scalable approximation algorithm. | Proved exact SHAP is #P-hard over empirical data. |
| 5 | The Shapley value contribution to explainable artificial intelligence: A comprehensive survey [5] | 2026 | Game-theoretic survey of Kernel, Sampling, and FastSHAP. | Survey only; lacks Spark architecture and error bounds. | Highlighted perturbation instability and model trade-offs. |
| 6 | Feature importance: A closer look at Shapley values and LOCO [9] | 2024 | Statistical comparison of Shapley values vs. LOCO. | Global statistical critique; not distributed local SHAP. | Showed correlation adjustments introduce distinct biases. |
| **Theme 2: Approximate, Variance-Reduced, and Cost-Effective Shapley Estimation** |  |  |  |  |  |
| 7 | Explaining individual predictions when features are dependent: More accurate approximations to Shapley values [10] | 2021 | Conditional KernelSHAP (empirical, Gaussian, copula). | High per-coalition cost; single-node; no finite-sample CIs. | Lower error than independence KernelSHAP on correlated data. |
| 8 | Variance reduced Shapley value estimation for trustworthy data valuation [11] | 2023 | Stratified Monte Carlo VRDS with optimal allocation. | Single-node data valuation; no Spark or EB stopping. | Achieved 3×–10× variance reduction over standard MC. |
| 9 | ShapG: New feature importance method based on the Shapley value [12] | 2025 | ShapG: correlation-graph local neighborhood search. | Graph-threshold approximation bias; no finite-sample CIs. | Major speedup over exact Shapley with strong utility. |
| 10 | LightningSHAP: A cost-effective approach to local Shapley values estimation [13] | 2026 | LightningSHAP: cost-effective local Shapley estimator. | Single-node method; no Spark or simultaneous bounds. | Reduced model evaluations while preserving fidelity. |
| 11 | Approximating Shapley interactions with marginal contributions [14] | 2026 | Fine-grained marginal-contribution interaction sampler. | Single-node formulation; no cluster aggregation. | Lower variance than discrete-derivative baselines. |
| **Theme 3: Parallel, Distributed, and Apache Spark Scalable Analytics** |  |  |  |  |  |
| 12 | A systematic review of explainable machine learning models for distributed big data systems [6] | 2026 | PRISMA review of distributed big-data XAI (incl. Spark). | Survey only; calls for verified scalable, reliable XAI. | Found high SHAP latency and unvalidated cluster scaling. |
| 13 | GPUTreeShap: Massively parallel exact calculation of SHAP scores for tree ensembles [15] | 2022 | GPUTreeShap: bin-packed CUDA warp TreeSHAP. | Tree-only; requires costly GPUs rather than CPU Spark. | Up to 19× (SHAP) and 340× (interactions) on V100. |
| 14 | Scalable unsupervised labeling with SHAP feature selection for fraud detection in imbalanced data [16] | 2025 | Unsupervised SHAP feature selection for imbalanced fraud. | Uses SHAP as filter; not partition-parallel local SHAP. | Higher true positives and lower complexity on big data. |
| 15 | MiCS-P: Parallel mutual-information computation of big categorical data on Spark [17] | 2022 | MiCS-P: column-wise two-phase virtual partitioning on Spark. | Mutual information only; no SHAP or statistical bounds. | Mitigated hash-partition skew and OOM failures in Spark. |
| 16 | MapReduce accelerated attribute reduction based on neighborhood entropy with Apache Spark [18] | 2023 | Horizontal-partitioned neighborhood entropy on Spark. | Rough-set reduction only; not local Shapley attribution. | Verified strong parallel speedup on large UCI datasets. |
| **Theme 4: Statistical Uncertainty Quantification and Non-Asymptotic Error Bounds** |  |  |  |  |  |
| 17 | Time-uniform, nonparametric, nonasymptotic confidence sequences [7] | 2021 | Supermartingale time-uniform empirical-Bernstein sequences. | General statistics; not integrated into distributed SHAP. | Proved variance-adaptive bounds valid at any stopping time. |
| 18 | Estimating means of bounded random variables by betting [8] | 2024 | Betting-based martingale CIs for bounded random means. | General theory; not adapted to Spark Shapley reduction. | Much tighter finite-sample CIs than Hoeffding under low variance. |
| 19 | Uncertainty explanation of artificial intelligence models by SHAP [19] | 2026 | Perturbation SHAP applied to model predictive uncertainty. | Explains model uncertainty; does not bound SHAP error. | Showed rare training features elevate model uncertainty. |
| 20 | Efficient neural network-based estimation of interval Shapley values [20] | 2024 | Neural surrogate architectures for Interval Shapley Values. | Surrogate training bias; not distribution-free MC bounds. | Outperformed interval baselines on ten datasets. |

### Journal references in original numbering

The DOI strings below are transcribed from the survey. **Before submission, a human reviewer should verify the flagged 2025–2026 records against publisher metadata**, including online and issue dates, pagination and identifiers. No independent verification of the complete journal list is claimed here.

[1] S. Ali, T. Abuhmed, S. El-Sappagh, K. Muhammad, J. M. Alonso-Moral, R. Confalonieri, R. Guidotti, J. Del Ser, N. Díaz-Rodríguez, and F. Herrera, “Explainable Artificial Intelligence (XAI): What we know and what is left to attain Trustworthy Artificial Intelligence,” Information Fusion, vol. 99, Art. no. 101805, 2023, doi: <https://doi.org/10.1016/j.inffus.2023.101805>.

[2] S. M. Lundberg, G. Erion, H. Chen, A. DeGrave, J. M. Prutkin, B. Nair, R. Katz, J. Himmelfarb, N. Bansal, and S.-I. Lee, “From local explanations to global understanding with explainable AI for trees,” Nature Machine Intelligence, vol. 2, no. 1, pp. 56–67, 2020, doi: <https://doi.org/10.1038/s42256-019-0138-9>.

[3] H. Chen, I. C. Covert, S. M. Lundberg, and S.-I. Lee, “Algorithms to estimate Shapley value feature attributions,” Nature Machine Intelligence, vol. 5, no. 6, pp. 590–601, 2023, doi: <https://doi.org/10.1038/s42256-023-00657-x>.

[4] G. Van den Broeck, A. Lykov, M. Schleich, and D. Suciu, “On the tractability of SHAP explanations,” Journal of Artificial Intelligence Research, vol. 74, pp. 851–886, 2022, doi: <https://doi.org/10.1613/jair.1.13283>.

[5] C. Zhao, J. Liu, and E. Parilina, “The Shapley value contribution to explainable artificial intelligence: A comprehensive survey,” Dynamic Games and Applications, vol. 16, no. 3, pp. 1013–1050, 2026, doi: <https://doi.org/10.1007/s13235-025-00670-2>. **Human DOI check required.**

[6] S. Zehra, M. U. Farooq, M. Latif, and S. M. Khan, “A systematic review of explainable machine learning models for distributed big data systems,” Big Data and Cognitive Computing, vol. 10, no. 11, Art. no. 389, 2026, doi: <https://doi.org/10.3390/bdcc10110389>. **Human DOI check required.**

[7] S. R. Howard, A. Ramdas, J. McAuliffe, and J. Sekhon, “Time-uniform, nonparametric, nonasymptotic confidence sequences,” The Annals of Statistics, vol. 49, no. 2, pp. 1055–1080, 2021, doi: <https://doi.org/10.1214/20-AOS1991>.

[8] I. Waudby-Smith and A. Ramdas, “Estimating means of bounded random variables by betting,” Journal of the Royal Statistical Society Series B: Statistical Methodology, vol. 86, no. 1, pp. 1–27, 2024, doi: <https://doi.org/10.1093/jrsssb/qkad009>.

[9] I. Verdinelli and L. Wasserman, “Feature importance: A closer look at Shapley values and LOCO,” Statistical Science, vol. 39, no. 4, pp. 623–636, 2024, doi: <https://doi.org/10.1214/24-STS937>.

[10] K. Aas, M. Jullum, and A. Løland, “Explaining individual predictions when features are dependent: More accurate approximations to Shapley values,” Artificial Intelligence, vol. 298, Art. no. 103502, 2021, doi: <https://doi.org/10.1016/j.artint.2021.103502>.

[11] M. Wu, R. Jia, C. Lin, W. Huang, and X. Chang, “Variance reduced Shapley value estimation for trustworthy data valuation,” Computers & Operations Research, vol. 159, Art. no. 106305, 2023, doi: <https://doi.org/10.1016/j.cor.2023.106305>.

[12] C. Zhao, J. Liu, and E. Parilina, “ShapG: New feature importance method based on the Shapley value,” Engineering Applications of Artificial Intelligence, vol. 148, Art. no. 110409, 2025, doi: <https://doi.org/10.1016/j.engappai.2025.110409>. **Human DOI check required.**

[13] D. Napolitano and L. Cagliero, “LightningSHAP: A cost-effective approach to local Shapley values estimation,” IEEE Transactions on Artificial Intelligence, vol. 7, no. 7, pp. 3787–3797, 2026, doi: <https://doi.org/10.1109/TAI.2025.3645716>. **Human DOI check required.**

[14] P. Kolpaczki, F. Edelmann, M. Muschalik, and E. Hüllermeier, “Approximating Shapley interactions with marginal contributions,” Machine Learning, vol. 115, no. 6, Art. no. 129, 2026, doi: <https://doi.org/10.1007/s10994-026-07062-6>. **Human DOI check required.**

[15] R. Mitchell, E. Frank, and G. Holmes, “GPUTreeShap: Massively parallel exact calculation of SHAP scores for tree ensembles,” PeerJ Computer Science, vol. 8, Art. no. e880, 2022, doi: <https://doi.org/10.7717/peerj-cs.880>.

[16] M. A. Walauskis and T. M. Khoshgoftaar, “Scalable unsupervised labeling with SHAP feature selection for fraud detection in imbalanced data,” Journal of Big Data, vol. 12, no. 1, Art. no. 236, 2025, doi: <https://doi.org/10.1186/s40537-025-01248-w>. **Human DOI check required.**

[17] J. Li, C. Zhang, J. Zhang, X. Qin, and L. Hu, “MiCS-P: Parallel mutual-information computation of big categorical data on Spark,” Journal of Parallel and Distributed Computing, vol. 161, pp. 118–129, 2022, doi: <https://doi.org/10.1016/j.jpdc.2021.12.002>.

[18] C. Luo, Q. Cao, T. Li, H. Chen, and S. Wang, “MapReduce accelerated attribute reduction based on neighborhood entropy with Apache Spark,” Expert Systems with Applications, vol. 211, Art. no. 118554, 2023, doi: <https://doi.org/10.1016/j.eswa.2022.118554>.

[19] X. Cheng, T. Wang, D. Zhu, and J. Ma, “Uncertainty explanation of artificial intelligence models by SHAP,” Knowledge-Based Systems, vol. 337, Art. no. 115437, 2026, doi: <https://doi.org/10.1016/j.knosys.2026.115437>. **Human DOI check required.**

[20] D. Napolitano, L. Vaiani, and L. Cagliero, “Efficient neural network-based estimation of interval Shapley values,” IEEE Transactions on Knowledge and Data Engineering, vol. 36, no. 12, pp. 8108–8119, 2024, doi: <https://doi.org/10.1109/TKDE.2024.3420180>.

## Appendix B. Foundational works before 2020

These works support the derivations and are outside the 20-paper journal matrix.

- **[F1]** S. M. Lundberg and S.-I. Lee (2017). [A Unified Approach to Interpreting Model Predictions](https://papers.nips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html). Advances in Neural Information Processing Systems 30.
- **[F2]** B. P. Welford (1962). [Note on a Method for Calculating Corrected Sums of Squares and Products](https://www.tandfonline.com/doi/full/10.1080/00401706.1962.10490022). Technometrics 4(3), 419–420.
- **[F3]** T. F. Chan, G. H. Golub and R. J. LeVeque (1983). [Algorithms for Computing the Sample Variance: Analysis and Recommendations](https://www.tandfonline.com/doi/abs/10.1080/00031305.1983.10483115). The American Statistician 37(3), 242–247.
- **[F4]** A. Maurer and M. Pontil (2009). [Empirical Bernstein Bounds and Sample Variance Penalization](https://arxiv.org/abs/0907.3740). COLT 2009.
