"""Rebuild only the Phase 6 figure suite, using persisted results."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from src.ids_data_pipeline import OUT

FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
blue, orange, green, pink, ink, gray = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#162F42", "#627585"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titleweight": "bold",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "axes.edgecolor": gray,
        "xtick.color": ink,
        "ytick.color": ink,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "axes.titlepad": 13,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#DFE6EB",
        "legend.fontsize": 10,
        "lines.linewidth": 2,
    }
)


def read(name):
    return pd.read_csv(OUT / f"ids_{name}.csv")


def save(fig, name):
    fig.savefig(
        FIG / ("fig_" + name + ".png"), dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.16
    )
    plt.close(fig)


def method():
    fig, ax = plt.subplots(figsize=(9.4, 7.6))
    ax.set(xlim=(0, 10), ylim=(0, 7.1))
    ax.axis("off")
    lanes = [
        (
            "Ingest flows and split by predictor fingerprint",
            "NSL-KDD  /  UNSW-NB15  /  CIC-IDS2017     •     Fit preprocessing on training rows only",
        ),
        (
            "Train Spark MLlib pipelines and verify extractors",
            "Logistic regression, LinearSVC and GBT     •     Verify on 1,000 held-out rows per fit",
        ),
        (
            "Broadcast the scoring inputs",
            "Class-balanced training background B, NumPy scorer f and active test flows X",
        ),
        (
            "Partition-parallel stratified permutation sampling",
            "Position strata with replacement  •  SeedSequence  •  Streaming Welford",
        ),
        (
            "Reduce summaries with Chan’s identity",
            "treeReduce summaries  •  Parallel-axis variance  •  No raw draw shuffle",
        ),
        (
            "Update the Block-PrPl-EB confidence sequence",
            "Bet before each block  •  Update the supermartingale  •  Retire eligible flows",
        ),
        (
            "Issue analyst receipts",
            "Additive SHAP estimates, simultaneous intervals, sign decisions and top-k checks",
        ),
    ]
    for i, (a, b) in enumerate(lanes):
        y = 6.55 - i
        color = [blue] * 3 + [green] * 2 + [orange, blue]
        ax.add_patch(
            FancyBboxPatch(
                (0.12, y - 0.39),
                9.05,
                0.78,
                boxstyle="round,pad=.02,rounding_size=.09",
                facecolor="#F4F8FA",
                edgecolor="#C7D5DF",
            )
        )
        ax.text(
            0.64,
            y,
            f"{i + 1}",
            color="white",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            bbox=dict(boxstyle="circle,pad=.39", fc=color[i], ec="none"),
        )
        ax.text(1.15, y + 0.145, a, va="center", fontsize=12.2, weight="bold")
        ax.text(1.15, y - 0.16, b, va="center", fontsize=9.7)
        if i < 6:
            ax.annotate(
                "",
                (4.8, y - 0.59),
                (4.8, y - 0.40),
                arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.6, shrinkA=0, shrinkB=0),
            )
    ax.plot([9.21, 9.65, 9.65], [1.55, 1.55, 4.55], lw=1.5, color=orange)
    ax.annotate("", (9.19, 4.55), (9.68, 4.55), arrowprops=dict(arrowstyle="-|>", color=orange, lw=1.5))
    ax.text(
        9.88,
        3.05,
        "Next active batch",
        rotation=90,
        color=orange,
        ha="center",
        va="center",
        weight="bold",
    )
    save(fig, "methodology_block_diagram")


def fidelity():
    data = read("fidelity_topk")
    fig, axs = plt.subplots(2, 3, figsize=(10.6, 6.2), layout="constrained")
    for j, (ds, name) in enumerate(
        zip(["NSL", "UNSW", "CIC"], ["NSL-KDD", "UNSW-NB15", "CIC-IDS2017"])
    ):
        ax, bx = axs[:, j]
        ax.set_title(name)
        for kind, c, mark in zip(["LR", "SVC", "GBT"], [blue, orange, green], "os^"):
            a = data[(data.dataset == ds) & (data.model == kind)].sort_values("m")
            ax.plot(range(4), a.mae * 1000, marker=mark, color=c, label=kind)
            for k, style in [(3, "-"), (5, "--")]:
                bx.plot(range(4), a[f"precision{k}"], marker=mark, ls=style, color=c, alpha=0.83)
        for panel in (ax, bx):
            panel.set_xticks(range(4), ["500", "1k", "2k", "5k"])
            panel.set_xlim(-0.15, 3.15)
        ax.set_ylim(0, data.mae.max() * 1100)
        bx.set(ylim=(0.55, 1.035), xlabel="Draws per flow")
    axs[0, 0].set_ylabel("MAE  (×10⁻³)")
    axs[1, 0].set_ylabel("Mean precision at k")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), ncol=3, loc="outside upper center")
    fig.supxlabel(
        "Solid lines show k = 3. Dashed lines show k = 5. Coincident curves overlap.", fontsize=10
    )
    save(fig, "ids_fidelity_topk")


def runtime():
    d = read("scaling_multirun")
    rows = d[d.task == "rows"]
    speed = pd.read_csv(OUT / "speed_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), layout="constrained")
    ax, bx, cx, dx = axes.ravel()
    ax.plot(rows.k / 1e6, rows.seconds, "o-", color=blue)
    ax.set(
        title="A    CIC-IDS2017  ·  LR",
        xlabel="Flows (millions), 500 draws each",
        ylabel="Elapsed time (s)",
    )
    bx.errorbar(range(4), speed.speedup, yerr=speed.speed_sd, fmt="o-", capsize=5, color=green)
    bx.axhline(1, color=gray, ls="--", lw=1)
    bx.set(
        title="B    NSL-KDD  ·  GBT",
        xlabel="Spark local threads",
        ylabel="Speedup (mean ± SD)",
        ylim=(0, 2.3),
    )
    bx.set_xticks(range(4), speed.cores)
    labels = ["1 × 200", "5 × 500", "20 × 2k", "20 × 5k"]
    cross = d[d.task == "cross"]
    for name, c, mark in zip(["NumPy", "B", "A"], [green, blue, orange], "so^"):
        row = cross[cross.backend == name]
        cx.plot(range(4), row.seconds, marker=mark, label=name, color=c)
    cx.set(title="C    Matched K and m", ylabel="Elapsed time (s, log scale)", yscale="log")
    cx.legend(ncols=3, loc="lower right", columnspacing=1)
    for j, (data, key, label, color) in enumerate(
        [
            ("A", "sql_write", "A SQL write", orange),
            ("B", "payload", "B payload", blue),
            ("B", "raw", "Raw draws", gray),
        ]
    ):
        dx.bar(
            np.arange(4) + (j - 1) * 0.24,
            cross[cross.backend == data][key] / 1e3,
            width=0.23,
            label=label,
            color=color,
        )
    dx.set(
        title="D    Traffic and raw reference",
        yscale="log",
        ylabel="kB (decimal, log scale)",
        ylim=(1, 180000),
    )
    dx.legend(ncols=3, fontsize=8.7, handlelength=1, columnspacing=1, loc="upper left")
    for ax in (cx, dx):
        ax.set_xticks(range(4), labels)
        ax.tick_params(axis="x", labelsize=10)
        ax.set_xlabel("Flows × draws")
    save(fig, "ids_runtime_speedup")


def adaptive():
    d = read("adaptive")
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11, 5.4), layout="constrained", gridspec_kw={"width_ratios": [1, 1.12]}
    )
    labels = []
    for i, (mode, c) in enumerate([("precision", blue), ("sign_or_precision", green)]):
        a = d[(d.tau == 0.02) & (d["mode"] == mode)]
        y = np.arange(len(a))
        labels = [ds + "   " + model for ds, model in zip(a.dataset, a.model)]
        ax.barh(
            y + i * 0.35,
            a.eval_saving * 100,
            height=0.32,
            color=c,
            label=["Precision", "Sign or precision"][i],
        )
    ax.set_yticks(y + 0.17, labels)
    ax.set(
        title="A    Adaptive stopping at τ = 0.02", xlabel="Model evaluations saved (%)", xlim=(0, 100)
    )
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2)
    a = read("coverage").query("dataset=='NSL'").set_index("method")
    methods = [
        "hoeffding",
        "mp1",
        "prpl",
        "precision",
        "sign_or_precision",
        "wald_fixed",
        "wald_anytime",
        "bonf_wald_fixed",
        "bonf_wald_anytime",
    ]
    for j, key in enumerate(methods):
        r = a.loc[key]
        color = green if j < 5 else orange if j < 7 else blue
        bx.errorbar(
            r.coverage * 100,
            j,
            xerr=[[(r.coverage - r.low) * 100], [(r.high - r.coverage) * 100]],
            fmt="o",
            color=color,
            capsize=4,
        )
    bx.set_yticks(
        range(9),
        [
            "Hoeffding",
            "MP fixed",
            "Block fixed",
            "Precision",
            "Sign or precision",
            "Wald fixed",
            "Wald peek",
            "Bonf. fixed",
            "Bonf. peek",
        ],
    )
    bx.axvline(95, color=gray, ls="--", lw=1.4, label="95% target")
    bx.invert_yaxis()
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13))
    bx.set(
        title="B    Joint coverage on NSL-KDD",
        xlabel="Trials covered (%, Wilson 95% CI)",
        xlim=(-4, 104),
    )
    for a in (ax, bx):
        a.grid(False)
        a.grid(True, axis="x")
    save(fig, "ids_adaptive_coverage")


def flows():
    receipt = json.loads((OUT / "receipts_NSL_LR.json").read_text())
    meta = json.loads((OUT / "ids_datasets_manifest.json").read_text())["NSL"]
    names = meta["numeric"] + meta["categorical"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
    for ax, row_id in zip(axes, meta["X"][:2]):
        r = receipt[str(row_id)]
        x = np.array(r["phi"])
        start = r["base"]
        idx = np.argsort(-abs(x))[:5]
        features = [names[i].replace("_", " ") for i in idx] + ["Other 36 (sum)"]
        for j, i in enumerate([*idx, None]):
            value = x[i] if i is not None else r["score"] - start
            end = start + value
            color = gray if i is None else {1: orange, -1: blue, 0: gray}[r["sign"][i]]
            ax.barh(j, value, left=start, color=color, height=0.55)
            if i is not None:
                ax.errorbar(end, j, xerr=r["eps"][i], fmt="o", ms=4, color=ink, capsize=4, lw=1.5)
                ax.plot([end, end], [j + 0.3, j + 0.7], lw=1, color=gray, ls=":")
            start = end
        ax.axvline(r["base"], color=gray, lw=1, ls="--")
        ax.set_yticks(range(6), features)
        ax.invert_yaxis()
        ax.set_xlim(-0.02, 1.02)
        ax.grid(False)
        ax.grid(True, axis="x")
        name = ["Benign", "Attack"][r["label"]]
        ax.set_title(
            f"{name}  ·  flow {row_id}     |     baseline {r['base']:.3f}  →  score {r['score']:.3f}     |     m = {r['m']:,}",
            loc="left",
        )
    axes[-1].set_xlabel("Running LR attack probability")
    fig.supxlabel(
        "Whiskers show the individual 95% simultaneous radius translated to each step.", fontsize=10
    )
    save(fig, "ids_flow_explanations")


if __name__ == "__main__":
    for plot in (method, fidelity, runtime, adaptive, flows):
        plot()
