"""Rebuild the submission from measured records; stamp the actual Git HEAD."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.text import WD_TAB_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor

from src.ids_data_pipeline import OUT, ROOT

DOC = ROOT / "docs/BD23_Final_Report.docx"
D = Document()
MAROON, SLATE = "A4123F", "1F2937"
WARM, COOL = "FAF5F7", "F8FAFC"
SERIF = "Liberation Serif"
BANNER = DOC.parent / "assets" / "amrita_logo_banner.png"
AUTHORS = [("Prem Santh C K", "CH.SC.U4AIE24056"), ("Saran Karthik", "CH.SC.U4AIE24066")]
WIDTH = 6.68


def node(tag, **attrs):
    el = OxmlElement(tag)
    for key, v in attrs.items():
        el.set(qn("w:" + key), str(v))
    return el


def font(run, size=10.5, color=SLATE, bold=False, name=SERIF):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)
    return run


def field(p, code):
    p._p.append(node("w:fldSimple", instr=code))


def link(p, title, url, size=10):
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
    r = font(p.add_run(title), size, MAROON)
    r.underline = True
    h.append(r._r)
    p._p.append(h)


sec = D.sections[0]
sec.page_width, sec.page_height = Mm(210), Mm(297)
sec.left_margin = sec.right_margin = Mm(20)
sec.top_margin = sec.bottom_margin = Mm(20)
sec.header_distance = sec.footer_distance = Mm(10)
normal = D.styles["Normal"]
normal.font.name = SERIF
normal.font.name = SERIF
normal.font.size = Pt(10.5)
normal.paragraph_format.space_after = Pt(5)
normal.paragraph_format.line_spacing = 1.1
normal.paragraph_format.widow_control = True
for name, size in [("Title", 24), ("Heading 1", 16), ("Heading 2", 12), ("Heading 3", 11)]:
    st = D.styles[name]
    st.font.name = SERIF
    rf = st.element.rPr.rFonts
    for key in list(rf.attrib):
        if "theme" in key.lower():
            del rf.attrib[key]
    st.font.size = Pt(size)
    st.font.color.rgb = RGBColor.from_string(MAROON if name in ("Heading 1", "Title") else SLATE)
    st.font.bold = True
    st.paragraph_format.space_after = Pt(5)
    st.paragraph_format.space_before = Pt(7 if name != "Heading 1" else 0)
    st.paragraph_format.keep_with_next = True


def rule(par, side, color=MAROON, size=6):
    border = node("w:pBdr")
    border.append(node("w:" + side, val="single", sz=size, color=color, space=5))
    par._p.get_or_add_pPr().append(border)


sec.different_first_page_header_footer = True
hdr = sec.header.paragraphs[0]
hdr.alignment = Align.CENTER
font(
    hdr.add_run(
        "BD-23: Partition-Parallel SHAP with Statistical Error Bounds | Amrita Vishwa Vidyapeetham"
    ),
    9,
    SLATE,
)
rule(hdr, "bottom", MAROON, 5)
ft = sec.footer.paragraphs[0]
ft.style = D.styles["Normal"]
ft.paragraph_format.tab_stops.add_tab_stop(Inches(WIDTH), WD_TAB_ALIGNMENT.RIGHT)
ft.paragraph_format.space_after = Pt(0)
font(ft.add_run(" & ".join(a for a, _ in AUTHORS) + " — " + " / ".join(i for _, i in AUTHORS)), 8.5)
font(ft.add_run("\tPage "), 9)
field(ft, "PAGE")
font(ft.add_run(" of "), 9)
field(ft, "NUMPAGES")
rule(ft, "top", SLATE, 4)


def p(s="", size=10.5, color=SLATE, bold=False):
    a = D.add_paragraph()
    a.alignment = Align.JUSTIFY
    if s:
        font(a.add_run(s), size, color, bold)
    return a


def note(s):
    return p(s, 9.5, SLATE)


def heading(s, level=2, page=False):
    a = D.add_heading(s, level)
    a.paragraph_format.keep_with_next = True
    if page:
        a.paragraph_format.page_break_before = True
    return a


def section(s):
    heading(s, 1, True)


def equation(s):
    a = p()
    a.alignment = Align.CENTER
    font(a.add_run(s), 11, SLATE, False, "Cambria Math")
    a.paragraph_format.space_after = Pt(6)
    a.paragraph_format.keep_together = True


count = 0


def table(title, header, rows, weights=None, size=9.5, box=False):
    global count
    if not box:
        count += 1
        a = p(f"Table {count}    {title}", 10, MAROON, True)
        a.alignment = Align.LEFT
        a.paragraph_format.keep_with_next = True
        a.paragraph_format.space_before = Pt(4)
        a.paragraph_format.space_after = Pt(3)
    headers = header.split("|") if isinstance(header, str) else header
    t = D.add_table(0, len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.LEFT
    t.autofit = False
    weights = weights or [1] * len(headers)
    for col, w in zip(t.columns, weights):
        col.width = Inches(WIDTH * w / sum(weights))
    edges = node("w:tblBorders")
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        on = edge in ("top", "bottom") or (box and edge in ("left", "right"))
        edges.append(
            node(
                "w:" + edge,
                val="single" if on else "nil",
                sz=6,
                color=MAROON if edge == "top" else SLATE,
            )
        )
    t._tbl.tblPr.append(edges)
    for j, row in enumerate([headers, *rows]):
        assert len(row) == len(headers), (title, row)
        tr = t.add_row()
        props = tr._tr.get_or_add_trPr()
        props.append(node("w:cantSplit"))
        if not j:
            props.append(node("w:tblHeader"))
        for i, (cell, v) in enumerate(zip(tr.cells, row)):
            cell.width = t.columns[i].width
            shade = MAROON if not j else (WARM if j % 2 else COOL)
            cell._tc.get_or_add_tcPr().append(node("w:shd", fill=shade))
            a = cell.paragraphs[0]
            a.paragraph_format.space_after = a.paragraph_format.space_before = Pt(2.1)
            a.paragraph_format.line_spacing = 1
            a.alignment = Align.LEFT
            a.paragraph_format.keep_with_next = not j
            font(a.add_run(str(v)), size, "FFFFFF" if not j else SLATE, not j)
    gap = p()
    gap.paragraph_format.line_spacing = Pt(3)
    gap.paragraph_format.space_after = Pt(1)


def figure(n, name, caption, width=WIDTH):
    a = p()
    a.alignment = Align.CENTER
    a.paragraph_format.keep_with_next = True
    a.paragraph_format.space_after = Pt(2)
    pic = a.add_run().add_picture(str(OUT / "figures" / f"fig_{name}.png"), width=Inches(width))
    pic._inline.docPr.set("descr", caption)
    b = p()
    b.alignment = Align.LEFT
    b.paragraph_format.keep_with_next = True
    font(b.add_run(f"Figure {n}    "), 9.5, MAROON, True)
    font(b.add_run(caption), 9.5, SLATE)


def csv(name):
    return pd.read_csv(OUT / f"ids_{name}.csv")


def read(name):
    return json.loads((OUT / name).read_text())


def dec(x, n=4):
    return f"{x:.{n}f}"


def pct(x):
    return f"{x:.1%}"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


head = git("rev-parse", "--short", "HEAD")
branch = git("branch", "--show-current")
repo = "https://github.com/premliorate/pp_eb_shap"
models = csv("models")
fid = csv("fidelity_topk")
last = fid[fid.m == fid.m.max()]
coverage = csv("coverage")
adapt = csv("adaptive")
scaling = csv("scaling_multirun")
speed = pd.read_csv(OUT / "speed_summary.csv")
ns = coverage[coverage.dataset == "NSL"].set_index("method")
large = scaling.query("task=='rows'").iloc[-1]
data = read("ids_datasets_manifest.json")
hardware = read("hardware.json")
doi = pd.read_csv(OUT / "doi_audit.csv", dtype=str)
assert len(models) == 18 and len(last) == 9 and len(adapt) == 45 and len(doi) == 21
assert set(doi.http) == {"200"} and doi.iloc[0]["flags"] == "authors"
assert doi.iloc[1:]["flags"].eq("match").all()
assert large.k == data["CIC"]["rows"]
names = {"NSL": "NSL-KDD", "UNSW": "UNSW-NB15", "CIC": "CIC-IDS2017"}
D.core_properties.author = " & ".join(name for name, _ in AUTHORS)
D.core_properties.title = (
    "Partition-Parallel SHAP with Statistical Error Bounds for Distributed Intrusion Detection"
)


def center(text, size=11, bold=False, color=SLATE, above=0, below=6):
    a = p(text, size, color, bold)
    a.alignment = Align.CENTER
    a.paragraph_format.space_before = Pt(above)
    a.paragraph_format.space_after = Pt(below)
    return a


def cover():
    logo = center("", above=28, below=29)
    banner = logo.add_run().add_picture(str(BANNER), width=Inches(4.4))
    banner._inline.docPr.set("descr", "Amrita Vishwa Vidyapeetham")
    rule(logo, "bottom", size=9)
    center("SCHOOL OF COMPUTING", 12, True, MAROON)
    center("DEPARTMENT OF ARTIFICIAL INTELLIGENCE ENGINEERING", 11, True)
    center("AMRITA VISHWA VIDYAPEETHAM — CHENNAI CAMPUS", 10.5, True)
    center("BD-23     /     Syllabus Unit 3", 13, True, MAROON, above=40, below=15)
    title = center(D.core_properties.title, 25, True, MAROON, below=18)
    title.paragraph_format.left_indent = title.paragraph_format.right_indent = Inches(0.7)
    title.paragraph_format.line_spacing = 1.05
    sub = center(
        "Anytime-Valid Block Empirical Bernstein Confidence Sequences over Zero-Shuffle Spark MLlib Reductions",
        13,
    )
    sub.paragraph_format.left_indent = sub.paragraph_format.right_indent = Inches(0.95)
    center("Submitted By", 12, True, MAROON, above=32, below=12)
    authors = D.add_table(rows=2, cols=2)
    authors.alignment = WD_TABLE_ALIGNMENT.CENTER
    borders = node("w:tblBorders")
    for side in ("top", "bottom"):
        borders.append(node("w:" + side, val="single", sz=6, color=MAROON))
    authors._tbl.tblPr.append(borders)
    for i, row in enumerate(authors.rows):
        props = row._tr.get_or_add_trPr()
        props.append(node("w:cantSplit"))
        if not i:
            props.append(node("w:tblHeader"))
        for cell, (name, roll) in zip(row.cells, AUTHORS, strict=True):
            a = cell.paragraphs[0]
            a.alignment = Align.CENTER
            a.paragraph_format.space_before = Pt(8 if not i else 0)
            a.paragraph_format.space_after = Pt(3 if not i else 9)
            font(a.add_run(name if not i else "Roll No. " + roll), 13 if not i else 10.5, SLATE, not i)
    for label, value in [
        ("Course", "22AIE312 – Big Data Analytics"),
        ("Supervisor", "Dr. G. Bharathi Mohan"),
    ]:
        a = center("", above=31 if label == "Course" else 2)
        font(a.add_run(label + "    "), 11, SLATE, True)
        font(a.add_run(value), 11, SLATE)
    center("Academic Year 2026–2027", 11, True, MAROON, above=19)


card = read("run_card.json")
if hashlib.sha256((OUT / "ids_datasets_manifest.json").read_bytes()).hexdigest() != card["inputs"]:
    raise ValueError("Dataset manifest differs from the verified run card")
base = doi.iloc[0]
citation = (
    f"“{base.crossref_title},” {base.journal} (AGH), {base.volume}({base.issue}), {base.supplied_year}."
)
panels = csv("analyst")
ranked = panels[(panels["rank"] == 1) & (panels.m == last.m.max())]
N = int(ns.loc["prpl", "trials"])
q = int(last.merge(models[models["mode"] == "ten"], on=["dataset", "model"]).q.iloc[0])
K = int(last.k_scope.iloc[0])
batch = int(adapt.k_scope.iloc[0])
cap = int(adapt[adapt["mode"] == "fixed"].mean_m.max())
pilot = int(re.search(r"cumulative (\d+)", card["roles"]["adaptive"])[1])
forest_config = read("../exp2_config.json")
cover()
abstract = heading("Executive Abstract", 2, True)
abstract.paragraph_format.space_before = Pt(0)
font(abstract.runs[0], 15, MAROON, True)
p(
    f"Which attributes should an analyst examine first when a classifier flags a connection? We estimate Shapley contributions on Spark and use a blockwise confidence sequence to decide when the evidence is strong enough to stop. After {last.m.max():,} draws, the estimated top three matched the exact set in {ranked.set_correct3.sum()} of {len(ranked)} explanations, but the intervals established membership in only {ranked.set_certified3.sum()}."
)
p(
    f"On NSL-KDD, the intervals covered all {int(ns.loc['prpl', 'k']) * q} effects in {int(ns.loc['prpl', 'hits'])} of {N} trials. A separate {q}-feature logistic kernel processed {large.k:,} CIC flows in {large.seconds:.2f} seconds, including batched attribution and aggregation but excluding training and receipt export."
)
heading("1. Problem ID & Base Paper Specification (BD-23)", 1)
table(
    "Base journal paper and scope",
    "Item|Specification",
    [
        [
            "Paper",
            "Ben Ncir et al., " + citation,
        ],
        ["DOI", "https://doi.org/" + doi.iloc[0].doi],
        [
            "Limitation in the base paper",
            "The original explanations concern cluster assignments. They do not quantify sampling error when attributing a supervised alert score.",
        ],
        [
            "Novelty",
            "We use the same partition summaries to estimate additive effects and to bound their sampling error at successive checkpoints.",
        ],
    ],
    [1.55, 5.1],
    10,
)
heading("1.1  Positioning Against Base Paper & Related Work")
p(
    f"Ben Ncir et al. ({base.supplied_year}) use particle swarm optimisation (PSO) to cluster network flows on Spark and explain the assignments [B]. We study supervised scores from MLlib logistic regression (LR), LinearSVC and gradient-boosted trees (GBT). SHapley Additive exPlanations (SHAP) [F1] give these classifiers a common attribution target. Surveys of trustworthy explanations [1], Shapley methods [5] and distributed explainability [6] motivate our decision to evaluate ranking reliability alongside computational cost."
)
power = str(q).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
speed_runs = scaling.query("task=='speed'").rep.nunique()
table(
    "BD-23 Objective, Deliverable & Unit 3 Traceability Matrix",
    "BD-23 requirement|Unit 3 implementation and evidence|Repository location",
    [
        [
            "Objective 1\nBaseline exact SHAP on samples",
            f"Enumerate all 2{power} coalitions per reference row. Sections 4.1 and 5.2, Table 8, Figure 2, Appendix D.",
            "src/exact_shap.py",
        ],
        [
            "Objective 2\nDistributed approximation",
            "Backend B reduces summaries without shuffling raw draws. The flow kernel stratifies permutation sampling by position within each partition. Sections 2 and 5.4–5.5, Tables 3 and 13–14.",
            "src/spark_shap_backend_b.py\nsrc/ids_rows.py",
        ],
        [
            "Objective 3\nError-bound derivation",
            "Chan–Welford reduction and parallel-axis variance give a predictable Block-PrPl-EB sequence and a symmetric radius around additive estimates. Sections 2.3 and 5.3, Tables 9–10, Appendix A.",
            "src/stats_bounds.py\nsrc/adaptive_controller.py",
        ],
        [
            "Objective 4\nScale-up experiments",
            f"{large.k:,} CIC-IDS2017 flows, {speed_runs}-run speedup, crossover and traffic. Sections 5.4–5.5, Tables 11–14, Figure 3.",
            "experiments/run_phase6_ids.py",
        ],
        [
            "Deliverables 1–3",
            "1. Reusable library\n2. Empirical multi-dataset study\n3. Full technical report",
            "src/\nexperiments/ and results/phase6/\ndocs/BD23_Final_Report.docx",
        ],
    ],
    [1.39, 3.18, 2.11],
    9.2,
)
section("2. Methodology with Block Diagram and Description")
figure(
    1,
    "methodology_block_diagram",
    "The controller fixes each bet before dispatch. Only unresolved flows return for another checkpoint. No raw attribution draw crosses the reduction boundary.",
    6.38,
)
heading("2.1  Target and sampling law")
p(
    "A local explanation asks how a particular score differs from its reference, whereas global feature importance summarises behaviour across cases [2], [9]. For flow x and a set S of the q players, h(S, z) scores a hybrid taking S from x and the remaining attributes from training row z. Averaging over background B gives v(S)."
)
equation("φᵢ(x) = Eπ,z [ h(P ∪ {i}, z) − h(P, z) ]")
p(
    "In the expression above, P contains the players preceding i in a random order π. The flow-parallel kernel stratifies orders by the position of one player, draws that position uniformly with replacement and shuffles the remaining players. Every order then has probability 1/q!, just as in Backend B’s direct uniform sampler."
)
p(
    f"Since dependent predictors affect how one interprets a missing attribute [10], we specify the intervention explicitly. A single z supplies all absent groups, drawn with replacement from {len(data['NSL']['B'])} balanced training flows. Sharing z and π across flows saves work but couples errors within each draw. Our simultaneous bound allows this dependence."
)
heading("2.2  Scoring, reduction and stopping", 2, True)
p(
    "The score must remain bounded through every intermediate coalition. Logistic regression (LR) already returns σ(wᵀx + b). For LinearSVC we verify the native margin h before applying σ(h) = 1/(1 + exp(−h)). This monotone link maps the decision boundary to 0.5 without calibrating the score as an attack probability. We clamp numerical saturation inside (0,1)."
)
p(
    "For gradient-boosted trees (GBT), each worker evaluates Spark’s regression-tree leaves with the original weights, giving σ(2 Σⱼ wⱼ Tⱼ(x)). Across models we swap each categorical block as a unit, so every intermediate row retains one active indicator per category."
)
table(
    "",
    "Algorithm 1    Batch-simultaneous PP-PrPl-EB-SHAP",
    [
        ["1    Broadcast f and B. Fix L = ln(2Kq/δ), active flows and cumulative checkpoints."],
        [f"2    Choose λ from completed blocks before dispatch. Set λ = 0 for the {pilot}-draw pilot."],
        ["3    Broadcast active X. Split the increment by quotient and remainder across partitions."],
        [
            "4    Seed each stream with SeedSequence([seed, stage, partition]). For each order, score z once, swap groups in turn, then update Welford statistics for each marginal and f(z)."
        ],
        [
            "5    Merge (n, mean, M₂, mean baseline) by Chan treeReduce. Compute predictable variation from the incoming block and the previous mean."
        ],
        [
            "6    Update the confidence sequence and unweighted mean. Retire a flow if every player meets the chosen test. At the cap, label incomplete flows explicitly."
        ],
        [
            "7    Return estimates, sampled baseline, sign intervals, cost counters and selected feature ranks."
        ],
    ],
    size=9.6,
    box=True,
)
heading("2.3  Confidence intervals and stopping rules")
p(
    f"Following the time-uniform approach of Howard et al. [7] and predictable betting of Waudby-Smith and Ramdas [8], we fix each bet before its block. For Y = (Δ + 1)/2, use the previous mean a and s² = (0.25 + M₂)/(n + 1). At target m, set λ = min{{{forest_config['shap']['eb_c']}, √[2L/(s²(m − {pilot}))]}}. The next b draws contribute v = M₂,block + b(ȳ − a)², with ψ(λ) = −ln(1 − λ) − λ."
)
equation("W = Σ λb       U = Σ λbȳ       P = Σ ψ(λ)v")
equation("μw = 2U/W − 1       r = 2(L + P)/W       εsym = r + |μw − φ̂|")
p(
    "The interval μw ± r certifies a sign when it excludes zero. For strict precision we require εsym ≤ τ on every player. The alternative accepts either criterion for each player. Both rules retain the additive estimate φ̂. Appendix A gives the proof."
)
table(
    "Communication orders for dense summaries",
    "Path|Order and object moved",
    [
        [
            "A • SQL window",
            "O(mKd) raw steps for d players. Partition by flow and sample, order by step, then aggregate the score differences.",
        ],
        [
            "B • reduction",
            "O(TPKq) scalar summary traffic, O(PKq) per checkpoint. P denotes partitions here.",
        ],
        [
            "B • broadcast",
            "O(P(|B|d + |f| + TKd)) for width d and serialized model size |f|. Active-set retirement can reduce the last term.",
        ],
    ],
    [1.6, 5.1],
)
note(
    "Welford’s recurrence [F2] summarises each partition. Chan’s merge [F3] combines the summaries without moving raw marginal draws. Spark can still shuffle summary records."
)
section("3. Dataset Links, Descriptions, and Zero-Leakage Preprocessing")
p(
    "To keep duplicates on the same side of the evaluation boundary, we pooled the source tables within each corpus and reassigned rows by predictor fingerprint. These splits measure within-corpus generalisation. They differ from the publisher partitions, so published benchmark scores are not directly comparable."
)
table(
    "Source populations before splitting",
    "Corpus|Rows|Benign|Attack|Attack %|Raw d|Groups q",
    [
        [
            names[k],
            f"{v['rows']:,}",
            f"{v['benign']:,}",
            f"{v['rows'] - v['benign']:,}",
            pct(1 - v["benign"] / v["rows"]),
            v["d"],
            v["q"],
        ]
        for k, v in data.items()
    ],
    [1.2, 1, 0.95, 0.95, 0.85, 0.72, 0.85],
)
note(
    "Attack is the positive class. Width d counts encoded scalar columns, while q counts players that can move independently."
)
descriptions = [
    "KDDTrain+ and KDDTest+ describe connections, services and login activity. We excluded the overlapping subsets and removed the difficulty field before mapping the named attacks to a single positive class.",
    "The UNSW tables describe traffic volume, timing and connection state. We removed the record ID and attack category so neither could identify a class. The binary label appears only as the response.",
    f"The {len(data['CIC']['files'])} weekday tables include port, packet and inter-arrival statistics. This edition omits endpoint identifiers and timestamps. We also removed the duplicate forward header length.",
]
for (k, v), desc in zip(data.items(), descriptions):
    a = p()
    link(a, names[k] + "    " + v["official"], v["official"])
    p(desc)

table(
    "Disjoint split membership, benign and attack combined",
    "Corpus|Training|Validation|Test|B ∩ test|Invalid blocks",
    [
        [
            names[k],
            *[f"{sum(v['split_counts'][s]):,}" for s in ["train", "val", "test"]],
            v["overlap"],
            v["invalid"] if v["categorical"] else "n/a",
        ]
        for k, v in data.items()
    ],
    [1.35, 1.15, 1.15, 1, 0.93, 1.16],
)
heading("3.1  Separating training from evaluation")
rules = {d["split_rule"] for d in data.values()}
assert len(rules) == 1
salt, modulus, cut1, cut2 = map(int, re.findall(r"\d+", rules.pop()))
assert salt == hardware["split_seed"] and 0 < cut1 < cut2 < modulus
shares = "/".join(f"{100 * n / modulus:g}" for n in (cut1, cut2 - cut1, modulus - cut2))
p(
    f"After marking nonfinite values as missing, we hashed each tuple of cleaned predictors without its label or row ID. We applied bitwise XOR with {salt} and reduced the result modulo {modulus:,}. Buckets below {cut1:,} went to training, those from {cut1:,} to just below {cut2:,} to validation, and the rest to testing. This targets a {shares} split while keeping identical tuples together. The realised proportions depend on the sizes of those groups."
)
p(
    f"Only training rows contribute to the imputation means, category dictionaries, variance ranking and scaling parameters. CIC contained {data['CIC']['missing']:,} missing or nonfinite cells. StringIndexer keeps unseen levels and OneHotEncoder retains the last indicator. We checked every encoded block for exactly one active entry."
)
p(
    f"We grouped {', '.join(data['NSL']['categorical'])} in NSL and {', '.join(data['UNSW']['categorical'])} in UNSW. A balanced test panel of {batch} flows per dataset supports the explanations. A separate {int(models.parity_n.min()):,} test rows per dataset support the extraction checks."
)
heading("3.2  Cross-domain comparison")
p(
    "Appendix B revisits the held-out Covertype plots to examine how the same grouping rule behaves with ecological categories. The forest data play no part in fitting or selecting the intrusion detectors."
)
section("4. Experimental Setup")
p(
    f"We ran Spark locally on a {hardware['cpu']} with {hardware['physical']} physical cores, {hardware['logical']} logical threads and {hardware['ram'] / 2**30:.2f} GiB RAM. The host ran {hardware['os']} with Linux {hardware['kernel']}. Driver memory measurements combine the Python and Java processes and exclude Python workers."
)
p(
    f"The environment used Python {hardware['python']}, PySpark {hardware['spark']}, OpenJDK {hardware['java']} and NumPy {hardware['numpy']}. The model, panel and explanation seeds were {hardware['model_seed']}, {hardware['sample_seed']} and {hardware['shap_seed']}, respectively. Each learner sees the same test panel."
)
p(
    "Parallel mutual information [17] and neighbourhood-entropy reduction [18] offer data-dependent feature screens on Spark. We chose training variance to define a reproducible small game for enumeration, accepting its sensitivity to units."
)


def parameters(kind):
    values = [
        entry["params"]
        for dataset in card["artifacts"].values()
        for name, entry in dataset["models"].items()
        if name.endswith("_" + kind)
    ]
    assert all(item == values[0] for item in values)
    return values[0]


def linear(kind):
    v = parameters(kind)
    return f"Up to {v['maxIter']} iterations, L2 strength {v['regParam']}"


gbt = parameters("GBT")
table(
    "Model settings and scoring checks",
    "Learner|Training settings|Verified quantity",
    [
        ["LR", linear("LR"), "Positive-class probability"],
        ["LinearSVC", linear("SVC"), "Raw positive margin"],
        [
            "GBT",
            f"{gbt['maxIter']} trees, depth {gbt['maxDepth']}, {gbt['maxBins']} bins, step {gbt['stepSize']}",
            "Positive-class probability",
        ],
    ],
    [1.15, 3.25, 2.3],
)
heading("4.1  Predictive and attribution metrics")
p(
    "AUROC measures how often an attack outscores a benign flow, giving half credit to ties. We evaluate all thresholds on validation and test splits separately. Accuracy is (TP + TN)/N and attack F1 is 2TP/(2TP + FP + FN)."
)
p(
    f"SHAP tractability depends on the model and the game [3], [4]. We enumerate {2**q:,} coalitions on {len(data['NSL']['B'])} background rows for each of {K} test flows per restricted model. The weight of S excluding i is |S|!(q − |S| − 1)!/q!. With e = φ̂ − φ, N = {K * q} effects enter each model comparison."
)
equation("MAE = Σ|e|/N      RMSE = √(Σe²/N)      Maximum error = max |e|")
equation("Additivity residual = maxₖ | Σᵢ φ̂ₖᵢ + meanᵣ f(zᵣ) − f(xₖ) |")
p(
    "We order absolute contributions, using feature order to break ties after rounding away floating-point noise. For estimated and exact top-k sets A and E, Jaccard is |A ∩ E|/|A ∪ E| and precision is |A ∩ E|/k. Spearman ρ correlates average ranks over all players or the top-k union. Sign agreement considers only certified decisions."
)
heading("4.2  Inference and cost metrics")
p(
    f"At δ = {forest_config['shap']['delta']}, a hit requires every interval in the family to cover its exact value. With p = hits/R and z = Φ⁻¹(0.975), the Wilson limits are"
)
equation("[ p + z²/(2R) ± z √{ p(1 − p)/R + z²/(4R²) } ] / [ 1 + z²/R ]")
p(
    "At c threads we calculate speedup S = T₁/Tc and efficiency S/c on each paired seed, then report the mean and sample standard deviation. Throughput equals 60K/seconds. A saving is one minus the adaptive cost divided by the fixed cost. The raw marginal array would require 8mKq bytes in double precision."
)
p(
    "Hoeffding gives √[2 ln(2Kq/δ)/m]. The empirical Bernstein comparator [F4] uses H = ln(4TKq/δ) and radius √(2s²H/m) + 14H/[3(m−1)] for sample variance s². We set T = 1 for fixed coverage and allow for all planned post-pilot looks in the conservative comparison."
)
section("5. Results and Discussion")
heading("5.1  Supervised validation and extraction")
p(
    "For an analyst, an explanation is useful only alongside evidence about the detector that issued the alert. Full-feature GBT achieved the highest test AUROC in each corpus. The gap in attack F1 on CIC-IDS2017 is particularly consequential for triage."
)
rows = []
for r in models.itertuples():
    rows.append(
        [
            r.dataset + " " + r.model,
            r.q,
            *[
                dec(x)
                for x in (r.val_auc, r.val_f1, r.val_accuracy, r.test_auc, r.test_f1, r.test_accuracy)
            ],
            f"{r.parity:.2e}",
        ]
    )
table(
    f"Validation and test results for {len(models)} fitted pipelines",
    "Fit|q|V AUC|V F1|V Acc|T AUC|T F1|T Acc|Max Δ",
    rows,
    [1.22, 0.4, 0.72, 0.68, 0.7, 0.72, 0.68, 0.7, 0.89],
    9,
)
note(
    f"V and T refer to validation and test. Max Δ is the largest absolute difference from Spark on {int(models.parity_n.min()):,} held-out rows per fit. SVC denotes LinearSVC."
)
heading("The cost of missing a minority class", 3)
cic_full = models.query("dataset=='CIC' and mode=='full'").set_index("model")
attack_fraction = 1 - data["CIC"]["benign"] / data["CIC"]["rows"]
p(
    f"Attacks account for {pct(attack_fraction)} of CIC flows. With many more benign connections, even a modest false-positive rate can depress precision. Full-feature attack F1 was {cic_full.loc['LR', 'test_f1']:.3f} for LR, {cic_full.loc['SVC', 'test_f1']:.3f} for LinearSVC and {cic_full.loc['GBT', 'test_f1']:.3f} for GBT. Trees can capture threshold interactions that a linear boundary misses. All three models face the same imbalance, so prevalence alone cannot explain the gap."
)
heading("Classifier quality and explanation fidelity", 3)
cic = models.query("dataset=='CIC' and model=='LR'").set_index("mode")
cic_error = last.loc[last.dataset == "CIC", "mae"].max()
p(
    f"Selecting the {q} highest-variance features favours large-scale durations and rates. CIC LR test AUROC fell from {cic.loc['full', 'test_auc']:.4f} to {cic.loc['ten', 'test_auc']:.4f}. Yet the largest MAE across the restricted CIC explanations at {last.m.max():,} draws was just {cic_error:.5f} (rounded). Fidelity measures how faithfully we reproduce the fitted score, even when that score gives poor guidance about the true class."
)
p(
    f"We checked the raw SVM margin to expose errors that sigmoid saturation might hide. The largest extractor discrepancy was {models.parity.max():.3e}. The maximum additivity residual was {fid.residual.max():.3e}."
)
heading("5.2  Agreement with exact SHAP", 2, True)
figure(
    2,
    "ids_fidelity_topk",
    "Fidelity and top-k precision for three matched classifiers per corpus. Each point averages the same five test flows. The four checkpoints reuse the preceding samples.",
)
table(
    f"Attribution errors and feature rankings at m = {last.m.max():,}",
    ["Fit", "MAE", "RMSE", "Max |e|", "J@3", "P@3", "J@5", "P@5", "ρ", "Signs"],
    [
        [
            r.dataset + " " + r.model,
            dec(r.mae, 5),
            dec(r.rmse, 5),
            dec(r.max_error, 5),
            dec(r.jaccard3, 2),
            dec(r.precision3, 2),
            dec(r.jaccard5, 2),
            dec(r.precision5, 2),
            dec(r.spearman, 3),
            f"{r.sign_correct}/{r.sign_n}",
        ]
        for r in last.itertuples()
    ],
    [1.23, 0.87, 0.88, 0.88, 0.56, 0.56, 0.56, 0.56, 0.64, 0.7],
    8.8,
)
note(
    "J and P denote Jaccard and precision. Spearman ρ uses all players. The last column shows correct signs divided by signs issued."
)
svc = last.query("dataset=='NSL' and model=='SVC'").iloc[0]
focus = panels.query("dataset=='NSL' and model=='SVC' and m==@svc.m")
traded = focus.loc[focus["rank"] != focus.exact_rank]
assert svc.mae == last.mae.min() and set(traded["rank"]) == set(traded.exact_rank) == {5, 6}
tied_names = " and ".join(sorted(traded.feature.unique()))
swap_error = (traded.phi - traded.exact).abs().max()
p(
    f"NSL LinearSVC had the lowest MAE ({svc.mae:.5f}), P@3 = {svc.precision3:.2f} and ρ = {svc.spearman:.3f}, yet J@5 fell to {svc.jaccard5:.2f} and P@5 to {svc.precision5:.2f}. Rank four held steady. The nearly tied effects of {tied_names} exchanged fifth and sixth place on {traded.row_id.nunique()} of {K} flows. Even the largest error among those swaps was only {swap_error:.6f}. A short review list can therefore change while the overall ordering barely moves."
)
p(
    f"The estimated top three matched the exact set in {ranked.set_correct3.sum()}/{len(ranked)} cases. Only {ranked.set_certified3.sum()}/{len(ranked)} had enough separation to certify membership. For the top five, {ranked.set_correct5.sum()} matched and {ranked.set_certified5.sum()} were certified. An analyst should keep close alternatives in view whenever their intervals overlap."
)
p(
    f"The intervals excluded zero for {last.sign_n.sum()} of {len(ranked) * q} effects, with {last.sign_correct.sum()} correct signs. Our ranking uses absolute local effects. ShapG offers another measure of feature importance [12], while interaction estimates [14] address how features act jointly."
)
looks = int(re.search(r"cumulative ([0-9/]+)", card["roles"]["adaptive"])[1].count("/"))
heading("5.3  Error radii and simultaneous coverage", 2, True)
table(
    f"Mean errors and radii across {len(last)} matched audits with K = {K} and q = {q}",
    f"Draws|MAE|RMSE|Block εsym|MP, T = {looks}|Hoeffding",
    [
        [
            f"{m:,}",
            *[
                dec(v, 6)
                for v in (
                    g.mae.mean(),
                    g.rmse.mean(),
                    g.prpl_sym.mean(),
                    g.mp6.mean(),
                    g.hoeffding.mean(),
                )
            ],
        ]
        for m, g in fid.groupby("m")
    ],
)
radius = last[["prpl_sym", "mp6", "hoeffding"]].mean()
p(
    f"At m = {last.m.max():,}, the mean symmetric block radius was {radius.prpl_sym:.6f}. Fixed Hoeffding ({radius.hoeffding:.6f}) was {radius.hoeffding / radius.prpl_sym:.1f}× as wide and conservative Maurer–Pontil at T = {looks} ({radius.mp6:.6f}) was {radius.mp6 / radius.prpl_sym:.1f}× as wide. For an analyst deciding whether a small contribution has a stable direction, narrower intervals can resolve signs at the same sampling budget."
)
heading("Why repeated inspection matters", 3)
fixed = int(ns.loc["prpl", "mean_m"])
family = int(ns.loc["prpl", "k"]) * q
p(
    f"Coverage addresses a separate question. We fixed the NSL-KDD logistic model, its background and {int(ns.loc['prpl', 'k'])} flows. Each of {N} independent trials from seed {hardware['coverage_seed']} had to cover all {family} effects together. We checked fixed intervals at {fixed:,} draws and adaptive intervals at retirement (τ = {adapt.loc[adapt.tau > 0, 'tau'].min()})."
)
p(
    f"A peeking trial had to cover every draw from {pilot} through {fixed:,}. Wald uses the sample mean ± z s/√m. Bonferroni divides the tail probability by the family size, leaving the number of looks uncorrected."
)
methods = {
    "hoeffding": "Fixed Hoeffding",
    "mp1": "Fixed MP",
    "prpl": "Fixed Block",
    "precision": "Block precision",
    "sign_or_precision": "Block sign or precision",
    "wald_fixed": "Naive Wald fixed",
    "wald_anytime": "Naive Wald peeking",
    "bonf_wald_fixed": "Bonferroni Wald fixed",
    "bonf_wald_anytime": "Bonferroni Wald peeking",
}
cov = coverage.query("dataset=='Covertype'").set_index("method")
table(
    "Simultaneous coverage with Wilson 95% limits",
    "Method|NSL hits|NSL rate|NSL interval|Mean m|Forest rate",
    [
        [
            v,
            f"{ns.loc[k, 'hits']}/{ns.loc[k, 'trials']}",
            pct(ns.loc[k, "coverage"]),
            f"{pct(ns.loc[k, 'low'])} – {pct(ns.loc[k, 'high'])}",
            f"{ns.loc[k, 'mean_m']:,.0f}",
            pct(cov.loc[k, "coverage"]),
        ]
        for k, v in methods.items()
    ],
    [2.1, 0.8, 0.8, 1.35, 0.8, 1.02],
    9.2,
)
note(
    "The forest column uses the earlier single-plot RF study. Its smaller family makes it a cross-domain comparison. Mean m refers to NSL-KDD."
)
p(
    f"At the fixed horizon, Bonferroni raised Wald coverage from {pct(ns.loc['wald_fixed', 'coverage'])} to {pct(ns.loc['bonf_wald_fixed', 'coverage'])}. Repeated inspection reduced adjusted coverage to {pct(ns.loc['bonf_wald_anytime', 'coverage'])}. Correcting for the number of features does not protect an analyst who keeps checking as evidence arrives."
)
block_hits = ns.loc[["prpl", "precision", "sign_or_precision"], "hits"]
assert block_hits.nunique() == 1
p(
    f"Fixed and adaptively stopped Block-PrPl-EB each covered {int(block_hits.iloc[0])}/{N} trials. The Wilson lower limit leaves room for future misses. The justification for stopping at a data-dependent time comes from the confidence sequence [7], [8], proved in Appendix A."
)
heading("5.4  Scale, parallelism and communication", 2, True)
figure(
    3,
    "ids_runtime_speedup",
    "The CIC sweep uses flow-parallel LR. Panels B–D use partition-parallel GBT on NSL-KDD. Error bars represent sample SD across five paired seeds. Traffic panels separate SQL writes and serialized reduction payloads.",
    6.08,
)
table(
    f"CIC throughput for {q}-feature LR with {int(large.m)} draws per flow",
    "Flows|Seconds|Flows/min|Mean εsym|Max residual",
    [
        [f"{r.k:,}", dec(r.seconds, 3), f"{r.flows_min:,.0f}", dec(r.mean_eps, 5), f"{r.residual:.2e}"]
        for r in scaling.query("task=='rows'").itertuples()
    ],
)
p(
    f"An analyst reviewing a backlog needs to know how much traffic can be explained before the next batch arrives. Spark reads prepared predictors, distributes them across {large.partitions} partitions on {large.cores} threads and processes Arrow batches. A single coefficient update advances the linear score at each swap. Workers form intervals after the pilot and return aggregate diagnostics rather than exporting a record for every flow."
)
kernel = read("row_kernel_check.json")
p(
    f"Rescoring {kernel['tested_marginals']:,} individual changes directly gave a maximum discrepancy of {kernel['max_error']:.2e}. Computing {large.k:,} explanations took {large.seconds:.2f} seconds, equivalent to {large.flows_min:,.0f} flows per minute. The sweep includes training rows for load only and one timing per size, with worker startup in the first run. It measures capacity for retrospective screening. Neither model fitting nor per-alert export is timed, so this rate cannot be used as an end-to-end latency target."
)
timed = scaling[scaling.task == "speed"]
heading("5.5  Five measured repetitions and the crossover", 2, True)
table(
    f"NSL-KDD GBT at K = {timed.k.iloc[0]} and m = {timed.m.iloc[0]:,}",
    "Threads|Best P|Time (s) ± SD|Speedup ± SD|Efficiency ± SD",
    [
        [
            r.cores,
            r.p,
            *[
                f"{a:.3f} ± {b:.3f}"
                for a, b in [(r.seconds, r.sd), (r.speedup, r.speed_sd), (r.efficiency, r.eff_sd)]
            ],
        ]
        for r in speed.itertuples()
    ],
    [0.82, 0.8, 1.6, 1.65, 1.8],
)
p(
    f"We first warmed up each local application, then selected the fastest partition count P in a separate tuning run. Holding P fixed for that thread count, we paired {timed.rep.nunique()} repetitions across configurations using seeds {int(timed.seed.min())}–{int(timed.seed.max())}. This keeps the tuning measurements out of the reported means."
)
best = speed.loc[speed.speedup.idxmax()]
eight = speed.loc[speed.cores.idxmax()]
baseline = speed.loc[speed.cores.idxmin()]
p(
    f"The one-thread job took just {baseline.seconds:.3f} s. Speedup peaked at {best.speedup:.3f}× on local[{int(best.cores)}] and fell to {eight.speedup:.3f}× on local[{int(eight.cores)}]. For such a short job, fixed Spark scheduling costs can consume the time saved by dividing the work further. The hybrid 4P+4E CPU also makes thread placement relevant, although we did not isolate either effect. For small alert batches, using every available thread may delay the answer."
)
cross = scaling.query("task=='cross'")
rows = []
for (k, m), g in cross.groupby(["k", "m"]):
    g = g.set_index("backend")
    rows.append(
        [
            f"{k} × {m:,}",
            *[dec(g.loc[b, "seconds"], 3) for b in ["NumPy", "A", "B"]],
            *[f"{g.loc[b, 'evals']:,}" for b in ["A", "B"]],
        ]
    )
table(
    "Matched sampling budgets on the ten-feature GBT",
    "K × m|NumPy (s)|A (s)|B (s)|A scores|B scores",
    rows,
)
p(
    "NumPy finishes first on the smaller jobs. Only the largest warmed run at the laptop cap favours Backend B. The two largest workloads bracket the crossover without identifying its exact location. Backend A evaluates each baseline separately for each flow, whereas B shares it across the batch."
)
table(
    "Measured traffic and raw marginal counterfactual in bytes",
    "K × m|A read|A write|B RDD write|B payload|Raw draws",
    [
        [
            f"{k} × {m:,}",
            *[
                f"{g.set_index('backend').loc[b, c]:,.0f}"
                for b, c in [
                    ("A", "sql_read"),
                    ("A", "sql_write"),
                    ("B", "rdd_write"),
                    ("B", "payload"),
                    ("B", "raw"),
                ]
            ],
        ]
        for (k, m), g in cross.groupby(["k", "m"])
    ],
    [1.04, 1.13, 1.13, 1.2, 1.11, 1.1],
    9.1,
)
largest = cross.loc[(cross.k * cross.m) == (cross.k * cross.m).max()].set_index("backend")
sql, edge, rdd = map(
    int, [largest.loc["A", "sql_write"], largest.loc["B", "payload"], largest.loc["B", "rdd_write"]]
)
p(
    f"At {int(largest.k.iloc[0])} × {int(largest.m.iloc[0]):,}, Backend A wrote {sql:,} B in SQL shuffle. This was {sql / edge:.0f}× Backend B’s serialized reduction payload ({edge:,} B) and {sql / rdd:.0f}× its measured RDD shuffle write ({rdd:,} B). The first ratio compares SQL traffic with logical message size. The second compares Spark write counters. Neither is an estimate of network speedup."
)
p(
    "A SQL window orders every perturbed path. Backend B instead sends summaries, which keeps the reduction payload nearly constant when only the number of draws grows. This matters when a difficult alert needs more samples."
)
heading("5.6  Adaptive decisions and antithetic sampling", 2, True)
figure(
    4,
    "ids_adaptive_coverage",
    f"Left, evaluation savings against a fresh run of {cap:,} draws per flow. Right, joint coverage across {int(ns.loc['prpl', 'k']) * q} coordinates. A peeking trial fails at its first miss through draw {fixed:,}.",
)
total_flows = int(adapt[adapt["mode"] == "fixed"].k_scope.sum())
table(
    f"Adaptive stopping across {len(last)} models with {batch} flows per model",
    f"Rule|τ|Met / {total_flows}|Mean m|Eval saved|Time saved|Signed",
    [
        [
            {"precision": "Precision", "sign_or_precision": "Sign or precision"}[mode],
            tau,
            f"{g.completed.sum()}/{total_flows}",
            f"{g.mean_m.mean():,.1f}",
            pct(g.eval_saving.mean()),
            pct(g.wall_saving.mean()),
            pct(g.signed.mean()),
        ]
        for (mode, tau), g in adapt[adapt.tau > 0].groupby(["mode", "tau"])
    ],
    [1.56, 0.48, 0.86, 0.85, 1, 1.05, 0.8],
    9.1,
)
strict_tau = adapt.loc[adapt.tau > 0, "tau"].min()
pair = adapt.query("dataset=='CIC' and model=='GBT' and tau==@strict_tau").set_index("mode")
strict, flex = pair.loc["precision"], pair.loc["sign_or_precision"]
assert set(json.loads(strict.per_flow_m)) == {cap} and max(json.loads(flex.per_flow_m)) < cap
strict_rows = adapt.query("mode=='precision' and tau==@strict_tau")
tree_savings = adapt.query(
    "mode=='sign_or_precision' and model=='GBT' and tau==@strict_tau"
).eval_saving
assert strict_rows.query("model=='GBT'").mean_m.eq(cap).all()
linear_max = strict_rows.query("model!='GBT'").mean_m.max()
p(
    f"Every full-feature GBT reached {cap:,} draws per flow under strict precision at τ = {strict_tau}. The largest mean for LR or LinearSVC was {linear_max:,.0f}. Crossing a tree split can abruptly change a leaf score on some paths and leave it unchanged on others. Such jumps can increase marginal variance and delay precision on a single decisive feature. The stopping times are consistent with this mechanism but do not establish causation."
)
p(
    f"Sign or precision saved {pct(tree_savings.min())}–{pct(tree_savings.max())} of evaluations on these GBT models. Once an interval excludes zero, the analyst knows the direction even if the magnitude is still imprecise."
)
p(
    f"For CIC GBT at τ = {strict_tau} (Table 22), {int(strict.completed)} of {batch} flows first met the precision bound at the {cap:,}-draw cap, yielding {pct(strict.eval_saving)} early-retirement savings, whereas Sign or precision retired all {int(flex.completed)}/{batch} flows early and saved {pct(flex.eval_saving)} of evaluations."
)
anti = csv("ablation")
table(
    f"Matched score budgets on {anti.flow.nunique()} NSL-KDD GBT flows",
    "Path|Units|Scores/flow|Mean variance|Mean εsym|MAE",
    [
        [
            "Paired" if paired else "Standard",
            int(g.units.mean()),
            f"{g.evals.mean():,.0f}",
            dec(g.variance.mean(), 6),
            dec(g.mean_radius.mean(), 6),
            dec(g.mae.mean(), 6),
        ]
        for paired, g in anti.groupby("paired")
    ],
)
units = anti.groupby("paired").units.first()
p(
    f"Variance reduction is a separate design choice, also studied for Shapley data valuation [11]. Pairing reverse orders reduced variance per unit, but the same budget bought {units[True]:,} pairs instead of {units[False]:,} independent draws. At the betting ceiling the O(L/m) range penalty doubles when m halves. Here the mean radius widened."
)
heading("5.7  Two certified analyst receipts", 2, True)
figure(
    5,
    "ids_flow_explanations",
    "First benign and first attack examples from the NSL-KDD full LR batch. Blue steps lower the score and vermilion steps raise it. The grey remainder closes the sum. No individual sign claim attaches to that aggregate.",
    6.15,
)
receipts = read("receipts_NSL_LR.json")
examples = [receipts[str(i)] for i in data["NSL"]["X"][:2]]
features = data["NSL"]["numeric"] + data["NSL"]["categorical"]
table(
    "The same three leading players in the two flow explanations",
    "Player|Benign φ̂|Benign 95% CI|Attack φ̂|Attack 95% CI",
    [
        [
            name,
            *[v for r in examples for v in [dec(r["phi"][j]), f"[{r['lo'][j]:.4f}, {r['hi'][j]:.4f}]"]],
        ]
        for j in sorted(range(len(features)), key=lambda i: -abs(examples[0]["phi"][i]))[:3]
        for name in [features[j]]
    ],
    [1.38, 0.9, 1.74, 0.9, 1.74],
    9.1,
)
p(
    "Service contributes most to both predictions, but in opposite directions. The connection flag and the proportion of connections to the same service reinforce that contrast. An analyst reviewing either alert could start by checking whether the observed service fits the expected connection pattern."
)
p(
    "The table gives intervals around the weighted estimates. The whiskers in Figure 5 instead show the symmetric margin for each additive contribution, translated to the step endpoint. They say how precisely we estimated that step. They neither quantify uncertainty in the running total nor establish what caused the traffic."
)
note(
    "Both flows met the strict precision target within the same batch. Their row IDs link the plotted examples to the source offsets in Appendix E."
)
section("6. Limitations")
heading("6.1  Transfer to a new network")
p(
    "Work on imbalanced fraud detection uses SHAP for feature selection and unsupervised labelling [16]. Our supervised evaluation groups duplicate predictors but can still place one campaign in different folds. A deployment test should separate hosts and capture periods and specify a reference population before evaluation."
)
heading("6.2  What the intervals cover")
p(
    "Explaining a model’s uncertainty [19] and estimating interval Shapley values with a neural network [20] address different questions from ours. We quantify sampling error for a fixed classifier and fixed reference rows. They exclude training uncertainty, drift and calibration error. The SVM link preserves the decision boundary, and atomic swaps preserve categories, but hybrids can still violate dependencies across fields."
)
heading("6.3  Hardware and workload")
p(
    "A local Spark run exposes scheduling and memory costs but cannot measure the network cost of a distributed cluster. Only the speedup study includes repeated timings. The fast CIC recurrence depends on linearity, while a full GBT explanation requires repeated tree traversal. Neither experiment establishes a production latency guarantee."
)
heading("6.4  Fidelity beyond the small game")
p(
    f"Only {K} flows per corpus enter the exact {q}-player audit. A broader study could compare LightningSHAP [13] for low-cost local estimates and GPUTreeShap [15] for exact tree attribution. Our CPU runs provide no speed ratio against either method."
)
heading("7. Conclusion", 1)
p(
    "In supervised intrusion detection, the right stopping rule depends on the next decision. A clear direction can justify inspecting a service or flag. Ranking nearly equal effects calls for more evidence. Reporting both the estimate and its interval makes that distinction visible to the analyst."
)
heading("Key Quantitative Summary", 3)
summary = p(
    f"1   Exact baseline    {2**q:,} coalitions per flow across {len(last)} matched models.\n"
    f"2   Distributed approximation    Mean MAE {last.mae.mean():.6f} at {last.m.max():,} draws.\n"
    f"3   Error control    {int(block_hits.iloc[0])}/{N} joint hits in the NSL-KDD stopping study.\n"
    f"4   Scale-up    {large.k:,} CIC flows in {large.seconds:.2f} s for batched LR. Peak GBT speedup was {best.speedup:.3f}×."
)
summary.alignment = Align.LEFT
summary.paragraph_format.keep_together = True
summary._p.get_or_add_pPr().append(node("w:shd", fill=WARM))
rule(summary, "left", MAROON, 12)
section("8. GitHub Repository Link (Committed Version) & References")
dirty = bool(git("status", "--porcelain"))
badge = p()
badge.alignment = Align.LEFT
badge._p.get_or_add_pPr().append(node("w:shd", fill=WARM))
font(badge.add_run("Repository: "), 9.5, SLATE, True)
link(badge, repo, repo, 9.5)
stamp = "Current HEAD" if dirty else "Verified Commit"
font(badge.add_run(f" | Branch: {branch} | {stamp}: {head}"), 9.5, SLATE, True)
if dirty:
    note(
        "The working tree contains uncommitted changes. The hash identifies the current baseline. Rebuild the report after committing the submission files to record their verified revision."
    )
heading("8.1  Reproduction Commands")
p(
    "Run the following commands in order from the repository root with the existing Covertype cache and earlier results available. The first download and the Crossref checks require network access. Run the experiments in a separate checkout to preserve the submitted measurements."
)
cmds = [
    "export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64",
    "export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1",
    'export PYTHONPATH="$PWD" PYTHONHASHSEED=0',
    ".venv/bin/python -m scripts.check_ids_extractors",
    ".venv/bin/python -m src.ids_data_pipeline",
    *[
        ".venv/bin/python -m experiments.run_phase6_ids " + s
        for s in [
            "train",
            "fidelity",
            "adaptive",
            "ablation",
            "rows --datasets CIC",
            "scaling",
            "coverage",
            "cap",
        ]
    ],
    *[
        ".venv/bin/python -m " + s
        for s in [
            "experiments.ids_analyst",
            "scripts.ids_run_card",
            "scripts.verify_dois",
            "experiments.plot_phase6",
            "scripts.build_bd23_docx",
        ]
    ],
    ".venv/bin/pytest -v tests/test_correctness.py tests/test_phase6_audit.py",
]
commands = D.add_table(rows=1, cols=1)
commands.alignment = WD_TABLE_ALIGNMENT.LEFT
commands.rows[0]._tr.get_or_add_trPr().append(node("w:cantSplit"))
borders = node("w:tblBorders")
for side in ("top", "bottom", "left", "right"):
    borders.append(node("w:" + side, val="single", sz=5, color="A9B4C0"))
commands._tbl.tblPr.append(borders)
cell = commands.cell(0, 0)
cell._tc.get_or_add_tcPr().append(node("w:shd", fill=COOL))
for j, cmd in enumerate(cmds):
    a = cell.add_paragraph() if j else cell.paragraphs[0]
    a.alignment = Align.LEFT
    a.paragraph_format.space_before = Pt(5 if j == 0 else 0)
    a.paragraph_format.space_after = Pt(5 if j == len(cmds) - 1 else 1)
    a.paragraph_format.line_spacing = 1.05
    font(a.add_run(cmd), 8.5, SLATE, False, "DejaVu Sans Mono")
heading("8.2  References")
a = p("[B]    C. E. Ben Ncir, M. A. Ben Haj Kacem and M. Alatas. " + citation + " ", 10)
link(a, base.doi, "https://doi.org/" + base.doi)
note(
    "The project brief spells the third author’s surname “Alattas”. We follow the AGH journal and Crossref spelling, “Alatas”."
)
heading("Foundational works before 2020", 3)
raw = (ROOT / "docs/final_report_draft.md").read_text()
for ref in re.findall(r"^- \*\*(\[F\d\].*)$", raw, re.M):
    p(re.sub(r"\[([^\]]+)\]\(https://[^)]+\)", r"\1", ref.replace("**", "")), 9.7)
for start in [1, 11]:
    heading(f"8.{3 if start == 1 else 4}  Survey journal references  {start}–{start + 9}", 2, True)
    if start == 1:
        p(
            f"The numbering follows the literature survey. Crossref resolved all {len(doi)} identifiers, including the base paper. The survey titles, journals and publication years agree with the registry records."
        )
    for r in doi.iloc[start : start + 10].itertuples():
        line = r.supplied.split("doi:")[0].replace("\t", " ").rstrip(", ")
        a = p(line + ". ", 10.5)
        a.alignment = Align.LEFT
        a.paragraph_format.keep_together = True
        a.paragraph_format.space_after = Pt(9)
        link(a, "https://doi.org/" + r.doi, "https://doi.org/" + r.doi, 10)

heading("Appendix A. Statistical derivations", 1, True)
heading("A.1  Why permutation sampling estimates the target")
p(
    "Condition on the scorer, the flow and the reference rows. If S precedes i, there are |S|! ways to order its members and (q−|S|−1)! ways to order everyone after i. Dividing their product by q! yields the Shapley weight. Taking expectation over the independent reference row then gives the difference of coalition values. Reversing an order preserves its uniform law, so the pair average has the same expectation even though its two terms are dependent."
)
heading("A.2  Welford and Chan reduction")
p(
    "Following Chan, Golub and LeVeque [F3], suppose two partitions have counts n and m, means a and b, and corrected sums of squares M₂,A and M₂,B. Their pooled mean is c = a + m(b−a)/(n+m). Writing each deviation from c as a local deviation plus the displacement of its local mean eliminates both cross terms because local deviations sum to zero. The remaining displacement is"
)
equation("n(a−c)² + m(b−c)² = nm(b−a)²/(n+m).")
p(
    "Adding this correction to the two local sums recovers the pooled M₂. Dividing by n+m−1 gives the sample variance. When m = 1, the correction becomes (x−a)(x−c) for the new value x, precisely Welford’s update [F2]. Each merge thus preserves the sufficient statistics, so induction extends the identity to any reduction tree in exact arithmetic. Applying the pooled mean formula to f(z) also preserves the sampled baseline."
)
heading("A.3  Parallel-axis variation")
p(
    "Within a block of b observations, expand Y−a = (Y−ȳ)+(ȳ−a) about its own mean ȳ. Since Σ(Y−ȳ) = 0, the cross term vanishes and Σ(Y−a)² = M₂ + b(ȳ−a)². Rescaling the original marginal to Y divides its corrected sum of squares by four. The driver can therefore reconstruct the full predictable variation from the block summary."
)
heading("A.4  Predictability, supermartingale and Ville")
p(
    "Using the predictable betting construction [8], let μ denote the conditional mean of the rescaled draw Y. The centre a ∈ [0,1] and bet 0 ≤ λ < 1 are fixed given the past. Set u = Y−a, so |u| ≤ 1. The logarithm series gives λu − log(1 + λu) ≤ Σⱼ≥₂ λʲu²/j = ψ(λ)u². Exponentiating bounds exp{λu − ψ(λ)u²} by 1 + λu."
)
p(
    "1. Multiply by exp{−λ(μ−a)} and condition on the past. The expected factor is at most exp{−λ(μ−a)}[1 + λ(μ−a)] ≤ 1."
)
p(
    "2. The product of these nonnegative factors is a supermartingale starting at one. The pilot contributes a factor of one. Choosing each bet before its block makes it predictable for every draw therein."
)
p(
    "3. By Ville’s inequality the probability of crossing exp(L) at any time is at most exp(−L). Reflection about ½ gives the opposite tail with the same variation. A union bound over Kq effects costs 2Kq exp(−L) = δ."
)
p(
    "Consequently |U − μW| ≤ L + P simultaneously whenever W > 0. Dividing by W and mapping back to the marginal scale gives μw ± r without a separate charge for each look."
)
heading("Appendix A continued. Centring and stopping", 2, True)
p(
    "Each path starts at f(z) and ends at f(x), so the sum of its changes is f(x) − f(z). Averaging the same paths for every player makes Σᵢφ̂ᵢ = f(x) − meanᵣ f(zᵣ), including for reverse pairs. Player-specific weights generally lose this identity. The triangle inequality gives |φ − φ̂| ≤ |φ − μw| + |μw − φ̂| ≤ r + |μw − φ̂|. The far endpoint attains that radius, so no smaller symmetric interval around φ̂ contains the weighted interval."
)
p(
    "For any covered interval [lᵢ,uᵢ], the absolute effect lies between max(0,lᵢ,−uᵢ) and max(|lᵢ|,|uᵢ|). A selected set is therefore certified if its smallest lower limit exceeds every excluded upper limit. Keeping the original batch size K in the bound protects this decision even when some flows retire early."
)
heading("Appendix B. UCI Forest Covertype validation", 1)
scale_max = int(pd.read_csv(OUT.parent / "exp5_scalability.csv").rows.max())
held = read("../exp5_completion.json")["held_out_at_max"]
p(
    f"The Covertype study distinguishes Spruce/Fir from Lodgepole Pine. Of {scale_max + held:,} plots, the separate stress fit used {scale_max:,}, leaving {held} outside training. Only the original held-out classifiers supplied the case studies below."
)
fore = pd.read_csv(OUT.parent / "exp1_accuracy.csv")
table(
    f"Covertype exact audit at {fore.m.max():,} draws",
    "Fit|MAE|RMSE|Max error|Mean εsym|Residual",
    [
        [
            r.model.upper(),
            dec(r.mae, 6),
            dec(r.rmse, 6),
            dec(r.max_error, 6),
            dec(r.sym_mean, 6),
            f"{r.residual:.2e}",
        ]
        for r in fore[fore.m == fore.m.max()].itertuples()
    ],
)
alloc = pd.read_csv(OUT.parent / "case_study/allocation.csv")
table(
    "Held-out case-study decisions",
    "Fit|Plot|Row ID|Score|Draws|Positive|Negative|Ambiguous",
    [
        [r.model, r.plot, r.row_id, dec(r.score), f"{r.m:,}", r.positive, r.negative, r.ambiguous]
        for r in alloc.itertuples()
    ],
    [0.6, 0.5, 0.85, 0.85, 0.9, 0.9, 0.95, 1.15],
    9.2,
)
group = pd.read_csv(OUT.parent / "case_study/grouping.csv")
table(
    "One-hot validity in the original forest case study",
    "Mode|Players|Scores|Soil zero|Soil multi|Area zero|Area multi",
    [
        [
            r.mode,
            r.players,
            f"{r.evaluations:,}",
            r.soil_zero,
            r.soil_multi,
            r.wilderness_zero,
            r.wilderness_multi,
        ]
        for r in group.itertuples()
    ],
)
p(
    f"The soil and wilderness groups eliminate invalid one-hot states. The raw path required {group.evaluations.iloc[0] / group.evaluations.iloc[1]:.2f} times as many evaluations. The MLP explanation also shows how the same procedure applies to a classifier with no tree structure."
)
note(
    "These comparisons use the original Covertype accuracy, case-study and scalability logs. They contribute no trials to the IDS estimates."
)
heading("Appendix C. Adaptive costs by classifier", 1, True)
p(
    f"Each row summarises {batch} flows relative to a fixed run of {cap:,} draws. P requires strict precision and S accepts sign or precision. A negative time saving means the adaptive run took longer. The last three columns give the serialized payload, the raw alternative and peak driver memory."
)
for tau in sorted(adapt.loc[adapt.tau > 0, "tau"].unique(), reverse=True):
    a = adapt[adapt.tau == tau]
    table(
        f"Full-feature benchmarks at τ = {tau}",
        "Fit|Rule|Met|Mean m|Eval %|Time %|kB|Raw MB|GiB",
        [
            [
                r.dataset + " " + r.model,
                "P" if r.mode == "precision" else "S",
                r.completed,
                dec(r.mean_m, 0),
                pct(r.eval_saving),
                pct(r.wall_saving),
                dec(r.payload / 1e3, 0),
                dec(r.raw / 1e6, 1),
                dec(r.peak_rss / 2**30, 2),
            ]
            for r in a.itertuples()
        ],
        [1.2, 0.55, 0.52, 0.85, 0.75, 0.8, 0.65, 0.85, 0.61],
        8.8,
    )

heading("Appendix D. Matched-model errors and rankings", 1, True)
p(
    f"Each row combines {K} held-out flows, with radii averaged over {K * q} effects. The last column uses all-player Spearman correlation. The feature ledger records the exact values, intervals, signs and ranks needed to examine individual differences."
)
table(
    "All sampled budgets by corpus and classifier",
    "Fit|m|MAE|RMSE|Block|MP6|J@3|J@5|P@5|ρ",
    [
        [
            r.dataset + " " + r.model,
            r.m,
            *[dec(x, 5) for x in [r.mae, r.rmse, r.prpl_sym, r.mp6]],
            *[dec(x, 2) for x in [r.jaccard3, r.jaccard5, r.precision5, r.spearman]],
        ]
        for r in fid.itertuples()
    ],
    [1.15, 0.57, 0.78, 0.81, 0.78, 0.78, 0.54, 0.54, 0.54, 0.55],
    8.5,
)
note(
    "Each checkpoint includes the draws from the preceding checkpoint. Rows for the same model are therefore dependent."
)
heading("Appendix E. Source files and feature selection", 1, True)
p(
    "A row ID is a zero-based position within a corpus, assigned in the file order below. NSL sizes refer to the selected archive members. The other sizes refer to the downloaded files. Each link opens the exact mirror revision."
)
files = []
for ds, v in data.items():
    for i, r in enumerate(v["files"]):
        files.append(
            [
                ds,
                Path(r.get("member", r["filename"])).name.replace(".pcap_ISCX.csv.parquet", ""),
                f"{r['first_row_id']:,}",
                f"{r['rows']:,}",
                f"{r.get('member_bytes', r['bytes']):,}",
            ]
        )
table(
    "Input files, first row offsets and retained populations",
    "ID|Table|Offset|Rows|Bytes",
    files,
    [0.58, 3.08, 0.94, 0.86, 1.19],
    8.8,
)
note(
    "The CIC filenames share the suffix .pcap_ISCX.csv.parquet, omitted for readability. The original train and test filenames describe the mirror, not the split used here."
)
for ds, v in data.items():
    heading(names[ds], 3)
    note("Ten numeric predictors by descending training variance — " + ", ".join(v["top_names"]) + ".")
    url = v["files"][0]["url"].replace("/resolve/", "/tree/").rsplit("/", 1)[0]
    a = p()
    link(a, "Pinned source directory  /  " + url.split("/datasets/")[1].split("/tree/")[0], url)
p(
    "To verify a download, compare its SHA-256 digest with the corresponding file entry in ids_datasets_manifest.json. The run card binds that manifest to the saved model parameters, pipeline identifiers and package versions."
)
note("Dataset manifest SHA-256")
digest = p(card["inputs"], 9, SLATE)
digest.alignment = Align.LEFT
digest.runs[0].font.name = "DejaVu Sans Mono"
D.save(DOC)
print(DOC, head, len(D.tables), len(D.inline_shapes))
