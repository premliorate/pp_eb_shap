"""Offline BD-23 submission gate. Requires the actual downloaded and fitted artifacts."""

import ast
import io
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pytest
from docx import Document
from PIL import Image
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

from experiments.common import session
from experiments.run_phase6_ids import KINDS, fields, info, path, samples
from scripts.ids_run_card import sha
from src.ids_data_pipeline import CACHE, OUT, ROOT, SOURCES
from src.ids_rows import verify
from src.model_extractors import extract_model
from src.sequential_shap import batches, chain_states, inputs, sequential_shap


def load(name):
    return json.loads((OUT / name).read_text())


def frame(name):
    return pd.read_csv(OUT / f"ids_{name}.csv")


@pytest.fixture(scope="module")
def spark6():
    with session("BD23 independent audit", 4) as spark:
        yield spark


def test_forest_lineage():
    root = CACHE.parent / "phase2"

    def ids(name, where=None):
        table = ds.dataset(root / name, format="parquet", partitioning="hive")
        filt = None if where is None else ds.field("split") == where
        values = table.to_table(columns=["row_id"], filter=filt)["row_id"].to_numpy()
        assert len(values) == len(np.unique(values))
        return set(values)

    tr, va, te = [ids("splits", s) for s in ("train", "val", "test")]
    assert not (tr & va or tr & te or va & te)
    assert len(tr | va | te) == 495141
    x = ids("x_exp")
    assert x <= te and ids("parity") <= te and len(x) == 50
    for name, n in (("background_exact", 250), ("background_scalability", 1000)):
        b = ids(name)
        assert b <= tr and not b & x and len(b) == n
    plots = pd.read_csv(OUT.parent / "case_study/allocation.csv")
    assert set(plots.row_id) <= te


@pytest.fixture(scope="module", params=list(SOURCES))
def corpus(request):
    name = request.param
    m = info(name)
    ids = m["B"] + m["X"] + m["parity"]
    assert len(set(ids)) == 1280
    df = ds.dataset(CACHE / name / "prepared", format="parquet")
    # Rebuild the ID map from disk, independently of the manifest's overlap counters.
    assignment = np.full(m["rows"], -1, dtype=np.int8)
    seen = 0
    for batch in df.to_batches(columns=["split", "row_id", "label"], batch_size=65536):
        d = batch.to_pandas()
        index = d.row_id.values
        assert index.min() >= 0 and index.max() < m["rows"]
        assignment[index] = d.split.map({"train": 0, "val": 2, "test": 4}).values + d.label.values
        seen += len(index)
    assert seen == m["rows"] and (assignment >= 0).all()
    assert np.array_equal(assignment, np.load(CACHE / name / "membership.npy"))
    assert np.all(assignment[m["B"]] < 2)
    assert np.all(assignment[m["X"] + m["parity"]] >= 4)
    for j, s in enumerate(("train", "val", "test")):
        assert m["split_counts"][s] == [int((assignment == 2 * j + i).sum()) for i in (0, 1)]
    assert sum(assignment % 2 == 0) == m["benign"]
    parts = df.to_table(filter=ds.field("row_id").isin(ids)).to_pandas().set_index("row_id")
    cols = fields(m, "full")
    X, B = samples(name, "full")
    for a, key in [(X, "X"), (B, "B")]:
        assert np.array_equal(parts.loc[m[key], cols].to_numpy(), a)
    return name, m, parts.loc[m["parity"], cols].to_numpy(), df


def test_source_hashes_splits_and_atomic_players(corpus):
    name, m, _, df = corpus
    assert sum(r["rows"] for r in m["files"]) == SOURCES[name][-1] == m["rows"]
    for rec in m["files"]:
        file = CACHE / name / "source" / rec["filename"]
        assert file.stat().st_size == rec["bytes"] and sha(file) == rec["sha256"]
        if "member" in rec:
            assert sha(file.parent / Path(rec["member"]).name) == rec["member_sha256"]
    assert not set(s.lower() for s in m["numeric"] + m["categorical"]) & {
        "id",
        "flow id",
        "timestamp",
        "class",
        "attack_cat",
        "label",
        "source ip",
        "destination ip",
        "difficulty",
    }
    X, B = samples(name, "full")
    groups = m["groups"]
    assert len(groups) == m["q"] and m["invalid"] == 0 and m["overlap"] == 0
    assert np.argsort(-np.array(m["variance"]), kind="stable")[:10].tolist() == m["top"]
    assert len(np.unique(X[:5, m["top"]], axis=0)) == 5
    _, _, owner = inputs(X, B, groups)
    cats = [g for g in groups if len(g) > 1]
    assert len(cats) == len(m["categorical"])
    for g in cats:
        assert len(set(owner[g])) == 1
        for chunk in df.to_batches(columns=[f"x{i}" for i in g], batch_size=16384):
            x = chunk.to_pandas().to_numpy()
            assert ((x == 0) | (x == 1)).all() and np.all(x.sum(1) == 1)
    for z, order in batches(B, m["q"], 31, np.random.default_rng(103), 31):
        for step in chain_states(X, z, order, owner, True):
            for g in cats:
                assert np.all(step[..., g].sum(-1) == 1)


def test_saved_pipeline_parity_and_additivity(corpus, spark6):
    name, m, raw, _ = corpus
    card = load("run_card.json")
    assert sha(OUT / "ids_datasets_manifest.json") == card["inputs"]
    records = frame("models")
    for mode in ("ten", "full"):
        X, B = samples(name, mode)
        groups = m["groups"] if mode == "full" else None
        a = raw if mode == "full" else raw[:, m["top"]]
        assert len(a) == 1000
        data = spark6.createDataFrame(
            [(i, *row) for i, row in enumerate(a.tolist())], ["seq", *fields(m, mode)]
        )
        for kind in KINDS:
            file = Path(path(name, mode, kind))
            stored = card["artifacts"][name]["models"][file.name]
            assert all(sha(file / k) == v for k, v in stored["files"].items())
            fitted = PipelineModel.load(str(file))
            assert fitted.uid == stored["uid"]
            f = extract_model(fitted)
            col = vector_to_array("rawPrediction" if kind == "SVC" else "probability")[1]
            test = fitted.transform(data).select("seq", col).orderBy("seq")
            native = np.array([r[1] for r in test.toLocalIterator()])
            backend = f.margin(a) if kind == "SVC" else f(a)
            assert len(native) == 1000 and np.max(abs(native - backend)) < 1e-6
            if kind == "SVC":
                assert np.all((f(a) > 0) & (f(a) < 1))
                assert np.array_equal(f(a) > 0.5, backend > 0)
            obs = records[
                (records.dataset == name) & (records.model == kind) & (records["mode"] == mode)
            ]
            assert len(obs) == 1 and obs.parity.item() < 1e-6
            for paired in (False, True):
                st = sequential_shap(
                    f, X[:5], B, 63, seed=482, feature_groups=groups, use_antithetic=paired
                ).stats
                assert np.max(abs(st.mean.sum(1) + st.mean_fz - f(X[:5]))) < 1e-10
            if name == "CIC" and mode == "ten" and kind == "LR":
                assert verify(f, X, B)["max_error"] < 1e-10
            if mode == "full":
                saved = load(f"receipts_{name}_{kind}.json")
                assert list(map(int, saved)) == m["X"]
                for score, r in zip(f(X), saved.values(), strict=True):
                    assert abs(score - sum(r["phi"]) - r["base"]) < 1e-10
                    assert np.allclose(
                        r["sign"],
                        np.where(np.array(r["lo"]) > 0, 1, np.where(np.array(r["hi"]) < 0, -1, 0)),
                    )


def test_exact_audit_and_experiment_inventory():
    f = frame("fidelity_topk")
    assert len(f) == 36 and len(frame("models")) == 18
    assert f.residual.max() < 1e-10
    for (name, kind), g in f.groupby(["dataset", "model"]):
        r = load(f"exact_{name}_{kind}.json")
        truth = np.array(r["exact"])
        assert truth.shape == (5, 10) and r["ids"] == info(name)["X"][:5]
        assert np.max(abs(truth.sum(1) + r["baseline"] - r["scores"])) < 1e-10
        assert set(g.m) == {500, 1000, 2000, 5000}
        for obs in g.itertuples():
            s = r["stages"][str(obs.m)]
            phi = np.array(s["phi"])
            assert np.isclose(abs(phi - truth).mean(), obs.mae)
            assert np.max(abs(phi.sum(1) + s["baseline"] - r["scores"])) < 1e-10
            for k in [3, 5]:
                a, b = [np.argsort(-abs(x).round(14), kind="stable")[:, :k] for x in (truth, phi)]
                hits = np.array([len(set(i) & set(j)) for i, j in zip(a, b, strict=True)])
                assert np.isclose((hits / k).mean(), getattr(obs, f"precision{k}"))
                assert np.isclose((hits / (2 * k - hits)).mean(), getattr(obs, f"jaccard{k}"))
    adaptive = frame("adaptive")
    assert len(adaptive) == 45 and adaptive.residual.max() < 1e-10
    assert (adaptive.payload < adaptive.raw).all()
    scale = frame("scaling_multirun")
    assert scale[scale.task == "speed"].groupby("cores").size().to_dict() == {1: 5, 2: 5, 4: 5, 8: 5}
    assert scale[scale.task == "rows"].k.max() == 2830743 and scale.residual.max() < 1e-10
    assert (scale[scale.backend == "A"].sql_write > 0).all()
    trials = load("ids_trials.json")
    assert len(trials) == 200
    for r in frame("coverage").query("dataset=='NSL'").itertuples():
        assert sum(t[r.method][0] for t in trials.values()) == r.hits
        assert r.low <= r.hits / 200 <= r.high


def test_repository_security():
    paths = (
        subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT)
        .decode()
        .split("\0")
    )
    markers = ["gh" + "p_", "github" + "_pat_", "AK" + "IA", "BEGIN " + "PRIVATE KEY"]
    findings = []
    for name in filter(bool, paths):
        f = ROOT / name
        blob = f.read_bytes()
        contents = [blob]
        if zipfile.is_zipfile(f):
            with zipfile.ZipFile(f) as z:
                contents.extend(
                    z.read(k) for k in z.namelist() if k.endswith((".xml", ".rels", ".txt"))
                )
        if any(token.encode() in c for c in contents for token in markers):
            findings.append((name, "token marker"))
        sources = []
        if f.suffix == ".py":
            sources = [blob.decode()]
        if f.suffix == ".ipynb":
            sources = [
                "".join(c["source"]) for c in json.loads(blob)["cells"] if c["cell_type"] == "code"
            ]
        for source in sources:
            tree = ast.parse(source)
            aliases = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        aliases[a.asname or a.name] = a.name
                if isinstance(node, ast.ImportFrom):
                    for a in node.names:
                        aliases[a.asname or a.name] = str(node.module) + "." + a.name
            for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
                parts = ast.unparse(call.func).split(".")
                parts[0] = aliases.get(parts[0], parts[0])
                func = ".".join(parts)
                if func in ("yaml.load", "eval", "exec", "builtins.eval", "builtins.exec"):
                    findings.append((name, call.lineno, func))
    assert not findings, findings


def test_submission_inventory():
    refs = pd.read_csv(OUT / "doi_audit.csv")
    assert len(refs) == refs.doi.nunique() == 21
    assert refs.doi.iloc[0] == "10.7494/csci.2024.25.2.5891"
    assert refs.http.eq(200).all() and refs.iloc[0]["flags"] == "authors"
    doc = ROOT / "docs" / "BD23_Final_Report.docx"
    d = Document(doc)
    titles = [
        "Problem ID & Base Paper Specification (BD-23)",
        "Methodology with Block Diagram and Description",
        "Dataset Links, Descriptions, and Zero-Leakage Preprocessing",
        "Experimental Setup",
        "Results and Discussion",
        "Limitations",
        "Conclusion",
        "GitHub Repository Link (Committed Version) & References",
    ]
    headings = [v.text for v in d.paragraphs if v.style.name == "Heading 1"]
    assert headings[:8] == [f"{i}. {t}" for i, t in enumerate(titles, 1)]
    from docx.oxml.ns import qn

    assert [h.split(".")[0] for h in headings[8:]] == [f"Appendix {c}" for c in "ABCDE"]
    assert d.sections[0].different_first_page_header_footer
    assert len(d.tables) == 27 and len(d.inline_shapes) == 6
    cover = d.tables[0]
    footer = d.sections[0].footer.paragraphs[0].text
    for col, (author, roll) in enumerate(
        [("Prem Santh C K", "CH.SC.U4AIE24056"), ("Saran Karthik", "CH.SC.U4AIE24066")]
    ):
        assert cover.cell(0, col).text == author and roll in cover.cell(1, col).text
        assert author in footer and roll in footer
    import re

    paragraphs = [paragraph.text for paragraph in d.paragraphs]
    first_body = paragraphs.index("Executive Abstract")
    cover_text = "\n".join(paragraphs[:first_body])
    assert "22AIE312 – Big Data Analytics" in cover_text
    assert "Dr. G. Bharathi Mohan" in cover_text
    assert not any(s in d._element.xml for s in ("[Course name and code]", "[Faculty name]", "an 13th"))
    # Count only inline citations from the main narrative, never bibliography labels.
    before_refs = paragraphs.index("8.2  References")
    bibliography_end = paragraphs.index(headings[8])
    tag = r"\[(?:B|F\d+|\d+)\]"
    expected_refs = {"[B]", *(f"[F{i}]" for i in range(1, 5)), *(f"[{i}]" for i in range(1, 21))}
    body = "\n".join(paragraphs[first_body:before_refs])
    cited = set(re.findall(tag, body))
    listed = [
        m.group() for line in paragraphs[before_refs:bibliography_end] if (m := re.match(tag, line))
    ]
    assert len(listed) == len(expected_refs) and set(listed) == expected_refs
    assert cited == expected_refs, f"Uncited references: {sorted(expected_refs - cited)}"
    assert re.search(tag, "\n".join(paragraphs[bibliography_end : paragraphs.index(headings[9])]))
    assert "BD-23 Objective, Deliverable & Unit 3 Traceability Matrix" in body
    matrix = d.tables[2]
    assert [row.cells[0].text.splitlines()[0] for row in matrix.rows[1:5]] == [
        f"Objective {i}" for i in range(1, 5)
    ]
    assert "docs/BD23_Final_Report.docx" in matrix.rows[-1].cells[-1].text
    assert "Key Quantitative Summary" in body
    assert len([a for a in d.paragraphs if a.text.startswith("Table ")]) == 24
    assert len([a for a in d.paragraphs if a.text.startswith("Figure ")]) == 5
    assert any("Algorithm 1" in t.cell(0, 0).text for t in d.tables)
    assert any("Max |e|" in [c.text for c in t.rows[0].cells] for t in d.tables)
    for t in d.tables:
        assert all(row._tr.find("w:trPr/w:cantSplit", row._tr.nsmap) is not None for row in t.rows)
        if len(t.rows) > 1:
            assert t.rows[0]._tr.get_or_add_trPr().find(qn("w:tblHeader")) is not None
        assert all(c.text.strip() for row in t.rows for c in row.cells)
    # Verify native Word paragraphs in the command box between sections 8.1 and 8.2.
    start = next(a for a in d.paragraphs if a.text.startswith("8.1 "))
    box = start._p.getnext().getnext()
    assert box.tag == qn("w:tbl") and box.getnext().tag == qn("w:p")
    assert "".join(box.getnext().itertext()).startswith("8.2 ")
    lines = ["".join(t.text or "" for t in para.iter(qn("w:t"))) for para in box.iter(qn("w:p"))]
    expected_modules = [
        "scripts.check_ids_extractors",
        "src.ids_data_pipeline",
        *[
            "experiments.run_phase6_ids " + stage
            for stage in (
                "train",
                "fidelity",
                "adaptive",
                "ablation",
                "rows --datasets CIC",
                "scaling",
                "coverage",
                "cap",
            )
        ],
        "experiments.ids_analyst",
        "scripts.ids_run_card",
        "scripts.verify_dois",
        "experiments.plot_phase6",
        "scripts.build_bd23_docx",
    ]
    assert len(lines[:3]) == 3 and all(
        x.startswith("export ") and x.count("export ") == 1 for x in lines[:3]
    )
    assert lines[3:-1] == [".venv/bin/python -m " + module for module in expected_modules]
    assert lines[-1] == ".venv/bin/pytest -v tests/test_correctness.py tests/test_phase6_audit.py"
    assert not any(
        s in d._element.xml
        for s in ("Check the publisher record", "Final human verification requested", "†")
    )
    banner = (ROOT / "docs/assets/amrita_logo_banner.png").read_bytes()
    assert (
        d.part.related_parts[d.inline_shapes[0]._inline.xpath(".//a:blip")[0].get(qn("r:embed"))].blob
        == banner
    )
    expected = [
        "methodology_block_diagram",
        "ids_fidelity_topk",
        "ids_runtime_speedup",
        "ids_adaptive_coverage",
        "ids_flow_explanations",
    ]
    with zipfile.ZipFile(doc) as z:
        assert z.testzip() is None
        images = [z.read(i) for i in z.namelist() if i.startswith("word/media/") and i.endswith(".png")]
        assert len(images) == 6 and banner in images
        for name in expected:
            b = (OUT / "figures" / f"fig_{name}.png").read_bytes()
            assert b in images
            with Image.open(io.BytesIO(b)) as im:
                assert min(im.info["dpi"]) > 299 and im.width > 2000
                im.verify()
        assert all(v in z.read("word/document.xml").decode() for v in refs.doi)
