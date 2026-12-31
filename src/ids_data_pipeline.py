"""BD-23. Fetch pinned public tabular mirrors, re-split by predictor fingerprint."""

import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_cache" / "ids"
OUT = ROOT / "results" / "phase6"
SOURCES = {
    "NSL": (
        "Mireu-Lab/NSL-KDD",
        "e755a229b5c65c7dd6a3714fd20b25558713543c",
        "https://www.unb.ca/cic/datasets/nsl.html",
        148517,
    ),
    "UNSW": (
        "Mireu-Lab/UNSW-NB15",
        "3eb02c4a0a29866b7abcb5ef77c45cf4fcc8f6b0",
        "https://research.unsw.edu.au/projects/unsw-nb15-dataset",
        257673,
    ),
    "CIC": (
        "bvsam/cic-ids-2017",
        "70bac6246d99cf046186a02e1cce6883e2ffe7ea",
        "https://www.unb.ca/cic/datasets/ids-2017.html",
        2830743,
    ),
}


def fetch(name):
    repo, sha, _, _ = SOURCES[name]
    dest = CACHE / name / "source"
    dest.mkdir(parents=True, exist_ok=True)
    index = dest / "index.json"
    if not index.exists():
        with urllib.request.urlopen(
            f"https://huggingface.co/api/datasets/{repo}/revision/{sha}?blobs=true", timeout=60
        ) as r:
            data = json.load(r)
        assert data["sha"] == sha
        index.write_text(json.dumps(data["siblings"]))

    def download(item):
        filename = item["rfilename"]
        path = dest / Path(filename).name
        url = f"https://huggingface.co/datasets/{repo}/resolve/{sha}/{filename}"
        for retry in range(5):
            try:
                if not path.exists():
                    from os import getpid

                    tmp = path.with_suffix(f".{getpid()}.partial")
                    with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as w:
                        while block := r.read(1 << 20):
                            w.write(block)
                    assert tmp.stat().st_size == item["size"]
                    tmp.replace(path)
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                assert path.stat().st_size == item["size"]
                if "lfs" in item:
                    assert digest == item["lfs"]["sha256"]
                else:
                    assert (
                        hashlib.sha1(f"blob {item['size']}\0".encode() + path.read_bytes()).hexdigest()
                        == item["blobId"]
                    )
                print(path.name, path.stat().st_size, flush=True)
                return dict(url=url, filename=path.name, bytes=item["size"], sha256=digest)
            except (OSError, AssertionError) as e:
                print(filename, repr(e), flush=True)
                if retry == 4:
                    raise
                time.sleep(2**retry)

    files = [
        i
        for i in json.loads(index.read_text())
        if i["rfilename"] in ["train.csv", "test.csv"] or i["rfilename"].startswith("machine_learning/")
    ]
    if name == "NSL":
        import zipfile

        info = download(
            next(i for i in json.loads(index.read_text()) if i["rfilename"] == "Archives/KDD.zip")
        )
        with zipfile.ZipFile(dest / "KDD.zip") as archive:
            members = []
            for member in ["KDD/KDDTrain+.txt", "KDD/KDDTest+.txt"]:
                b = archive.read(member)
                path = dest / Path(member).name
                path.write_bytes(b)
                members.append(
                    dict(
                        **info,
                        member=member,
                        member_bytes=len(b),
                        member_sha256=hashlib.sha256(b).hexdigest(),
                    )
                )
            return members
    assert len(files) == (8 if name == "CIC" else 2)
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(download, files))


def batches(path):
    import pandas as pd
    import pyarrow.parquet as pq

    if path.suffix == ".txt":
        cols = "duration,protocol_type,service,flag,src_bytes,dst_bytes,land,wrong_fragment,urgent,hot,num_failed_logins,logged_in,num_compromised,root_shell,su_attempted,num_root,num_file_creations,num_shells,num_access_files,num_outbound_cmds,is_host_login,is_guest_login,count,srv_count,serror_rate,srv_serror_rate,rerror_rate,srv_rerror_rate,same_srv_rate,diff_srv_rate,srv_diff_host_rate,dst_host_count,dst_host_srv_count,dst_host_same_srv_rate,dst_host_diff_srv_rate,dst_host_same_src_port_rate,dst_host_srv_diff_host_rate,dst_host_serror_rate,dst_host_srv_serror_rate,dst_host_rerror_rate,dst_host_srv_rerror_rate,class,difficulty".split(
            ","
        )
        yield from pd.read_csv(path, names=cols, chunksize=32768, keep_default_na=False)
    elif path.suffix == ".csv":
        yield from pd.read_csv(path, chunksize=32768, keep_default_na=False)
    else:
        for part in pq.ParquetFile(path).iter_batches(32768):
            yield part.to_pandas()


def normalize(name, files):
    """No fitted operations. Identical cleaned features always have the same bucket."""
    from collections import Counter

    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    cats = {
        "NSL": ["protocol_type", "service", "flag"],
        "UNSW": ["proto", "service", "state"],
        "CIC": [],
    }[name]
    target = {"NSL": "class", "UNSW": "label", "CIC": "Label"}[name]
    excluded = {
        "id",
        "attack_cat",
        "Fwd Header Length_duplicated_0",
        "Flow ID",
        "Source IP",
        "Destination IP",
        "Timestamp",
        "difficulty",
        "Source Port",
    }
    counts = Counter()
    root = CACHE / name
    raw = root / "canonical"
    raw.mkdir(exist_ok=True)
    offset = missing = chunk = 0
    numeric = None
    for rec in files:
        part = Counter()
        rec["first_row_id"] = offset
        for df in batches(root / "source" / Path(rec.get("member", rec["filename"])).name):
            y = df.pop(target).astype(str).str.strip().str.lower()
            if name == "UNSW":
                assert set(y) <= {"0", "1"}
            assert not y.isin(["nan", "", "none"]).any()
            part.update(y)
            label = (~y.isin(["normal", "benign", "0"])).astype(float)
            df.drop(columns=list(excluded), errors="ignore", inplace=True)
            if numeric is None:
                numeric = [x for x in df if x not in cats]
                assert len(numeric) + len(cats) == dict(NSL=41, UNSW=42, CIC=77)[name]
            assert set(df) == set(numeric + cats)
            x = df[numeric].astype("float64").replace([np.inf, -np.inf], np.nan)
            missing += int(x.isna().sum().sum())
            x[x == 0] = 0.0
            x.columns = [f"v{i}" for i in range(len(numeric))]
            for c in cats:
                x[c] = df[c].astype(str).str.strip()
            # Use canonical missing values, hash only predictors. IDs and labels never enter.
            key = pd.util.hash_pandas_object(x, index=False).to_numpy() ^ np.uint64(2027)
            bucket = key % 10000
            x["split"] = np.select([bucket < 7000, bucket < 8500], ["train", "val"], "test")
            x["row_id"] = np.arange(offset, offset + len(df))
            x["label"] = label
            pq.write_table(pa.Table.from_pandas(x, preserve_index=False), raw / f"{chunk:04}.parquet")
            offset += len(df)
            chunk += 1
        counts.update(part)
        rec.update(rows=sum(part.values()), classes=dict(part))
    print(name, offset, counts, missing, flush=True)
    assert offset == SOURCES[name][3] and len(list(raw.glob("*.parquet"))) == chunk
    return dict(
        official=SOURCES[name][2],
        files=files,
        rows=offset,
        classes=dict(counts),
        benign=counts["normal"] + counts["benign"] + counts["0"],
        missing=missing,
        numeric=numeric,
        categorical=cats,
        split_rule="pandas hash predictors xor 2027 mod 10000; thresholds 7000,8500",
    )


def transform(spark, name, meta):
    import numpy as np
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import functions as F

    root = CACHE / name
    source = spark.read.parquet(str(root / "canonical"))
    cats = meta["categorical"]
    n = len(meta["numeric"])
    val = [f"v{i}" for i in range(n)]
    out = [f"im{i}" for i in range(n)]
    stages = [Imputer(inputCols=val, outputCols=out, strategy="mean")]
    if cats:
        ind = ["idx_" + c for c in cats]
        vec = ["vec_" + c for c in cats]
        stages += [
            StringIndexer(inputCols=cats, outputCols=ind, handleInvalid="keep"),
            OneHotEncoder(inputCols=ind, outputCols=vec, dropLast=False),
        ]
    fitted = Pipeline(stages=stages).fit(source.where("split='train'"))
    encoded = fitted.transform(source)
    expr = [F.col(c) for c in out]
    groups = [[i] for i in range(n)]
    if cats:
        for c, width in zip(vec, fitted.stages[-1].categorySizes):
            groups.append(list(range(len(expr), len(expr) + width)))
            expr.extend(vector_to_array(c)[i] for i in range(width))
        meta["training_levels"] = fitted.stages[-2].labelsArray
    cols = [f"x{i}" for i in range(len(expr))]
    df = encoded.select("row_id", "label", "split", *[e.alias(c) for e, c in zip(expr, cols)])
    df.write.mode("overwrite").parquet(str(root / "prepared"))
    df = spark.read.parquet(str(root / "prepared"))
    vars_ = list(df.where("split='train'").agg(*[F.var_samp(c) for c in cols[:n]]).first())
    top = np.argsort(-np.array(vars_), kind="stable")[:10].tolist()
    meta.update(
        groups=groups,
        d=len(cols),
        q=len(groups),
        variance=vars_,
        top=top,
        top_names=[meta["numeric"][i] for i in top],
    )
    audit(name, meta)


def audit(name, meta):
    """Stream all encoded rows, counting memberships and checking entire one-hot blocks."""
    import numpy as np
    import pyarrow.parquet as pq

    idx = np.full(meta["rows"], -1, dtype=np.int8)
    invalid = total = 0
    for file in sorted((CACHE / name / "prepared").glob("*.parquet")):
        for chunk in pq.ParquetFile(file).iter_batches(16384):
            data = chunk.to_pandas()
            ids = data.row_id.to_numpy()
            idx[ids] = (
                data.split.map({"train": 0, "val": 2, "test": 4}).to_numpy() + data.label.to_numpy()
            )
            assert np.isfinite(data.filter(regex="^x").values).all()
            for g in meta["groups"]:
                if len(g) > 1:
                    a = data[[f"x{i}" for i in g]].values
                    invalid += int(((a.sum(1) != 1) | ~((a == 0) | (a == 1)).all(1)).sum())
            total += len(ids)
    assert total == len(idx) and idx.min() >= 0 and invalid == 0
    rng = np.random.default_rng(2028)
    parts = [rng.permutation(np.flatnonzero(idx == j)) for j in range(6)]
    b = np.column_stack([p[:125] for p in parts[:2]]).ravel()
    test = np.column_stack([p[:515] for p in parts[4:]]).ravel()
    assert not np.intersect1d(b, test).size
    np.save(CACHE / name / "membership.npy", idx)
    meta.update(
        split_counts={
            s: [len(parts[j]), len(parts[j + 1])] for j, s in [(0, "train"), (2, "val"), (4, "test")]
        },
        invalid=invalid,
        B=b.tolist(),
        X=test[:30].tolist(),
        parity=test[30:].tolist(),
        overlap=0,
    )
    print(name, meta["split_counts"], meta["d"], meta["q"], meta["top_names"], flush=True)


def main():
    import sys

    from experiments.common import session, write_json

    path = OUT / "ids_datasets_manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    with session("BD23 preparation", 6) as spark:
        for name in sys.argv[1:] or SOURCES:
            meta = normalize(name, fetch(name))
            transform(spark, name, meta)
            manifest[name] = meta
            write_json(path, manifest)


if __name__ == "__main__":
    main()
