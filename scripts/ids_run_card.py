"""Bind the published experiment records to Spark UIDs and the local fit artifacts."""

import hashlib
import importlib.metadata
import json

from src.data_pipeline import write_json
from src.ids_data_pipeline import CACHE, OUT, SOURCES


def sha(file):
    with file.open("rb") as r:
        return hashlib.file_digest(r, "sha256").hexdigest()


def snapshot(ds):
    root = CACHE / ds
    fits = {}
    for p in sorted(root.glob("model_*")):
        metadata = json.loads((p / "metadata/part-00000").read_text())
        model = sorted((p / "stages").glob("[0-9]*"))[-1]
        classifier = json.loads((model / "metadata/part-00000").read_text())
        fits[p.name] = dict(
            uid=metadata["uid"],
            spark=metadata["sparkVersion"],
            stages=metadata["paramMap"]["stageUids"],
            params=classifier["paramMap"],
            files={str(f.relative_to(p)): sha(f) for f in p.rglob("part-*") if f.is_file()},
        )
    assert len(fits) == 6
    return dict(membership=sha(root / "membership.npy"), sample=sha(root / "sample.npz"), models=fits)


if __name__ == "__main__":
    packages = ["pyspark", "numpy", "pandas", "scipy", "pyarrow", "psutil", "matplotlib", "python-docx"]
    write_json(
        OUT / "run_card.json",
        dict(
            libraries={p: importlib.metadata.version(p) for p in packages},
            artifacts={ds: snapshot(ds) for ds in SOURCES},
            inputs=sha(OUT / "ids_datasets_manifest.json"),
            roles={
                "label": "0 benign, 1 attack",
                "B": "125 train rows per class",
                "X": "15 held-out rows per class, benign first, interleaved",
                "parity": "500 additional test rows per class",
                "variance": "sample variance of imputed training numeric columns in original units",
                "reference": "exact interventional SHAP on the same B and fitted ten-feature classifier",
                "coverage": "joint over three rows by ten features, fixed m 2000, peek 100 through 2000",
                "adaptive": "batch K=30, cumulative 100/500/1000/2000/4000/8000/16000",
                "scaling": "ten-feature LR, per-flow scope, streaming Arrow batches of up to 4096 rows",
                "speed": "NSL GBT, one warm-up plus tuning runs independent of five timed seeds",
            },
        ),
    )
