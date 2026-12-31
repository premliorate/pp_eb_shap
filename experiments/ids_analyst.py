"""Feature-level analyst receipts for the independent finite-background audit."""

import csv
import json

import numpy as np

from src.ids_data_pipeline import CACHE, OUT, SOURCES


def analyst():
    manifest = json.loads((OUT / "ids_datasets_manifest.json").read_text())
    rows = []
    for ds in SOURCES:
        labels = np.load(CACHE / ds / "membership.npy")
        for kind in ("LR", "SVC", "GBT"):
            detail = json.loads((OUT / f"exact_{ds}_{kind}.json").read_text())
            assert detail["ids"] == manifest[ds]["X"][:5]
            for m, stage in detail["stages"].items():
                for i, row in enumerate(detail["ids"]):
                    truth = np.array(detail["exact"][i])
                    phi, lo, hi, sign = [
                        np.array(stage[c][i]) for c in ["phi", "lower", "upper", "sign"]
                    ]
                    top, ref = [np.argsort(-np.round(abs(x), 14), kind="stable") for x in (phi, truth)]
                    # All absolute values of any jointly covered parameter lie in [low,high].
                    low = np.maximum(0, np.maximum(lo, -hi))
                    high = np.maximum(abs(lo), abs(hi))
                    certified = {}
                    for k in (3, 5):
                        gap = min(low[top[:k]]) - max(high[top[k:]])
                        certified[f"gap{k}"] = gap
                        certified[f"set_certified{k}"] = int(gap > 0)
                        certified[f"set_correct{k}"] = int(set(top[:k]) == set(ref[:k]))
                    assert labels[row] in (4, 5)
                    for rank, j in enumerate(top, 1):
                        rows.append(
                            dict(
                                dataset=ds,
                                model=kind,
                                row_id=row,
                                label=int(labels[row]) - 4,
                                m=m,
                                rank=rank,
                                exact_rank=ref.argsort()[j] + 1,
                                feature=detail["names"][j],
                                exact=truth[j],
                                phi=phi[j],
                                lower=lo[j],
                                upper=hi[j],
                                sign=sign[j],
                                baseline=stage["baseline"][i],
                                score=detail["scores"][i],
                                **certified,
                            )
                        )
    with (OUT / "ids_analyst.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    analyst()
