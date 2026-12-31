"""Compare the original bibliography with Crossref metadata. Preserve supplied DOIs."""

import csv
import html
import json
import re
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime, timezone

from docx import Document

from src.ids_data_pipeline import OUT, ROOT

BASE = "Ben Ncir, Ben Haj Kacem and Alattas, “Explainable Spark-Based PSO Clustering for Intrusion Detection,” Computer Science, vol. 25, no. 2, 2024, doi: https://doi.org/10.7494/csci.2024.25.2.5891."


def norm(s):
    return re.sub(
        "[^a-z0-9]", "", unicodedata.normalize("NFKD", html.unescape(s).casefold()).replace("ø", "o")
    )


def lookup(doi):
    url = "https://api.crossref.org/works/" + doi
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "BD23-academic-bibliography/1.0 (https://github.com/premliorate/pp_eb_shap)"
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=18) as r:
                return json.load(r)["message"], str(r.status)
        except urllib.error.HTTPError as e:
            status = str(e.code)
            if e.code == 404:
                break
        except (OSError, ValueError) as e:
            status = type(e).__name__
        time.sleep(2**attempt)
    return {}, status


def audit(i, raw):
    doi = raw.split("doi.org/")[-1].strip().rstrip(".")
    title = raw.split("“")[1].split("”")[0].rstrip(",")
    year = re.search(r"(20\d\d), doi:", raw).group(1)
    authors = raw.split("“")[0]
    found, status = lookup(doi)
    real = re.sub("<[^>]*>", "", found.get("title", [""])[0])
    years = sorted(
        {
            str(found[key]["date-parts"][0][0])
            for key in ("published", "published-print", "published-online", "issued")
            if key in found
        }
    )
    journal = found.get("container-title", [""])[0]
    families = [a.get("family", "") for a in found.get("author", [])]
    flags = []
    if not found:
        flags.append("unresolved " + status)
    else:
        checks = {
            "DOI": doi.lower() == found["DOI"].lower(),
            "title": norm(title) == norm(real),
            "year": year in years,
            "venue": norm(journal) in norm(raw.split("”")[-1]) and bool(journal),
            "authors": bool(families) and all(norm(a) in norm(authors) for a in families),
            "type": found.get("type") == "journal-article",
        }
        for field, patt in [("volume", r"vol\. (\d+)"), ("issue", r"(?<!Art\. )no\. ([\d–-]+)")]:
            match = re.search(patt, raw)
            if match and found.get(field):
                checks[field] = norm(match[1]) == norm(found[field])
        flags = [k for k, ok in checks.items() if not ok]
    return dict(
        ref=i or "Base",
        doi=doi,
        http=status,
        flags=", ".join(flags) or "match",
        human_check=bool(flags) or int(year) >= 2025,
        supplied_year=year,
        years=" / ".join(years),
        supplied_title=title,
        crossref_title=real,
        authors=" | ".join(families),
        journal=journal,
        volume=found.get("volume", ""),
        issue=found.get("issue", ""),
        type=found.get("type", ""),
        checked_utc=datetime.now(timezone.utc).isoformat(),
        supplied=raw,
    )


if __name__ == "__main__":
    doc = Document(next((ROOT / "docs_input").glob("Partition*Survey*.docx")))
    records = [BASE] + [
        p.text for p in doc.paragraphs if "doi.org/" in p.text and re.match(r"^\[\d+\]", p.text)
    ]
    assert len(records) == 21
    path = OUT / "doi_audit.csv"
    cached = []
    if path.exists():
        with path.open() as temp:
            cached = list(csv.DictReader(temp))
    if len(cached) == len(records) or [r["supplied"] for r in cached] != records[: len(cached)]:
        cached = []
    with path.open("a" if cached else "w", newline="") as f:
        for i, raw in enumerate(records):
            if i < len(cached):
                continue
            row = audit(i, raw)
            if i == len(cached):
                w = csv.DictWriter(f, fieldnames=list(row))
                if not cached:
                    w.writeheader()
            w.writerow(row)
            f.flush()
            print(row["ref"], row["http"], row["flags"], flush=True)
            time.sleep(1)
