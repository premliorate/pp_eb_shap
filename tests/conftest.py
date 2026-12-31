"""Keep the original regression log files immutable during a combined BD-23 run."""

import shutil
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_regression_logs(request, monkeypatch):
    if request.module.__name__.split(".")[-1] != "test_correctness":
        return
    if not any(Path(i.path).name == "test_phase6_audit.py" for i in request.session.items):
        return
    original = request.module.RESULTS
    dest = original / "phase6" / "regression"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original / "phase2_data.json", dest / "phase2_data.json")
    monkeypatch.setattr(request.module, "RESULTS", dest)
