import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    subprocess.check_call(
        [sys.executable, str(ROOT / "scripts" / "run_pipeline.py"), "--out", str(out)],
        cwd=ROOT,
    )
    return out


def test_pipeline_produces_model(artifacts):
    assert (artifacts / "classifier.joblib").exists()
    metrics = json.loads((artifacts / "metrics.json").read_text())
    assert metrics["train_size"] >= 12
    assert metrics["passed_gate"] is True


def test_ingest_rejects_bad_json(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    from pipeline.ingest import ingest_directory

    with pytest.raises(ValueError, match="invalid JSON"):
        ingest_directory(tmp_path)
