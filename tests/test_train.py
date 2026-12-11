import json

import numpy as np
import pytest

from ml_service import train
from ml_service.model import METADATA_FILE, MODEL_FILE


def test_training_produces_artifact_and_metadata(trained_dir):
    assert (trained_dir / MODEL_FILE).exists()
    meta = json.loads((trained_dir / METADATA_FILE).read_text())
    for key in [
        "model_version",
        "decision_threshold",
        "features",
        "metrics",
        "artifact_sha256",
        "data_sha256",
        "git_sha",
        "sklearn_version",
    ]:
        assert key in meta
    assert meta["metrics"]["test"]["roc_auc"] >= meta["quality_gate"]["min_roc_auc"]
    assert meta["metrics"]["test"]["recall"] >= meta["quality_gate"]["min_recall"]
    assert 0 < meta["decision_threshold"] < 1


def test_quality_gate_blocks_weak_model(tmp_path):
    impossible = train.Gate(min_roc_auc=1.01, min_recall=0.9)
    with pytest.raises(train.QualityGateError):
        train.run(tmp_path, gate=impossible)
    assert not (tmp_path / MODEL_FILE).exists(), "a failed model must not be saved"


def test_cli_returns_nonzero_on_gate_failure(tmp_path):
    assert train.main(["--output-dir", str(tmp_path), "--min-roc-auc", "1.01"]) == 1


def test_threshold_meets_target_recall():
    y = np.array([0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.3, 0.7, 0.8, 0.9])
    t = train.tune_threshold(y, p, min_recall=1.0)
    assert ((p >= t) & (y == 1)).sum() == 4  # all positives caught


def test_training_is_reproducible(tmp_path, trained_dir):
    meta = train.run(tmp_path, seed=42)
    ref = json.loads((trained_dir / METADATA_FILE).read_text())
    assert meta["metrics"]["test"] == ref["metrics"]["test"]
    assert meta["decision_threshold"] == ref["decision_threshold"]
