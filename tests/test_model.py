import shutil

import pytest

from ml_service.model import MODEL_FILE, InvalidInputError, ModelBundle, ModelLoadError


def test_predicts_known_cases(trained_dir, sample_instances):
    model = ModelBundle.load(trained_dir)
    malignant, benign = model.predict(sample_instances)
    assert malignant.label == "malignant" and malignant.probability_malignant > 0.5
    assert benign.label == "benign" and benign.probability_malignant < 0.5


def test_refuses_tampered_artifact(trained_dir, tmp_path):
    shutil.copytree(trained_dir, tmp_path / "m")
    with open(tmp_path / "m" / MODEL_FILE, "ab") as f:
        f.write(b"tampered")
    with pytest.raises(ModelLoadError, match="hash mismatch"):
        ModelBundle.load(tmp_path / "m")


def test_missing_artifact(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        ModelBundle.load(tmp_path)


def test_rejects_bad_input(trained_dir, sample_instances):
    model = ModelBundle.load(trained_dir)
    bad = dict(sample_instances[0])
    bad.pop("mean_radius")
    bad["unexpected"] = 1.0
    bad["mean_texture"] = float("nan")
    bad["mean_area"] = -5.0
    with pytest.raises(InvalidInputError) as exc:
        model.predict([bad])
    msg = " ".join(exc.value.errors)
    for fragment in ["missing", "unknown", "finite", ">= 0"]:
        assert fragment in msg


def test_flags_out_of_distribution(trained_dir, sample_instances):
    model = ModelBundle.load(trained_dir)
    weird = dict(sample_instances[1], mean_area=1e6)
    (pred,) = model.predict([weird])
    assert pred.out_of_distribution
    assert "mean_area" in pred.ood_features
