from pathlib import Path

import pytest

from ml_service import data, train


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("models")
    train.run(out, seed=42)
    return out


@pytest.fixture(scope="session")
def sample_instances() -> list[dict[str, float]]:
    df = data.load_dataset()
    feats = data.feature_names(df)
    malignant = df[df[data.TARGET] == 1].iloc[0][feats].to_dict()
    benign = df[df[data.TARGET] == 0].iloc[0][feats].to_dict()
    return [malignant, benign]
