"""Loading a trained model artifact and running validated predictions.

Kept independent of the web framework so it can be unit-tested and reused
(e.g. in a batch-scoring job).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelLoadError(RuntimeError):
    pass


class InvalidInputError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass
class Prediction:
    probability_malignant: float
    label: str
    out_of_distribution: bool
    ood_features: list[str]


class ModelBundle:
    def __init__(self, model: Any, metadata: dict):
        self.model = model
        self.metadata = metadata
        self.features: list[str] = metadata["features"]
        self.threshold: float = metadata["decision_threshold"]
        self.ranges: dict[str, list[float]] = metadata.get("feature_ranges", {})

    @property
    def version(self) -> str:
        return self.metadata["model_version"]

    @classmethod
    def load(cls, model_dir: Path | str) -> ModelBundle:
        """Load the artifact, refusing to unpickle anything whose hash doesn't match.

        joblib/pickle can execute code, so we only load the exact file our
        training pipeline produced and recorded in metadata.json.
        """
        model_dir = Path(model_dir)
        meta_path, model_path = model_dir / METADATA_FILE, model_dir / MODEL_FILE
        if not meta_path.exists() or not model_path.exists():
            raise ModelLoadError(f"model artifact not found in {model_dir}")
        metadata = json.loads(meta_path.read_text())
        expected = metadata.get("artifact_sha256")
        actual = sha256_file(model_path)
        if expected != actual:
            raise ModelLoadError(f"artifact hash mismatch: expected {expected}, got {actual}")
        return cls(joblib.load(model_path), metadata)

    def validate(self, instances: Sequence[Mapping[str, float]]) -> pd.DataFrame:
        errors: list[str] = []
        expected = set(self.features)
        for i, inst in enumerate(instances):
            keys = set(inst)
            if missing := sorted(expected - keys):
                errors.append(f"instance {i}: missing features {missing}")
            if extra := sorted(keys - expected):
                errors.append(f"instance {i}: unknown features {extra}")
            for k, v in inst.items():
                if k in expected and (
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                ):
                    errors.append(f"instance {i}: '{k}' must be a finite number")
                elif k in expected and v < 0:
                    errors.append(f"instance {i}: '{k}' must be >= 0")
        if errors:
            raise InvalidInputError(errors)
        return pd.DataFrame(list(instances), columns=self.features).astype(float)

    def _ood(self, row: pd.Series) -> list[str]:
        """Features outside the range seen in training: the prediction is less trustworthy."""
        return [f for f, (lo, hi) in self.ranges.items() if not lo <= row[f] <= hi]

    def predict(self, instances: Sequence[Mapping[str, float]]) -> list[Prediction]:
        X = self.validate(instances)
        proba = self.model.predict_proba(X)[:, 1]
        out = []
        for (_, row), p in zip(X.iterrows(), proba, strict=True):
            ood = self._ood(row)
            out.append(
                Prediction(
                    probability_malignant=round(float(p), 6),
                    label="malignant" if p >= self.threshold else "benign",
                    out_of_distribution=bool(ood),
                    ood_features=ood,
                )
            )
        return out
