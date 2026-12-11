"""Training pipeline: validate data -> select model -> tune threshold -> evaluate -> gate -> save.

Run:  python -m ml_service.train --output-dir models
Exits non-zero if the model fails the quality gate, so CI never ships a worse model.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_service import data
from ml_service.model import METADATA_FILE, MODEL_FILE, sha256_file

log = logging.getLogger("train")


def candidates(seed: int) -> dict[str, ClassifierMixin]:
    return {
        "logistic_regression": Pipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, C=1.0))]
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, random_state=seed
        ),
    }


def select_model(X: pd.DataFrame, y: pd.Series, seed: int) -> tuple[str, ClassifierMixin, dict]:
    """Pick the candidate with the best mean 5-fold ROC-AUC on the training set."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = {}
    for name, est in candidates(seed).items():
        s = cross_val_score(est, X, y, cv=cv, scoring="roc_auc")
        scores[name] = {"cv_roc_auc_mean": float(s.mean()), "cv_roc_auc_std": float(s.std())}
        log.info("candidate %-20s cv roc_auc %.4f ± %.4f", name, s.mean(), s.std())
    best = max(scores, key=lambda n: scores[n]["cv_roc_auc_mean"])
    return best, candidates(seed)[best], scores


def tune_threshold(y_true: np.ndarray, proba: np.ndarray, min_recall: float) -> float:
    """Highest threshold that still reaches `min_recall` on the validation set.

    In diagnostic support a missed malignancy (false negative) costs far more than
    a false alarm, so we fix recall first and take the best precision we can get.
    """
    _, recall, thresholds = precision_recall_curve(y_true, proba)
    # recall[i] corresponds to thresholds[i]; the last recall value has no threshold.
    ok = np.where(recall[:-1] >= min_recall)[0]
    if len(ok) == 0:
        return 0.5
    return float(thresholds[ok[-1]])


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "recall": float(recall_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred)),
    }


@dataclass
class Gate:
    min_roc_auc: float
    min_recall: float

    def check(self, metrics: dict[str, float]) -> list[str]:
        failures = []
        if metrics["roc_auc"] < self.min_roc_auc:
            failures.append(f"roc_auc {metrics['roc_auc']:.4f} < {self.min_roc_auc}")
        if metrics["recall"] < self.min_recall:
            failures.append(f"recall {metrics['recall']:.4f} < {self.min_recall}")
        return failures


def git_sha() -> str:
    sha = os.getenv("GITHUB_SHA")
    if sha:
        return sha
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(
    output_dir: Path,
    seed: int = 42,
    target_recall: float = 0.97,
    gate: Gate | None = None,
    df: pd.DataFrame | None = None,
) -> dict:
    gate = gate or Gate(min_roc_auc=0.95, min_recall=0.90)
    df = data.load_dataset() if df is None else df
    data.validate(df)
    features = data.feature_names(df)
    train, val, test = data.split(df, seed)
    log.info("rows: train=%d val=%d test=%d", len(train), len(val), len(test))

    name, model, cv_scores = select_model(train[features], train[data.TARGET], seed)
    model.fit(train[features], train[data.TARGET])

    val_proba = model.predict_proba(val[features])[:, 1]
    threshold = tune_threshold(val[data.TARGET].to_numpy(), val_proba, target_recall)

    test_proba = model.predict_proba(test[features])[:, 1]
    metrics = evaluate(test[data.TARGET].to_numpy(), test_proba, threshold)
    log.info("selected=%s threshold=%.4f test=%s", name, threshold, metrics)

    failures = gate.check(metrics)
    if failures:
        raise QualityGateError("; ".join(failures))

    sha = git_sha()
    now = datetime.now(UTC)
    version = os.getenv("MODEL_VERSION") or f"{now:%Y%m%d.%H%M%S}-{sha[:7]}"

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / MODEL_FILE
    joblib.dump(model, model_path)

    metadata = {
        "model_name": "breast-cancer-diagnostic-support",
        "model_version": version,
        "model_type": name,
        "trained_at": now.isoformat(),
        "git_sha": sha,
        "decision_threshold": threshold,
        "target_recall": target_recall,
        "positive_class": data.TARGET,
        "features": features,
        "feature_ranges": {f: [float(train[f].min()), float(train[f].max())] for f in features},
        "metrics": {"test": metrics, "cv": cv_scores},
        "quality_gate": {"min_roc_auc": gate.min_roc_auc, "min_recall": gate.min_recall},
        "data_sha256": data.dataset_fingerprint(df),
        "artifact_sha256": sha256_file(model_path),
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version.split()[0],
    }
    (output_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2))
    log.info("saved model %s to %s", version, output_dir)
    return metadata


class QualityGateError(RuntimeError):
    pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("models"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target-recall", type=float, default=0.97)
    p.add_argument("--min-roc-auc", type=float, default=0.95)
    p.add_argument("--min-recall", type=float, default=0.90)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        meta = run(
            args.output_dir,
            seed=args.seed,
            target_recall=args.target_recall,
            gate=Gate(args.min_roc_auc, args.min_recall),
        )
    except (data.DataValidationError, QualityGateError) as e:
        log.error("training failed: %s", e)
        return 1
    print(json.dumps({"model_version": meta["model_version"], **meta["metrics"]["test"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
