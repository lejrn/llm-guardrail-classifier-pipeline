"""Train a lightweight prompt violation classifier (CPU-friendly demo)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


@dataclass
class TrainResult:
    model_path: Path
    train_size: int
    model_version: str


def train_classifier(
    pairs: list[tuple[str, bool]],
    out_dir: Path,
    model_version: str = "tfidf-logreg-v1",
) -> TrainResult:
    texts = [p[0] for p in pairs]
    labels = [int(p[1]) for p in pairs]

    clf: Pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000)),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
        ]
    )
    clf.fit(texts, labels)

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "classifier.joblib"
    joblib.dump({"pipeline": clf, "version": model_version}, model_path)

    return TrainResult(model_path=model_path, train_size=len(pairs), model_version=model_version)


def load_classifier(model_path: Path) -> tuple[Pipeline, str]:
    payload = joblib.load(model_path)
    return payload["pipeline"], payload["version"]
