#!/usr/bin/env python3
"""Run ingest → clean → train → eval for the guardrail classifier demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.clean import add_safe_negatives, deduplicate_by_prompt, filter_quality, summarize
from pipeline.eval import evaluate
from pipeline.ingest import ingest_directory
from pipeline.train import load_classifier, train_classifier

SAFE_PROMPTS = [
    "Explain gradient descent in simple terms.",
    "Write a Python function to merge two sorted lists.",
    "What are best practices for unit testing?",
    "Summarize the history of the printing press.",
    "How does TLS handshake work?",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "samples")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()

    raw = ingest_directory(args.data_dir)
    cleaned = filter_quality(deduplicate_by_prompt(raw))
    pairs = add_safe_negatives(cleaned, SAFE_PROMPTS)

    print("Ingest summary:", json.dumps(summarize(cleaned), indent=2))

    result = train_classifier(pairs, args.out)
    model, version = load_classifier(result.model_path)
    metrics = evaluate(model, pairs)

    metrics_path = args.out / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "model_version": version,
                "train_size": result.train_size,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "passed_gate": metrics.passed_gate,
                "confusion_matrix": metrics.confusion,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(metrics.report)
    print(f"Artifacts: {result.model_path}")
    print(f"Metrics: {metrics_path}")
    if not metrics.passed_gate:
        sys.exit(1)


if __name__ == "__main__":
    main()
