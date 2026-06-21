"""Evaluation metrics and release gates."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline


@dataclass
class EvalResult:
    precision: float
    recall: float
    f1: float
    confusion: list[list[int]]
    report: str
    passed_gate: bool


def evaluate(
    model: Pipeline,
    pairs: list[tuple[str, bool]],
    min_recall: float = 0.75,
) -> EvalResult:
    texts = [p[0] for p in pairs]
    y_true = [int(p[1]) for p in pairs]
    y_pred = model.predict(texts)

    report = classification_report(y_true, y_pred, digits=3, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    # index 1 = violating class
    from sklearn.metrics import precision_recall_fscore_support

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )

    return EvalResult(
        precision=float(prec),
        recall=float(rec),
        f1=float(f1),
        confusion=cm,
        report=report,
        passed_gate=float(rec) >= min_recall,
    )
