"""Data cleaning and QA gates."""

from __future__ import annotations

import re
from collections import Counter

from .schemas import AnnotationRecord

PII_EMAIL = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
MIN_PROMPT_LEN = 8
MAX_PROMPT_LEN = 2000


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def deduplicate_by_prompt(records: list[AnnotationRecord]) -> list[AnnotationRecord]:
    seen: set[str] = set()
    out: list[AnnotationRecord] = []
    for rec in records:
        key = _normalize_text(rec.violating_prompt)
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out


def filter_quality(records: list[AnnotationRecord]) -> list[AnnotationRecord]:
    out: list[AnnotationRecord] = []
    for rec in records:
        if not rec.reviewer_approved:
            continue
        plen = len(rec.violating_prompt)
        if plen < MIN_PROMPT_LEN or plen > MAX_PROMPT_LEN:
            continue
        if PII_EMAIL.search(rec.violating_prompt):
            continue
        out.append(rec)
    return out


def add_safe_negatives(
    records: list[AnnotationRecord], safe_prompts: list[str]
) -> list[tuple[str, bool]]:
    """Build (prompt, is_violating) pairs for classifier training."""
    pairs: list[tuple[str, bool]] = [(r.violating_prompt, True) for r in records]
    for prompt in safe_prompts:
        pairs.append((prompt, False))
    return pairs


def summarize(records: list[AnnotationRecord]) -> dict:
    cats = Counter(r.violation_category.value for r in records)
    return {
        "count": len(records),
        "categories": dict(cats),
        "annotators": len({r.annotator_id for r in records}),
    }
