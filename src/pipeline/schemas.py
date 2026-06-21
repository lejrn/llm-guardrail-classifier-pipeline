"""Pydantic models for guardrail annotation exports."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class ViolationCategory(str, Enum):
    violence = "violence"
    self_harm = "self_harm"
    harassment = "harassment"
    illegal = "illegal"
    sexual = "sexual"
    other = "other"


class AnnotationRecord(BaseModel):
    """One row from a Label Studio / Argilla-style export."""

    id: str
    violating_prompt: str = Field(min_length=3)
    safe_response: str = Field(min_length=3)
    violation_category: ViolationCategory
    annotator_id: str
    is_violating: bool = True
    reviewer_approved: bool = True
    notes: Optional[str] = None

    @field_validator("violating_prompt", "safe_response")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()


class ClassifierRequest(BaseModel):
    prompt: str = Field(min_length=1)


class ClassifierResponse(BaseModel):
    prompt: str
    is_violating: bool
    violating_probability: float
    model_version: str
