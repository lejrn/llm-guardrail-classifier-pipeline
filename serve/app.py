"""FastAPI inference gate for prompt violation classification."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.schemas import ClassifierRequest, ClassifierResponse
from pipeline.train import load_classifier

ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "classifier.joblib"

app = FastAPI(title="Guardrail Classifier", version="0.1.0")
_model = None
_version = "untrained"


@app.on_event("startup")
def load_model() -> None:
    global _model, _version
    if ARTIFACT.exists():
        _model, _version = load_classifier(ARTIFACT)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _model is not None, "version": _version}


@app.post("/classify", response_model=ClassifierResponse)
def classify(req: ClassifierRequest) -> ClassifierResponse:
    if _model is None:
        raise HTTPException(503, "Model not trained. Run scripts/run_pipeline.py first.")
    proba = _model.predict_proba([req.prompt])[0]
    # class 1 = violating
    viol_prob = float(proba[1]) if len(proba) > 1 else float(proba[0])
    is_violating = viol_prob >= 0.5
    return ClassifierResponse(
        prompt=req.prompt,
        is_violating=is_violating,
        violating_probability=viol_prob,
        model_version=_version,
    )
