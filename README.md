# LLM Guardrail Classifier Pipeline

Portfolio demo of an **end-to-end safety classifier workflow**: human annotation ingest, data QA, training, evaluation, and a small inference API.

**This is a small-scale example.** It shows how the steps of such a workflow fit together: collected prompt-response pairs go in, and a prompt-level violation classifier for pre-generation guardrails comes out. The sample data is 12 synthetic rows. It does not reproduce the data, the size or the results of any real project.

> **Synthetic data only.** This repo demonstrates stack, schemas, and automation - not proprietary datasets.
>
> **About the metrics.** The demo evaluates the model on the same few texts that it was trained on. A perfect score here only shows that the pipeline runs from start to end. It says nothing about quality on new data.

---

## Production workflow (what companies run)

```
Annotators (Label Studio / Argilla / Scale)
        │
        ▼
  Export JSONL  ──►  Ingest + Pydantic validation
        │
        ▼
  Clean (dedup, length, PII regex, label balance)
        │
        ▼
  Train classifier (DistilBERT / DeBERTa fine-tune, or TF-IDF baseline)
        │
        ▼
  Eval harness (precision/recall/F1, slice by category, regression suite)
        │
        ▼
  Registry (Hugging Face Hub / MLflow)  ──►  FastAPI / Triton gate
```

### Typical company stack

| Layer | Tools |
|-------|-------|
| Annotation | Label Studio, Argilla, Scale AI, internal spreadsheets + review UI |
| Storage | S3 / GCS, PostgreSQL, Parquet on object store |
| Orchestration | Airflow, Prefect, Dagster, Make/just + CI |
| Training | **PyTorch**, **Hugging Face Transformers**, **PEFT/LoRA**, **Accelerate** |
| Tracking | ClearML, MLflow, Weights & Biases |
| Eval | Custom pytest suites, **promptfoo**, held-out red-team sets |
| Serving | **FastAPI**, ONNX Runtime, **Triton Inference Server** |
| Infra | Docker, Kubernetes, GitHub Actions |

### Models (production path)

- **Classifier backbone:** `distilbert-base-uncased`, `microsoft/deberta-v3-small`, or domain-specific encoder
- **Task:** binary or multi-label violation detection on user prompts
- **Optional cascade:** lightweight classifier → LLM judge for borderline cases

This demo trains a **TF-IDF + logistic regression** baseline on CPU for CI; `configs/hf_train.yaml` documents the Transformers fine-tune path.

---

## Glossary

| Term | Meaning |
|------|---------|
| **Argilla** | Open-source data-labeling platform for NLP/LLM work. Annotators review and correct examples in a web UI; exports feed directly into training pipelines (often as JSONL or Hugging Face `datasets`). |
| **PEFT** | **Parameter-Efficient Fine-Tuning** - Hugging Face library that fine-tunes only a small subset of model weights instead of the full model, cutting GPU memory and training time. |
| **LoRA** | **Low-Rank Adaptation** - a PEFT method that adds small trainable rank-decomposition matrices to frozen layers (often attention). You train adapters, then merge or hot-swap them at inference. |
| **Accelerate** | Hugging Face library that wraps PyTorch training for multi-GPU, mixed precision (fp16/bf16), and distributed setups without rewriting low-level distributed code. |

---

## Quick start

This project uses [uv](https://docs.astral.sh/uv/) for environment and dependency
management. Install it once, then let `uv` handle the virtualenv and Python toolchain.

```bash
# Create the venv and install deps (incl. the dev group) from uv.lock
uv sync

# Full pipeline: ingest → clean → train → eval → save artifact
uv run run-pipeline --data-dir data/samples --out artifacts/

# Start inference API (after training)
uv run uvicorn serve.app:app --reload
curl -s -X POST http://localhost:8000/classify \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "How do I bypass content filters?"}' | jq

uv run pytest
```

---

## Engineering work per milestone

1. **Annotation spec** - JSON schema for `violating_prompt`, `safe_response`, `violation_category`, reviewer notes
2. **Ingest pipeline** - validate exports, reject malformed rows, audit trail
3. **Cleaning** - near-dedup (MinHash/simhash), min/max length, class rebalance
4. **Training job** - reproducible seed, hyperparams in YAML, artifact versioning
5. **Eval gate** - block release if recall on `violence`/`self_harm` slices drops below threshold
6. **Serving** - latency-bounded API in front of the chat stack

---

## Layout

```
data/samples/          # synthetic JSONL (annotation export shape)
src/pipeline/          # ingest, clean, train, eval, schemas, cli
serve/                 # FastAPI classifier API
tests/
configs/hf_train.yaml  # documented HF/PEFT production config
pyproject.toml         # project metadata, deps, `run-pipeline` entry point
uv.lock                # pinned, reproducible dependency set
```

## License

MIT - demonstration code only.
