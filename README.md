# Contract Guardian

Local-first system for analyzing text changes in contracts using a multi-stage ML pipeline. Detects semantic changes, contradictions, quantity drifts, and entity modifications between document versions.

## Key Features

- **Local-First**: All processing happens locally, no cloud dependencies
- **Multi-Model Pipeline**: Dense embeddings, sparse encodings, NLI, NER, and LLM verdict
- **GPU Accelerated**: Full CUDA support
- **German Language Support**: Optimized for German legal/contract texts

## Architecture

```
Ingest -> Embed (Jina v3) -> Diff (Similarity) -> Evidence (5 Checker) -> Verdict (LLM)
                                                       |
                                 NLI (mDeBERTa) + Entity (GLiNER2) + Grammar (SpaCy)
                                                + Quantity + Sparse (SPLADE)
```

## Project Structure

```
contract-guardian/
├── cg/                        # Main Python package
│   ├── models/                # Pydantic data models (config, document, evidence)
│   ├── embeddings/            # Vector encoding (Jina v3 dense, SPLADE sparse)
│   ├── ingest/                # Document processing (Docling PDF/DOCX parser)
│   ├── analysis/              # Change detection (NLI, NER, quantity, grammar)
│   ├── verdict/               # LLM evaluation (via llama.cpp server)
│   ├── storage/               # SQLite + sqlite-vec persistence
│   ├── graph/                 # NetworkX knowledge graph
│   ├── api/                   # FastAPI REST endpoints
│   ├── cli/                   # Typer command line interface
│   ├── scripts/               # Diagnostic/benchmark utilities
│   └── tests/                 # Unit + integration tests
├── docs/
│   └── notes/                 # Research notes (GLiNER, NER alternatives)
├── test_files/                # Sample contracts for testing
├── docker-compose.yaml        # LLM server configuration
└── PLANNING.md                # Migration/improvement planning
```

## Setup

```bash
cd cg
uv venv
uv sync
```

### LLM Server

Contract Guardian uses an external llama.cpp server for LLM verdicts:

```bash
./llama-server -m /path/to/model.gguf --port 8102 --n-gpu-layers -1
```

Recommended models (benchmarked on XNLI + PAWS-X):

| Model | VRAM | XNLI | PAWS-X | Notes |
|-------|------|------|--------|-------|
| Gemma 3 4B FP16 | ~8GB | 87% | 64% | Best overall |
| Gemma 12B IQ4 | ~6.5GB | 89% | 53% | Highest NLI accuracy |
| Phi4 14B Q4KM | ~8GB | 72% | 67% | Best on adversarial |

## Usage

```bash
# Compare two contract versions
uv run guardian compare old_contract.pdf new_contract.pdf

# JSON output
uv run guardian compare old.pdf new.pdf --format json
```

### Python API

```python
from cg.models import Settings
from cg.analysis import EvidenceCollector
from cg.verdict import LLMCritic

settings = Settings()
collector = EvidenceCollector(manager)
evidence = collector.collect(
    text_old="Die Miete betraegt 1000 Euro monatlich.",
    text_new="Die Miete betraegt 1200 Euro monatlich."
)

critic = LLMCritic(settings)
verdict = critic.evaluate(evidence)
```

### REST API

```bash
uv run uvicorn cg.api.routes:app --host 0.0.0.0 --port 8000
```

## Configuration

All settings via environment variables with `GUARDIAN_` prefix:

```bash
export GUARDIAN_LLM__BASE_URL=http://localhost:8102
export GUARDIAN_LLM__MODEL=gemma-3-4b-it.f16.gguf
export GUARDIAN_HARDWARE__DEVICE=cuda
export GUARDIAN_HARDWARE__MAX_GPU_MEMORY_GB=8
```

## Testing

```bash
uv run pytest                      # All tests
uv run pytest -m "not integration" # Unit only (no models needed)
uv run pytest -m integration       # Integration (requires models)
```

Benchmark datasets (paws_x, xnli) are not included in the repo. Download via:

```bash
uv run python cg/scripts/diagnose_datasets.py --dataset both --limit 100
```

## Current Status

Branch `transformers-only`: Migrating from llama.cpp-based inference to HuggingFace Transformers. Focus on improving NLI reliability and exploring KV-Embedding as Jina v3 replacement. See PLANNING.md for details.
