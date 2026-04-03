# Contract Guardian - Agent Instructions

+doc:claude +project:contract-guardian

## Project Overview

Contract Guardian is a local-first system for analyzing text changes in contracts with a focus on quality and data privacy. It uses a multi-stage pipeline combining deterministic tools and specialized ML models.

**Core Philosophy**: Human-in-the-Loop with maximum pre-analysis by deterministic tools before LLM judgment.

## Architecture

```
Ingest -> Embed -> Diff -> Evidence -> Verdict
```

Each stage saves intermediate results. Models are swapped explicitly between stages to manage GPU memory.

## Critical Constraints

### 1. Type Safety First

- All code MUST have complete type annotations
- Use `pydantic` for all data models
- Run `mypy --strict` before considering code complete
- Use `NDArray[np.float32]` for numpy arrays, not bare `np.ndarray`
- Unit test coverage: 100% (not 80%)

### 2. Two-Level Analysis: Sentences AND Words

- **Sentences** are for fast matching (LCS, similarity search)
- **Words** are the CORE of detailed analysis (what actually changed)
- Both levels get:
  - Content hashes (for fast change detection)
  - Dense vectors in sqlite-vec (for similarity search)
  - Full metadata (POS, dep, entities)
- **Aggregation**: Sentence vectors from word vectors (Dense=Mean, Sparse=Top-K)

### 2a. Jina v3 Task Selection (CRITICAL)

Problem in V2: All vectors too similar because same task was used everywhere.

**Solution - use different tasks:**
- `retrieval.passage` → for Storage/Index (broader vector space)
- `text-matching` → for Diff comparisons on-the-fly (optimized for similarity)

```python
# Storage (once, when ingesting)
vecs = encoder.encode_tokens_for_storage(text)  # retrieval.passage

# Diff comparison (on-the-fly)
vecs = encoder.encode_tokens_for_matching(text)  # text-matching
```

### 3. Model Memory Management

- **Never load multiple large models simultaneously** unless explicitly required
- Use `ModelManager.unload_all_except()` before loading a new heavy model
- Batch operations: collect all inputs for a model, run them together, then unload
- GPU memory is limited (assume 8GB unless told otherwise)

### 4. SpaCy Usage Pattern

SpaCy is used at TWO points:
1. **Sentence splitting** (ingest): Only `senter` pipe, fast
2. **Grammar checking** (analysis): Full parse (POS, dep, lemma)

The full parse data is ALSO used to annotate tokens for future NetworkX.

### 5. Data Structures for Future Graph Checks

Even though NetworkX integration is later, prepare data now:
- Always extract and store SpaCy dependency relations (`head_idx`, `dep`, `pos`, `lemma`)
- Always extract and store GLiNER entities with positions
- Store entity-to-sentence mappings for cross-reference checks

### 6. Sensitive Data Handling

- This system processes contracts - assume all data is sensitive
- **Never log full document content** - only hashes or truncated snippets
- Use content hashes for caching, not plaintext
- No external API calls except to local LLM server

## Code Style

### Imports

```python
# Standard library
from pathlib import Path
from typing import Optional, Literal

# Third-party
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field
import torch

# Local
from cg.models.document import SentenceInfo
```

### Pydantic Models

```python
class TokenInfo(BaseModel):
    """One word with all metadata."""
    text: str
    pos: str = ""  # Optional fields have defaults

    # Numpy arrays as bytes (not in JSON export)
    dense_vec: bytes = b""

    class Config:
        arbitrary_types_allowed = True

    def get_dense_vec(self) -> NDArray[np.float32]:
        """Deserialize on demand."""
        return np.frombuffer(self.dense_vec, dtype=np.float32)
```

### Error Handling

```python
# Be explicit about what can fail
def load_document(path: Path) -> DocumentInfo:
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if path.suffix.lower() not in [".pdf", ".docx", ".txt"]:
        raise ValueError(f"Unsupported format: {path.suffix}")

    # ... rest of implementation
```

### Logging

```python
import logging

logger = logging.getLogger(__name__)

# Good: Log events, not content
logger.info("Processing document: %s sentences", len(doc.sentences))

# Bad: Never do this
logger.debug("Document content: %s", doc.full_text)  # NEVER!
```

## Testing Requirements

### Unit Tests

- Mock all ML models
- Test edge cases: empty inputs, single-word sentences, unicode
- Test serialization round-trips for all Pydantic models

### Integration Tests

- Use PAWS-X for paraphrase detection validation
- Use XNLI for contradiction detection validation
- Tests requiring real models: mark with `@pytest.mark.integration`
- Environment variable `GUARDIAN_RUN_INTEGRATION_TESTS=1` to enable

## Key Files

| File | Purpose |
|------|---------|
| `models/document.py` | Document, Sentence, Token data structures |
| `models/evidence.py` | Evidence, Anomaly, Verdict structures |
| `models/config.py` | Settings, thresholds, paths |
| `embeddings/model_manager.py` | Central model loading/swapping |
| `analysis/evidence_collector.py` | Orchestrates all checks |
| `verdict/critic.py` | LLM-based final judgment |

## Common Tasks

### Adding a New Check

1. Create checker in `analysis/` (e.g., `new_checker.py`)
2. Follow the interface:
   ```python
   def check(
       self,
       sent_old: SentenceInfo,
       sent_new: SentenceInfo
   ) -> list[EvidenceItem]:
   ```
3. Register in `EvidenceCollector.__init__`
4. Add unit tests with mocked model
5. Update integration tests if needed

### Adding a New Model

1. Add path to `models/config.py` -> `ModelPaths`
2. Add enum value to `embeddings/model_manager.py` -> `ModelType`
3. Implement `_load_MODEL_TYPE()` in `ModelManager`
4. Consider memory footprint - document if model is "heavy"

### Modifying Prompts

- All LLM prompts live in `verdict/prompts.py`
- Test prompt changes against XNLI contradiction cases
- Document expected output format clearly

## Dependencies

Core:
- `pydantic>=2.0` - Data validation
- `torch` - ML backend
- `transformers` - Hugging Face models
- `spacy` - NLP pipeline (POS, Dependency, Sentence Boundary)
- `docling` - PDF/Docx parsing
- `docling-ibm-models` - SmolDocling VLM for better table/layout extraction
- `gliner` - Entity recognition
- `quantulum3` - Number/unit extraction
- `llama-cpp-python` - Local LLM (install with CUDA: `CMAKE_ARGS="-DGGML_CUDA=on"`)
- `sqlite-vec` - Vector search for sentences AND words

Dev:
- `ruff` - Linting/formatting
- `mypy` - Type checking
- `pytest` - Testing (100% coverage required)

## Known Limitations

1. **GLiNER German support**: Entity recognition quality varies for German
2. **Quantulum3 German**: Unit parsing may need manual additions for DE units
3. **SpaCy TRF model**: Slow, consider `de_core_news_lg` for faster iteration

## Checklist Before Committing

- [ ] `ruff check .` passes
- [ ] `mypy --strict` passes
- [ ] Unit tests pass
- [ ] No secrets/PII in code or logs
- [ ] Type annotations complete
- [ ] Docstrings for public functions
