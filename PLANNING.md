# Contract Guardian - Transformers-Migration Planning

+doc:planning +project:contract-guardian

## Aktueller Stand (2026-01-11)

Branch: `transformers-only`

### Entscheidung: Option B - Modelle zuerst verbessern

Fokus auf **Analyse-Qualitat** vor Architektur-Migration (Haystack kommt spater).

## Problemanalyse

### Hauptproblem: NLI-Zuverlassigkeit

- Aktuell: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (Cross-Encoder)
- Problem: Nicht 100% zuverlassig bei Contradiction Detection
- Lokal: Muss auf 8GB GPU laufen

### Sekundare Probleme

1. **Dense Vectors** (Jina v3) helfen aktuell nicht bei der Analyse
2. **Entity Detection** (GLiNER2 + SpaCy Fallback) - Kombination funktioniert, aber nicht optimal
3. **Lange Dokumente** (10+ Seiten) - Jina v3 kann 8192 Token, kein akutes Problem

## Geplante Verbesserungen

### Phase 1: Embedding-Experiment (KV-Embedding)

**Paper:** arXiv:2601.01046v1 - "KV-Embedding: Training-free Text Embedding via Internal KV Re-routing"

**Idee:** Qwen3-8B (bereits fur Verdict geladen) auch fur Embeddings nutzen

- Training-free: Keine Finetuning notig
- Prompt-steuerbar: Vektorraum per Prompt beeinflussbar
- GPU-Sharing: Ein Modell statt zwei (Jina + LLM)

**Implementierung:**
- KV-States des letzten Tokens als Prefix re-routen
- Layer-Selektion via Intrinsic Dimensionality
- Hybrid Pooling (Last-Token + Mean)

**Zu testen:**
- Ob Qwen3-8B-Embeddings besser fur Satz-Matching sind als Jina v3
- Ob Prompt-Steering ("Fokus auf juristische Anderungen") hilft

### Phase 2: NLI-Ersatz (GLiClass)

**Paper:** "GLiClass: Generalist Lightweight Model for Sequence Classification"

**Idee:** GLiClass statt mDeBERTa fur Zero-Shot Classification

- Single Forward Pass (statt N Durchlaufe fur N Labels)
- Ahnliche Genauigkeit wie Cross-Encoder
- ModernBERT-Backbone (8192 Token Kontext)

**Modell-Kandidaten:**
- `knowledgator/gliclass-modern-base-v2.0-init`
- `knowledgator/gliclass-modern-base-v3.0`

### Phase 3: Entity-Verbesserung (SpanMarker)

**Idee:** SpanMarker zusatzlich zu GLiNER2 fur verschachtelte deutsche Entities

- State-of-the-Art auf GermEval 2014
- Span-basiert statt Token-basiert (bessere Boundary Detection)
- Komplementar zu GLiNER2 (supervised vs. zero-shot)

**Modell-Kandidaten:**
- `tomaarsen/span-marker-xlm-roberta-large-germeval14`

## Architektur-Kontext (fur spater)

### Aktuelle Pipeline

```
Ingest -> Embed (Jina v3) -> Diff (Similarity) -> Evidence (5 Checker) -> Verdict (Qwen3 + outlines)
                                                       |
                                 NLI (mDeBERTa) + Entity (GLiNER2) + Grammar (SpaCy)
                                                + Quantity + Sparse (SPLADE)
```

### Relevante Dateien

| Datei | Zweck |
|-------|-------|
| `cg/verdict/critic_transformers.py` | Qwen3 + outlines Verdict-Generation |
| `cg/embeddings/model_manager.py` | Zentrale Modell-Verwaltung |
| `cg/models/config.py` | Settings (ModelPaths, LLMConfig) |
| `cg/analysis/evidence_collector.py` | Orchestriert alle Checker |
| `cg/analysis/nli_checker.py` | mDeBERTa NLI |
| `cg/analysis/entity_checker.py` | GLiNER2 + SpaCy Fallback |

### Haystack (fur spater)

- Interessant fur RAG-Pipeline und Orchestrierung
- Docs in `haystack_docs/`
- Custom Components moglich (`@component` Decorator)
- Erst relevant, wenn Modell-Entscheidungen feststehen

## Referenzen

- KV-Embedding Paper: arXiv:2601.01046v1
- NLP-Tools Alternativen: `NLP-Tools und Modelle Alternativen.pdf`
- ModernGBERT: 8192 Token Kontext, deutsch-optimiert
- GLiClass: Zero-Shot Classification ohne Cross-Encoder-Overhead
- SpanMarker: Span-basierte NER fur verschachtelte Entities
