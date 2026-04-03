"""
FastAPI routes for Contract Guardian.

This module implements the REST API for Contract Guardian, providing endpoints
for document management and change analysis.

Endpoints:
    GET  /health         - Health check
    POST /upload         - Upload and index a document
    POST /analyze        - Compare two documents for changes
    POST /query          - Search for sentences in a document
    GET  /documents/{id} - Get document by ID
    DELETE /documents/{id} - Delete document

Request Flow (analyze):
    1. Parse/retrieve documents (inline text or from database)
    2. Run SentenceDiffer to match sentences
    3. Run EvidenceCollector on changed pairs
    4. Optionally run LLMCritic for verdicts
    5. Return AnalysisResult with all findings

Example Usage:
    # Start server
    uvicorn cg.api.routes:app --reload

    # Upload document
    curl -X POST "http://localhost:8000/upload" -F "file=@contract.pdf"

    # Analyze changes
    curl -X POST "http://localhost:8000/analyze" \\
      -H "Content-Type: application/json" \\
      -d '{"text_old": "...", "text_new": "..."}'

    # Query document
    curl -X POST "http://localhost:8000/query" \\
      -H "Content-Type: application/json" \\
      -d '{"document_id": "...", "query": "Kündigungsfrist"}'
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from cg.analysis import (
    EntityChecker,
    EvidenceCollector,
    GrammarChecker,
    NLIChecker,
    QuantityChecker,
    SentenceDiffer,
)
from cg.api.dependencies import (
    get_dense_encoder,
    get_model_manager,
    get_repository,
    get_settings,
    get_vector_store,
)
from cg.embeddings import DenseEncoder, ModelManager
from cg.ingest import DocumentParser, SentenceSplitter, hash_sentence
from cg.models import (
    AnalysisResult,
    DocumentInfo,
    SentenceEvidence,
    SentenceInfo,
    Settings,
)
from cg.storage import DocumentRepository, VectorStore
from cg.verdict import LLMCritic

app = FastAPI(
    title="Contract Guardian API",
    description="Local-first contract change analysis",
    version="0.1.0",
)


# === Request/Response Models ===


class UploadResponse(BaseModel):
    """Response for document upload."""

    document_id: str
    filename: str
    sentences: int


class AnalyzeRequest(BaseModel):
    """
    Request for document analysis.

    Provide either:
    - text_old + text_new: Inline text comparison
    - document_old_id + document_new_id: Compare stored documents
    """

    text_old: str | None = None
    text_new: str | None = None
    document_old_id: str | None = None
    document_new_id: str | None = None
    skip_llm: bool = Field(default=False, description="Skip LLM verdict")


class AnalyzeResponse(BaseModel):
    """Response for document analysis."""

    analysis_id: str
    result: AnalysisResult


class QueryRequest(BaseModel):
    """Request for document query."""

    query: str
    document_id: str


class QueryResponse(BaseModel):
    """Response for document query."""

    matches: list[dict[str, object]]
    query: str


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str


# === Routes ===


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok", version="0.1.0")


@app.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    repository: DocumentRepository = Depends(get_repository),
) -> UploadResponse:
    """Upload and index a document."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename required")

    # Save to temp file
    suffix = Path(file.filename).suffix
    with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        # Parse document
        parser = DocumentParser()
        text = parser.parse(tmp_path)

        # Split into sentences
        splitter = SentenceSplitter()
        sentences = splitter.split(text)

        # Build document
        doc_id = str(uuid.uuid4())
        doc = DocumentInfo(
            id=doc_id,
            source_path=file.filename,
            full_text=text,
            created_at=datetime.now().isoformat(),
            sentences=[
                SentenceInfo(
                    idx=i,
                    text=sent_text,
                    char_offset=(start, end),
                    content_hash=hash_sentence(sent_text),
                )
                for i, (sent_text, start, end) in enumerate(sentences)
            ],
        )

        # Save to database
        await repository.save_document(doc)

        return UploadResponse(
            document_id=doc_id,
            filename=file.filename,
            sentences=len(doc.sentences),
        )

    finally:
        # Cleanup temp file
        tmp_path.unlink(missing_ok=True)


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    request: AnalyzeRequest,
    settings: Settings = Depends(get_settings),
    repository: DocumentRepository = Depends(get_repository),
    manager: ModelManager = Depends(get_model_manager),
    dense_encoder: DenseEncoder = Depends(get_dense_encoder),
) -> AnalyzeResponse:
    """Analyze changes between two documents."""
    # Get documents
    if request.text_old and request.text_new:
        # Inline text
        splitter = SentenceSplitter()

        sents_old = splitter.split(request.text_old)
        sents_new = splitter.split(request.text_new)

        doc_old = DocumentInfo(
            id="inline-old",
            full_text=request.text_old,
            sentences=[
                SentenceInfo(
                    idx=i,
                    text=text,
                    char_offset=(start, end),
                    content_hash=hash_sentence(text),
                )
                for i, (text, start, end) in enumerate(sents_old)
            ],
        )

        doc_new = DocumentInfo(
            id="inline-new",
            full_text=request.text_new,
            sentences=[
                SentenceInfo(
                    idx=i,
                    text=text,
                    char_offset=(start, end),
                    content_hash=hash_sentence(text),
                )
                for i, (text, start, end) in enumerate(sents_new)
            ],
        )

    elif request.document_old_id and request.document_new_id:
        # From database
        doc_old = await repository.get_document(request.document_old_id)
        doc_new = await repository.get_document(request.document_new_id)

        if not doc_old:
            raise HTTPException(status_code=404, detail="Old document not found")
        if not doc_new:
            raise HTTPException(status_code=404, detail="New document not found")

    else:
        raise HTTPException(
            status_code=400,
            detail="Provide either text_old/text_new or document_old_id/document_new_id",
        )

    # Diff documents
    differ = SentenceDiffer(dense_encoder)
    diff_result = differ.diff_documents(doc_old, doc_new)

    # Collect evidence for changed sentences
    changed_matches = [m for m in diff_result.matched if m.match_type != "exact"]
    evidences: list[SentenceEvidence] = []

    if changed_matches:
        collector = EvidenceCollector(
            nli_checker=NLIChecker(manager),
            quantity_checker=QuantityChecker(),
            entity_checker=EntityChecker(manager),
            grammar_checker=GrammarChecker(manager),
        )

        for match in changed_matches:
            sent_old = doc_old.sentences[match.old_idx]
            sent_new = doc_new.sentences[match.new_idx]
            evidence = collector.collect_evidence(sent_old, sent_new, match.score)
            evidences.append(evidence)

    # LLM verdicts
    verdicts = []
    if not request.skip_llm and settings.llm_model_path:
        critic = LLMCritic(manager)
        for ev in evidences:
            verdict = critic.evaluate(ev)
            verdicts.append(verdict)

    # Build result
    analysis_id = str(uuid.uuid4())
    result = AnalysisResult(
        document_old_id=doc_old.id,
        document_new_id=doc_new.id,
        analyzed_at=datetime.now().isoformat(),
        total_sentences_old=len(doc_old.sentences),
        total_sentences_new=len(doc_new.sentences),
        matched_sentences=len(diff_result.matched),
        sentence_matches=evidences,
        missing_sentences=diff_result.missing,
        added_sentences=diff_result.added,
        verdicts=verdicts,
        contradiction_count=sum(1 for v in verdicts if v.change_type.value == "contradiction"),
        modification_count=sum(1 for v in verdicts if v.change_type.value == "modification"),
        paraphrase_count=sum(1 for v in verdicts if v.change_type.value == "paraphrase"),
        trivial_count=sum(1 for v in verdicts if v.change_type.value == "trivial"),
    )

    return AnalyzeResponse(analysis_id=analysis_id, result=result)


@app.post("/query", response_model=QueryResponse)
async def query_document(
    request: QueryRequest,
    repository: DocumentRepository = Depends(get_repository),
    vector_store: VectorStore = Depends(get_vector_store),
    dense_encoder: DenseEncoder = Depends(get_dense_encoder),
) -> QueryResponse:
    """Query a document for matching sentences."""
    doc = await repository.get_document(request.document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # Encode query
    tokens = dense_encoder.encode_tokens_for_matching(request.query)
    if not tokens:
        return QueryResponse(matches=[], query=request.query)

    token_vecs = [t[3] for t in tokens]
    query_vec = dense_encoder.aggregate_to_sentence(token_vecs)

    # Search in document sentences
    matches: list[dict[str, object]] = []

    for sent in doc.sentences:
        if not sent.dense_vec:
            continue

        sent_vec = sent.get_dense_vec()
        import numpy as np

        score = float(np.dot(query_vec, sent_vec))

        if score >= 0.5:  # Threshold
            matches.append({
                "sentence_idx": sent.idx,
                "text": sent.text,
                "score": score,
            })

    # Sort by score
    matches.sort(key=lambda x: x["score"], reverse=True)  # type: ignore

    return QueryResponse(matches=matches[:10], query=request.query)


@app.get("/documents/{document_id}")
async def get_document(
    document_id: str,
    repository: DocumentRepository = Depends(get_repository),
) -> DocumentInfo:
    """Get document by ID."""
    doc = await repository.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@app.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    repository: DocumentRepository = Depends(get_repository),
) -> dict[str, str]:
    """Delete document by ID."""
    deleted = await repository.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "deleted", "document_id": document_id}
