"""Tests for Pydantic models."""

import numpy as np
import pytest

from cg.models import (
    AnalysisResult,
    ChangeType,
    ChangeVerdict,
    DocumentInfo,
    EntityInfo,
    EvidenceItem,
    SentenceEvidence,
    SentenceInfo,
    Settings,
    TokenInfo,
)


class TestTokenInfo:
    """Tests for TokenInfo model."""

    def test_create_minimal(self) -> None:
        token = TokenInfo(
            text="hello",
            original_text="Hello",
            char_offset=(0, 5),
            global_idx=0,
            sentence_idx=0,
            in_sentence_idx=0,
        )
        assert token.text == "hello"
        assert token.pos == ""

    def test_dense_vec_roundtrip(self) -> None:
        token = TokenInfo(
            text="hello",
            original_text="Hello",
            char_offset=(0, 5),
            global_idx=0,
            sentence_idx=0,
            in_sentence_idx=0,
        )

        # Set vector
        vec = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        token.set_dense_vec(vec)

        # Get vector back
        retrieved = token.get_dense_vec()
        np.testing.assert_array_almost_equal(vec, retrieved)

    def test_dense_vec_not_set(self) -> None:
        token = TokenInfo(
            text="hello",
            original_text="Hello",
            char_offset=(0, 5),
            global_idx=0,
            sentence_idx=0,
            in_sentence_idx=0,
        )

        with pytest.raises(ValueError, match="Dense vector not set"):
            token.get_dense_vec()


class TestSentenceInfo:
    """Tests for SentenceInfo model."""

    def test_create_minimal(self) -> None:
        sent = SentenceInfo(
            idx=0,
            text="Hello world.",
            char_offset=(0, 12),
        )
        assert sent.idx == 0
        assert sent.tokens == []
        assert sent.entities == []

    def test_with_entities(self) -> None:
        sent = SentenceInfo(
            idx=0,
            text="Max works at ACME.",
            char_offset=(0, 18),
            entities=[
                EntityInfo(text="Max", ent_type="person", start=0, end=3),
                EntityInfo(text="ACME", ent_type="organization", start=13, end=17),
            ],
        )
        assert len(sent.entities) == 2
        assert sent.entities[0].ent_type == "person"


class TestDocumentInfo:
    """Tests for DocumentInfo model."""

    def test_create_minimal(self) -> None:
        doc = DocumentInfo(
            id="test-doc",
            full_text="Hello world.",
        )
        assert doc.id == "test-doc"
        assert doc.source_type == "text"

    def test_with_sentences(self) -> None:
        doc = DocumentInfo(
            id="test-doc",
            full_text="First. Second.",
            sentences=[
                SentenceInfo(idx=0, text="First.", char_offset=(0, 6)),
                SentenceInfo(idx=1, text="Second.", char_offset=(7, 14)),
            ],
        )
        assert len(doc.sentences) == 2

    def test_serialization_roundtrip(self) -> None:
        doc = DocumentInfo(
            id="test-doc",
            full_text="Test.",
            source_type="pdf",
        )
        json_str = doc.model_dump_json()
        restored = DocumentInfo.model_validate_json(json_str)
        assert restored.id == doc.id
        assert restored.source_type == doc.source_type


class TestEvidenceModels:
    """Tests for evidence models."""

    def test_evidence_item(self) -> None:
        item = EvidenceItem(
            source="nli",
            signal="contradiction",
            value=0.95,
            details="NLI Contradiction: 95%",
        )
        assert item.source == "nli"
        assert item.value == 0.95

    def test_sentence_evidence(self) -> None:
        evidence = SentenceEvidence(
            old_sentence_idx=0,
            new_sentence_idx=0,
            dense_score=0.85,
            text_old="Original text.",
            text_new="Modified text.",
            items=[
                EvidenceItem(source="nli", signal="contradiction", value=0.9),
            ],
            has_contradiction=True,
        )
        assert evidence.has_contradiction
        assert len(evidence.items) == 1

    def test_change_verdict(self) -> None:
        verdict = ChangeVerdict(
            change_type=ChangeType.CRITICAL,
            risk_score=0.95,
            explanation="Negation removed",
        )
        assert verdict.change_type == ChangeType.CRITICAL
        assert verdict.risk_score == 0.95


class TestAnalysisResult:
    """Tests for AnalysisResult model."""

    def test_create_minimal(self) -> None:
        result = AnalysisResult(
            document_old_id="old",
            document_new_id="new",
            analyzed_at="2024-01-01T00:00:00",
            total_sentences_old=10,
            total_sentences_new=11,
            matched_sentences=9,
        )
        assert result.total_sentences_old == 10

    def test_serialization_roundtrip(self) -> None:
        result = AnalysisResult(
            document_old_id="old",
            document_new_id="new",
            analyzed_at="2024-01-01T00:00:00",
            total_sentences_old=10,
            total_sentences_new=10,
            matched_sentences=10,
            critical_count=1,
        )
        json_str = result.model_dump_json()
        restored = AnalysisResult.model_validate_json(json_str)
        assert restored.critical_count == 1


class TestSettings:
    """Tests for Settings model."""

    def test_defaults(self) -> None:
        settings = Settings()
        assert settings.hardware.device == "auto"
        assert settings.thresholds.sentence_match_min == 0.4

    def test_model_paths(self) -> None:
        settings = Settings()
        assert "jina" in settings.models.dense
        assert "mDeBERTa" in settings.models.nli
