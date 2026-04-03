"""Integration test for full pipeline with AGB document."""

from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
AGB_PDF = FIXTURES_DIR / "agb.pdf"


@pytest.mark.integration
class TestFullPipeline:
    """Test full pipeline with real document."""

    def test_ingest_agb_pdf(self) -> None:
        """Test ingesting AGB PDF document."""
        if not AGB_PDF.exists():
            pytest.skip(f"AGB PDF not found: {AGB_PDF}")

        from cg.ingest import DoclingParser

        # Parse PDF
        parser = DoclingParser(use_vlm=False)  # Faster without VLM
        text = parser.parse(AGB_PDF)

        assert len(text) > 100, "PDF should contain substantial text"
        assert "AGB" in text or "Allgemein" in text or "§" in text, "Should contain contract terms"

    def test_embed_sentences(self) -> None:
        """Test embedding sentences from AGB."""
        pytest.importorskip("torch")

        if not AGB_PDF.exists():
            pytest.skip(f"AGB PDF not found: {AGB_PDF}")

        from cg.embeddings import DenseEncoder, ModelManager
        from cg.ingest import DoclingParser
        from cg.models import Settings

        settings = Settings()
        manager = ModelManager(settings)
        encoder = DenseEncoder(manager)

        # Parse document
        parser = DoclingParser(use_vlm=False)
        text = parser.parse(AGB_PDF)

        # Take first 500 chars as sample
        sample_text = text[:500]

        # Embed sample
        tokens = encoder.encode_tokens_for_storage(sample_text)

        assert len(tokens) > 0, "Should have tokens"

        for word, start, end, vec in tokens[:10]:
            assert vec.shape[0] == 1024, "Jina v3 should produce 1024-dim vectors"
            assert vec.dtype.name == "float32"

        # Aggregate to sentence
        token_vecs = [t[3] for t in tokens]
        sent_vec = encoder.aggregate_to_sentence(token_vecs)

        assert sent_vec.shape[0] == 1024

    def test_quantity_detection_in_agb(self) -> None:
        """Test quantity detection in AGB text."""
        if not AGB_PDF.exists():
            pytest.skip(f"AGB PDF not found: {AGB_PDF}")

        from cg.analysis import QuantityChecker
        from cg.ingest import DoclingParser

        parser = DoclingParser(use_vlm=False)
        text = parser.parse(AGB_PDF)

        checker = QuantityChecker()
        quantities = checker.extract_quantities(text)

        # AGB should contain some quantities (dates, prices, percentages)
        # This is a soft check - depends on AGB content
        print(f"Found {len(quantities)} quantities in AGB")

        for q in quantities[:10]:
            print(f"  - {q['surface']}: {q['value']} {q['unit']}")
