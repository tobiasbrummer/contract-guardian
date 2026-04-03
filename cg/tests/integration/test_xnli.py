"""Integration tests for XNLI contradiction detection."""

import csv
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
XNLI_TEST = FIXTURES_DIR / "xnli" / "xnli.test.tsv"


def load_xnli_de(limit: int = 100) -> list[tuple[str, str, str]]:
    """Load XNLI German test data.

    Returns: [(premise, hypothesis, label), ...]
    Label: entailment, neutral, contradiction
    """
    if not XNLI_TEST.exists():
        pytest.skip(f"XNLI data not found: {XNLI_TEST}")

    data = []
    with open(XNLI_TEST, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row["language"] != "de":
                continue
            if len(data) >= limit:
                break
            data.append((row["sentence1"], row["sentence2"], row["gold_label"]))

    return data


@pytest.fixture
def xnli_data() -> list[tuple[str, str, str]]:
    """Load XNLI German test data."""
    return load_xnli_de(limit=100)


@pytest.mark.integration
class TestXNLIContradictionDetection:
    """Test contradiction detection using XNLI dataset.

    Contradictions should be detected by NLI checker.
    Entailments should NOT be flagged as contradictions.
    """

    def test_contradictions_detected(self, xnli_data: list[tuple[str, str, str]]) -> None:
        """Contradictions in XNLI should be detected."""
        pytest.importorskip("torch")

        from cg.analysis import NLIChecker
        from cg.embeddings import ModelManager
        from cg.models import Settings, SentenceInfo

        settings = Settings()
        manager = ModelManager(settings)
        nli = NLIChecker(manager, threshold=0.7)  # Lower threshold for recall

        contradictions = [
            (premise, hypothesis)
            for premise, hypothesis, label in xnli_data
            if label == "contradiction"
        ]

        if not contradictions:
            pytest.skip("No contradiction examples in sample")

        detected = 0
        total = min(len(contradictions), 30)

        for premise, hypothesis in contradictions[:total]:
            sent_old = SentenceInfo(idx=0, text=premise, char_offset=(0, len(premise)))
            sent_new = SentenceInfo(idx=0, text=hypothesis, char_offset=(0, len(hypothesis)))

            evidence = nli.check(sent_old, sent_new)

            has_contradiction = any(e.signal == "contradiction" for e in evidence)
            if has_contradiction:
                detected += 1

        # Should detect at least 70% of contradictions
        detection_rate = detected / total if total > 0 else 0
        assert detection_rate >= 0.7, (
            f"Contradiction detection rate too low: {detection_rate:.0%} "
            f"(detected {detected}/{total})"
        )

    def test_entailments_not_contradictions(
        self, xnli_data: list[tuple[str, str, str]]
    ) -> None:
        """Entailments should NOT be flagged as contradictions."""
        pytest.importorskip("torch")

        from cg.analysis import NLIChecker
        from cg.embeddings import ModelManager
        from cg.models import Settings, SentenceInfo

        settings = Settings()
        manager = ModelManager(settings)
        nli = NLIChecker(manager, threshold=0.8)

        entailments = [
            (premise, hypothesis)
            for premise, hypothesis, label in xnli_data
            if label == "entailment"
        ]

        if not entailments:
            pytest.skip("No entailment examples in sample")

        false_positives = 0
        total = min(len(entailments), 30)

        for premise, hypothesis in entailments[:total]:
            sent_old = SentenceInfo(idx=0, text=premise, char_offset=(0, len(premise)))
            sent_new = SentenceInfo(idx=0, text=hypothesis, char_offset=(0, len(hypothesis)))

            evidence = nli.check(sent_old, sent_new)

            has_contradiction = any(e.signal == "contradiction" for e in evidence)
            if has_contradiction:
                false_positives += 1

        # False positive rate should be < 15%
        fp_rate = false_positives / total if total > 0 else 0
        assert fp_rate < 0.15, (
            f"Too many entailments flagged as contradictions: {fp_rate:.0%} "
            f"({false_positives}/{total})"
        )

    def test_batch_nli_performance(self, xnli_data: list[tuple[str, str, str]]) -> None:
        """Test batch NLI processing."""
        pytest.importorskip("torch")

        from cg.analysis import NLIChecker
        from cg.embeddings import ModelManager
        from cg.models import Settings, SentenceInfo

        settings = Settings()
        manager = ModelManager(settings)
        nli = NLIChecker(manager, threshold=0.7)

        # Prepare batch
        pairs = []
        for premise, hypothesis, _ in xnli_data[:20]:
            sent_old = SentenceInfo(idx=0, text=premise, char_offset=(0, len(premise)))
            sent_new = SentenceInfo(idx=0, text=hypothesis, char_offset=(0, len(hypothesis)))
            pairs.append((sent_old, sent_new))

        # Batch check
        results = nli.batch_check(pairs)

        assert len(results) == len(pairs)
        # Each result should be a list of evidence items
        for result in results:
            assert isinstance(result, list)
