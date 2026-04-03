"""
mDeBERTa-based NLI checking (Entailment/Contradiction).

This module provides Natural Language Inference to detect logical relationships
between sentence pairs. It's critical for identifying contradictions where
contract terms have been reversed or negated.

Model Used:
    MoritzLaworski/mDeBERTa-v3-base-mnli-xnli (multilingual DeBERTa)
    - Supports German, English, and 13 other languages
    - Fine-tuned on MNLI and XNLI datasets
    - Output: 3-class classification (entailment, neutral, contradiction)

NLI Labels:
    - entailment: New sentence follows logically from old
    - neutral: Sentences are unrelated or independent
    - contradiction: Sentences make incompatible claims

Usage in Pipeline:
    NLI is run on matched sentence pairs to detect semantic contradictions
    that wouldn't be caught by simple text diff. For example:
    - Old: "Der Mieter darf Haustiere halten."
    - New: "Der Mieter darf keine Haustiere halten."
    → Detected as contradiction despite high word overlap

Bidirectional Checking:
    check_bidirectional() runs NLI in both directions because some
    contradictions are only detected one way due to asymmetric entailment.

Example:
    >>> checker = NLIChecker(manager, threshold=0.8)
    >>> evidence = checker.check(sent_old, sent_new)
    >>> for item in evidence:
    ...     if item.signal == "contradiction":
    ...         print(f"Contradiction detected: {item.value:.0%}")
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from cg.embeddings.model_manager import ModelManager, ModelType
from cg.models.evidence import EvidenceItem

if TYPE_CHECKING:
    from cg.models.document import SentenceInfo

logger = logging.getLogger(__name__)


class NLIChecker:
    """
    mDeBERTa-based NLI checking (Entailment/Contradiction).

    Uses multilingual DeBERTa model to classify logical relationship
    between sentence pairs. Primary use is detecting contradictions
    in contract changes.

    Label Indices:
        0: entailment
        1: neutral
        2: contradiction

    Attributes:
        manager: ModelManager for lazy loading and device management
        threshold: Minimum probability to report a finding (default 0.8)
        _tokenizer: Cached tokenizer (lazy loaded)
        _model: Cached model (lazy loaded)

    Example:
        >>> checker = NLIChecker(manager, threshold=0.8)
        >>>
        >>> # Single check
        >>> results = checker.check(sent_old, sent_new)
        >>>
        >>> # Bidirectional (catches more contradictions)
        >>> results = checker.check_bidirectional(sent_old, sent_new)
        >>>
        >>> # Batch processing (more efficient)
        >>> all_results = checker.batch_check(pairs)
    """

    LABELS = ["entailment", "neutral", "contradiction"]

    def __init__(self, manager: ModelManager, threshold: float = 0.8) -> None:
        """
        Initialize NLI checker.

        Args:
            manager: ModelManager for model loading and device selection
            threshold: Minimum probability to report finding (0.0-1.0)
        """
        self.manager = manager
        self.threshold = threshold
        self._tokenizer: object | None = None
        self._model: object | None = None

    def _ensure_loaded(self) -> tuple[object, object]:
        """
        Ensure model is loaded via ModelManager.

        Returns:
            Tuple of (tokenizer, model) ready for inference
        """
        if self._model is None:
            data = self.manager.load(ModelType.NLI)
            self._tokenizer = data["tokenizer"]
            self._model = data["model"]
        return self._tokenizer, self._model  # type: ignore

    def check(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> list[EvidenceItem]:
        """
        Check for logical contradiction or entailment.

        Runs NLI with old sentence as premise, new as hypothesis.

        Args:
            sent_old: Original sentence (premise)
            sent_new: Modified sentence (hypothesis)

        Returns:
            List of EvidenceItem if contradiction/entailment exceeds threshold
        """
        tokenizer, model = self._ensure_loaded()

        # Tokenize premise (old) + hypothesis (new)
        inputs = tokenizer(  # type: ignore
            sent_old.text,
            sent_new.text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        inputs = {k: v.to(self.manager.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)  # type: ignore
            probs = torch.softmax(outputs.logits, dim=-1)[0]

        results: list[EvidenceItem] = []

        entailment_prob = float(probs[0].item())
        neutral_prob = float(probs[1].item())
        contradiction_prob = float(probs[2].item())

        # Log all probabilities for debugging
        logger.debug(
            "NLI probs: ent=%.2f, neu=%.2f, con=%.2f",
            entailment_prob,
            neutral_prob,
            contradiction_prob,
        )

        # Determine the dominant NLI label
        max_prob = max(entailment_prob, neutral_prob, contradiction_prob)
        if max_prob == contradiction_prob:
            dominant_label = "contradiction"
        elif max_prob == entailment_prob:
            dominant_label = "entailment"
        else:
            dominant_label = "neutral"

        # ALWAYS add NLI result as evidence - the LLM needs this information!
        # Even neutral/low-confidence results are informative.
        results.append(
            EvidenceItem(
                source="nli",
                signal=dominant_label,
                value=max_prob,
                details=(
                    f"NLI: {dominant_label} ({max_prob:.0%}) "
                    f"[ent={entailment_prob:.0%}, neu={neutral_prob:.0%}, con={contradiction_prob:.0%}]"
                ),
            )
        )

        # Add additional high-confidence signals if they exceed threshold
        if contradiction_prob > self.threshold and dominant_label != "contradiction":
            results.append(
                EvidenceItem(
                    source="nli",
                    signal="contradiction",
                    value=contradiction_prob,
                    details=f"NLI Contradiction signal: {contradiction_prob:.0%}",
                )
            )

        return results

    def check_bidirectional(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> list[EvidenceItem]:
        """
        Check NLI in both directions.

        Sometimes contradiction is only detected in one direction due to
        asymmetric entailment. Running both directions catches more cases.

        Args:
            sent_old: Original sentence
            sent_new: Modified sentence

        Returns:
            Combined evidence from both directions (duplicates removed)
        """
        results = self.check(sent_old, sent_new)

        # Check reverse direction
        reverse_results = self.check(sent_new, sent_old)

        # Merge results, avoiding duplicates
        seen_signals = {(r.source, r.signal) for r in results}
        for r in reverse_results:
            if (r.source, r.signal) not in seen_signals:
                r.details += " (reverse)"
                results.append(r)

        return results

    def batch_check(
        self, pairs: list[tuple[SentenceInfo, SentenceInfo]]
    ) -> list[list[EvidenceItem]]:
        """
        Batch NLI for efficiency with multiple sentence pairs.

        More efficient than individual checks - uses single forward pass
        with batched inputs.

        Args:
            pairs: List of (old_sentence, new_sentence) tuples

        Returns:
            List of evidence lists, one per input pair
        """
        if not pairs:
            return []

        tokenizer, model = self._ensure_loaded()

        # Batch tokenization
        texts_a = [p[0].text for p in pairs]
        texts_b = [p[1].text for p in pairs]

        inputs = tokenizer(  # type: ignore
            texts_a,
            texts_b,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self.manager.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)  # type: ignore
            all_probs = torch.softmax(outputs.logits, dim=-1)

        results: list[list[EvidenceItem]] = []

        for probs in all_probs:
            items: list[EvidenceItem] = []
            entailment_prob = float(probs[0].item())
            neutral_prob = float(probs[1].item())
            contradiction_prob = float(probs[2].item())

            # Determine dominant label
            max_prob = max(entailment_prob, neutral_prob, contradiction_prob)
            if max_prob == contradiction_prob:
                dominant_label = "contradiction"
            elif max_prob == entailment_prob:
                dominant_label = "entailment"
            else:
                dominant_label = "neutral"

            # ALWAYS add NLI result
            items.append(
                EvidenceItem(
                    source="nli",
                    signal=dominant_label,
                    value=max_prob,
                    details=(
                        f"NLI: {dominant_label} ({max_prob:.0%}) "
                        f"[ent={entailment_prob:.0%}, neu={neutral_prob:.0%}, con={contradiction_prob:.0%}]"
                    ),
                )
            )

            # Add additional high-confidence contradiction signal
            if contradiction_prob > self.threshold and dominant_label != "contradiction":
                items.append(
                    EvidenceItem(
                        source="nli",
                        signal="contradiction",
                        value=contradiction_prob,
                        details=f"NLI Contradiction signal: {contradiction_prob:.0%}",
                    )
                )

            results.append(items)

        return results

    def unload(self) -> None:
        """
        Unload model to free GPU/CPU memory.

        Clears local references and notifies ModelManager to release resources.
        """
        self._tokenizer = None
        self._model = None
        self.manager.unload(ModelType.NLI)
