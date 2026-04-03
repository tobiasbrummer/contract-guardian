"""
GLiClass-based NLI checking (experimental replacement for mDeBERTa).

This module provides an alternative NLI implementation using GLiClass,
a zero-shot classification model with ModernBERT backbone.

Key Differences from mDeBERTa NLIChecker:
    - Single forward pass for all labels (more efficient)
    - 8192 token context (vs 512 for mDeBERTa)
    - Different architecture: treats NLI as classification task

Model Used:
    knowledgator/gliclass-modern-large-v2.0-init (ModernBERT backbone)

Usage:
    >>> checker = GLiClassChecker(threshold=0.5)
    >>> evidence = checker.check(sent_old, sent_new)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import torch

from cg.models.evidence import EvidenceItem

if TYPE_CHECKING:
    from cg.models.document import SentenceInfo

logger = logging.getLogger(__name__)

# NLI mode options
NLIModeType = Literal["label_classification", "hypothesis_scoring"]


class GLiClassChecker:
    """
    GLiClass-based NLI checking.

    Two modes available:
        - label_classification: Classify concatenated sentences into ent/neu/con
        - hypothesis_scoring: Score hypothesis given premise (entailment = high score)

    Attributes:
        model_name: HuggingFace model identifier
        threshold: Minimum probability to report finding
        mode: NLI interpretation mode
        device: Compute device (cuda/cpu)
    """

    LABELS = ["entailment", "neutral", "contradiction"]

    def __init__(
        self,
        model_name: str = "knowledgator/gliclass-modern-large-v2.0-init",
        threshold: float = 0.5,
        mode: NLIModeType = "label_classification",
        device: str | None = None,
    ) -> None:
        """
        Initialize GLiClass checker.

        Args:
            model_name: HuggingFace model identifier
            threshold: Minimum probability for classification
            mode: How to interpret NLI task
            device: Force specific device (auto-detect if None)
        """
        self.model_name = model_name
        self.threshold = threshold
        self.mode = mode
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._pipeline: object | None = None
        self._model: object | None = None
        self._tokenizer: object | None = None

    def _ensure_loaded(self) -> object:
        """Load model and create pipeline."""
        if self._pipeline is None:
            try:
                from gliclass import GLiClassModel, ZeroShotClassificationPipeline
                from transformers import AutoTokenizer
            except ImportError as e:
                raise ImportError(
                    "GLiClass not installed. Run: pip install gliclass"
                ) from e

            logger.info("Loading GLiClass model: %s", self.model_name)

            self._model = GLiClassModel.from_pretrained(self.model_name)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, add_prefix_space=True
            )
            self._pipeline = ZeroShotClassificationPipeline(
                self._model,
                self._tokenizer,
                classification_type="single-label",
                device=self.device,
            )

            logger.info("GLiClass loaded on %s", self.device)

        return self._pipeline

    def check(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> list[EvidenceItem]:
        """
        Check for logical relationship between sentences.

        Args:
            sent_old: Original sentence (premise)
            sent_new: Modified sentence (hypothesis)

        Returns:
            List of EvidenceItem with NLI classification
        """
        pipeline = self._ensure_loaded()

        if self.mode == "label_classification":
            return self._check_label_classification(pipeline, sent_old, sent_new)
        else:
            return self._check_hypothesis_scoring(pipeline, sent_old, sent_new)

    def _check_label_classification(
        self, pipeline: object, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> list[EvidenceItem]:
        """
        Mode 1: Classify concatenated sentences into NLI labels.

        Text format: "Premise: {old} Hypothesis: {new}"
        Labels: ["entailment", "neutral", "contradiction"]
        """
        text = f"Premise: {sent_old.text} Hypothesis: {sent_new.text}"
        labels = self.LABELS

        results = pipeline(text, labels, threshold=0.0)[0]  # type: ignore

        # Extract scores for each label
        scores = {r["label"]: r["score"] for r in results}

        entailment_prob = scores.get("entailment", 0.0)
        neutral_prob = scores.get("neutral", 0.0)
        contradiction_prob = scores.get("contradiction", 0.0)

        # Normalize if needed (GLiClass may not sum to 1)
        total = entailment_prob + neutral_prob + contradiction_prob
        if total > 0:
            entailment_prob /= total
            neutral_prob /= total
            contradiction_prob /= total

        # Determine dominant label
        max_prob = max(entailment_prob, neutral_prob, contradiction_prob)
        if max_prob == contradiction_prob:
            dominant_label = "contradiction"
        elif max_prob == entailment_prob:
            dominant_label = "entailment"
        else:
            dominant_label = "neutral"

        logger.debug(
            "GLiClass probs: ent=%.2f, neu=%.2f, con=%.2f",
            entailment_prob,
            neutral_prob,
            contradiction_prob,
        )

        return [
            EvidenceItem(
                source="nli",
                signal=dominant_label,
                value=max_prob,
                details=(
                    f"GLiClass: {dominant_label} ({max_prob:.0%}) "
                    f"[ent={entailment_prob:.0%}, neu={neutral_prob:.0%}, con={contradiction_prob:.0%}]"
                ),
            )
        ]

    def _check_hypothesis_scoring(
        self, pipeline: object, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> list[EvidenceItem]:
        """
        Mode 2: Score hypothesis as label given premise as text.

        High score = entailment, low score = contradiction/neutral
        """
        text = sent_old.text
        labels = [sent_new.text]

        results = pipeline(text, labels, threshold=0.0)[0]  # type: ignore

        if results:
            score = results[0]["score"]
        else:
            score = 0.0

        # Map score to NLI labels
        # High score (>0.7) = entailment
        # Low score (<0.3) = contradiction
        # Middle = neutral
        if score > 0.7:
            dominant_label = "entailment"
        elif score < 0.3:
            dominant_label = "contradiction"
        else:
            dominant_label = "neutral"

        logger.debug("GLiClass hypothesis score: %.2f -> %s", score, dominant_label)

        return [
            EvidenceItem(
                source="nli",
                signal=dominant_label,
                value=score,
                details=f"GLiClass hypothesis score: {score:.0%} -> {dominant_label}",
            )
        ]

    def check_bidirectional(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> list[EvidenceItem]:
        """Check NLI in both directions."""
        results = self.check(sent_old, sent_new)

        reverse_results = self.check(sent_new, sent_old)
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
        Batch NLI for multiple sentence pairs.

        Note: GLiClass pipeline handles batching internally,
        but we process one at a time for now to match interface.

        Args:
            pairs: List of (old_sentence, new_sentence) tuples

        Returns:
            List of evidence lists, one per input pair
        """
        return [self.check(old, new) for old, new in pairs]

    def unload(self) -> None:
        """Free GPU memory."""
        self._pipeline = None
        self._model = None
        self._tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
