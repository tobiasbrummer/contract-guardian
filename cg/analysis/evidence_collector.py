"""
Evidence collector orchestrating all checks.

This module is the central orchestrator for the analysis pipeline. It runs
all available checkers (NLI, Quantity, Entity, Grammar) on sentence pairs
and aggregates their findings into SentenceEvidence objects.

Pipeline Flow:
    1. Receive matched sentence pair + similarity score
    2. Run each available checker (with error handling)
    3. Aggregate results into SentenceEvidence
    4. Set convenience flags (has_contradiction, has_entity_change, etc.)

Checker Integration:
    - NLI: Contradiction/entailment detection (batched for efficiency)
    - Quantity: Number/unit change detection
    - Entity: Named entity change detection
    - Grammar: Modal verb, negation, voice change detection

Error Handling:
    Each checker is wrapped in try/except - failures are logged but don't
    stop the pipeline. This ensures partial results even if one model fails.

Batching:
    collect_batch() provides efficient processing for multiple pairs:
    - NLI uses batched inference (single forward pass)
    - Other checkers run individually (not easily batchable)

Example:
    >>> collector = EvidenceCollector(
    ...     nli_checker=nli,
    ...     quantity_checker=qty,
    ...     entity_checker=ent,
    ...     grammar_checker=gram
    ... )
    >>> evidence = collector.collect_evidence(sent_old, sent_new, 0.85)
    >>> if evidence.has_contradiction:
    ...     print("Warning: Logical contradiction detected!")
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from cg.models.evidence import (
    DenseFindings,
    EvidenceItem,
    SentenceEvidence,
)

if TYPE_CHECKING:
    from cg.analysis.entity_checker import EntityChecker
    from cg.analysis.entity_position_checker import EntityPositionChecker
    from cg.analysis.grammar_checker import GrammarChecker
    from cg.analysis.nli_checker import NLIChecker
    from cg.analysis.quantity_checker import QuantityChecker
    from cg.analysis.sparse_checker import SparseChecker
    from cg.embeddings import DenseEncoder
    from cg.models.document import SentenceInfo

logger = logging.getLogger(__name__)


class EvidenceCollector:
    """
    Collect all evidence for changes between sentence pairs.

    Orchestrates multiple checkers and aggregates their findings.
    All checkers are optional - collector works with any subset.

    Attributes:
        nli: NLI checker for contradiction detection (optional)
        quantity: Quantity checker for number/unit changes (optional)
        entity: Entity checker for named entity changes (optional)
        grammar: Grammar checker for linguistic changes (optional)

    Example:
        >>> collector = EvidenceCollector(nli_checker=nli, entity_checker=ent)
        >>>
        >>> # Single pair
        >>> evidence = collector.collect_evidence(old, new, score)
        >>>
        >>> # Batch processing
        >>> all_evidence = collector.collect_batch([
        ...     (old1, new1, score1),
        ...     (old2, new2, score2),
        ... ])
    """

    def __init__(
        self,
        nli_checker: "NLIChecker | None" = None,
        quantity_checker: "QuantityChecker | None" = None,
        entity_checker: "EntityChecker | None" = None,
        entity_position_checker: "EntityPositionChecker | None" = None,
        grammar_checker: "GrammarChecker | None" = None,
        sparse_checker: "SparseChecker | None" = None,
        dense_encoder: "DenseEncoder | None" = None,
    ) -> None:
        """
        Initialize evidence collector with available checkers.

        All checkers are optional - pass None for any you don't want to use.

        Args:
            nli_checker: NLI contradiction detector
            quantity_checker: Number/unit change detector
            entity_checker: Named entity change detector (GLiNER-based)
            entity_position_checker: Entity position/swap detector (LCS-diff based)
            grammar_checker: Grammar change detector
            sparse_checker: Sparse keyword overlap checker
            dense_encoder: Dense encoder for semantic similarity
        """
        self.nli = nli_checker
        self.quantity = quantity_checker
        self.entity = entity_checker
        self.entity_position = entity_position_checker
        self.grammar = grammar_checker
        self.sparse = sparse_checker
        self.dense_encoder = dense_encoder

    def collect_evidence(
        self,
        sent_old: "SentenceInfo",
        sent_new: "SentenceInfo",
        dense_score: float,
    ) -> SentenceEvidence:
        """
        Run all checks and collect results for a sentence pair.

        Args:
            sent_old: Original sentence
            sent_new: Modified sentence
            dense_score: Semantic similarity score from dense encoder

        Returns:
            SentenceEvidence with all collected evidence items, flags,
            and structured findings for prompt verbalization
        """
        evidence = SentenceEvidence(
            old_sentence_idx=sent_old.idx,
            new_sentence_idx=sent_new.idx,
            dense_score=dense_score,
            text_old=sent_old.text,
            text_new=sent_new.text,
        )

        # Run all available checks - both items and structured findings
        if self.nli:
            try:
                nli_items = self.nli.check(sent_old, sent_new)
                evidence.items.extend(nli_items)
                # Extract NLI signal/score from first item
                for item in nli_items:
                    if item.source == "nli":
                        evidence.nli_signal = item.signal
                        evidence.nli_score = item.value
                        break
            except Exception as e:
                logger.warning("NLI check failed: %s", e)

        if self.entity:
            try:
                evidence.items.extend(self.entity.check(sent_old, sent_new))
                evidence.entities = self.entity.check_structured(sent_old, sent_new)
            except Exception as e:
                logger.warning("Entity check failed: %s", e)

        if self.entity_position:
            try:
                # EntityPositionChecker uses LCS-diff to detect swaps/replacements
                evidence.items.extend(self.entity_position.check(sent_old, sent_new))
            except Exception as e:
                logger.warning("Entity position check failed: %s", e)

        if self.quantity:
            try:
                evidence.items.extend(self.quantity.check(sent_old, sent_new))
                evidence.quantities = self.quantity.check_structured(sent_old, sent_new)
            except Exception as e:
                logger.warning("Quantity check failed: %s", e)

        if self.grammar:
            try:
                evidence.items.extend(self.grammar.check(sent_old, sent_new))
                evidence.grammar = self.grammar.check_structured(sent_old, sent_new)
            except Exception as e:
                logger.warning("Grammar check failed: %s", e)

        if self.sparse:
            try:
                evidence.items.extend(self.sparse.check(sent_old, sent_new))
                evidence.sparse = self.sparse.check_structured(sent_old, sent_new)
            except Exception as e:
                logger.warning("Sparse check failed: %s", e)

        # Compute dense findings if encoder available
        if self.dense_encoder:
            try:
                evidence.dense = self._compute_dense_findings(sent_old, sent_new)
            except Exception as e:
                logger.warning("Dense findings failed: %s", e)

        # Set aggregated flags
        self._set_flags(evidence)

        return evidence

    def _compute_dense_findings(
        self,
        sent_old: "SentenceInfo",
        sent_new: "SentenceInfo",
    ) -> DenseFindings:
        """
        Compute dense embedding findings (cosine similarity, euclidean distance).

        Args:
            sent_old: Original sentence
            sent_new: Modified sentence

        Returns:
            DenseFindings with similarity metrics
        """
        # Get token embeddings
        tokens_old = self.dense_encoder.encode_tokens_for_matching(sent_old.text)  # type: ignore
        tokens_new = self.dense_encoder.encode_tokens_for_matching(sent_new.text)  # type: ignore

        if not tokens_old or not tokens_new:
            return DenseFindings()

        # Aggregate to sentence vectors
        vec_old = self.dense_encoder.aggregate_to_sentence([t[3] for t in tokens_old])  # type: ignore
        vec_new = self.dense_encoder.aggregate_to_sentence([t[3] for t in tokens_new])  # type: ignore

        # Compute cosine similarity (vectors should already be normalized)
        cosine_sim = float(np.dot(vec_old, vec_new))

        # Compute euclidean distance
        euclidean_dist = float(np.linalg.norm(vec_old - vec_new))

        return DenseFindings(
            cosine_similarity=cosine_sim,
            euclidean_distance=euclidean_dist,
        )

    def _set_flags(self, evidence: SentenceEvidence) -> None:
        """
        Set convenience flags based on evidence items.

        Scans all evidence items and sets boolean flags and lists
        for easy access to common change types.

        Args:
            evidence: SentenceEvidence to update (modified in place)
        """
        for item in evidence.items:
            if item.source == "nli" and item.signal == "contradiction":
                evidence.has_contradiction = True

            if item.source == "entity":
                evidence.has_entity_change = True
                if item.signal in ("entity_changed", "entity_missing"):
                    # Extract entity name from details
                    evidence.changed_entities.append(item.details)

            if item.source == "quantity":
                evidence.has_quantity_change = True
                if item.signal in ("quantity_changed", "quantity_missing"):
                    evidence.changed_quantities.append(item.details)

            if item.source == "grammar":
                evidence.has_grammar_change = True

    def collect_batch(
        self,
        pairs: list[tuple["SentenceInfo", "SentenceInfo", float]],
    ) -> list[SentenceEvidence]:
        """
        Collect evidence for multiple pairs with batched NLI.

        More efficient than calling collect_evidence() repeatedly:
        - NLI runs as single batched inference
        - Other checkers still run individually

        Args:
            pairs: List of (old_sentence, new_sentence, score) tuples

        Returns:
            List of SentenceEvidence, one per input pair
        """
        results: list[SentenceEvidence] = []

        # NLI can be batched
        if self.nli and pairs:
            try:
                nli_results = self.nli.batch_check(
                    [(old, new) for old, new, _ in pairs]
                )
            except Exception as e:
                logger.warning("Batch NLI check failed: %s", e)
                nli_results = [[] for _ in pairs]
        else:
            nli_results = [[] for _ in pairs]

        # Process each pair
        for i, (sent_old, sent_new, score) in enumerate(pairs):
            evidence = SentenceEvidence(
                old_sentence_idx=sent_old.idx,
                new_sentence_idx=sent_new.idx,
                dense_score=score,
                text_old=sent_old.text,
                text_new=sent_new.text,
            )

            # Add batched NLI results and extract signal/score
            nli_items = nli_results[i]
            evidence.items.extend(nli_items)
            for item in nli_items:
                if item.source == "nli":
                    evidence.nli_signal = item.signal
                    evidence.nli_score = item.value
                    break

            # Run other checks individually with structured findings
            if self.quantity:
                try:
                    evidence.items.extend(self.quantity.check(sent_old, sent_new))
                    evidence.quantities = self.quantity.check_structured(sent_old, sent_new)
                except Exception as e:
                    logger.warning("Quantity check failed: %s", e)

            if self.entity:
                try:
                    evidence.items.extend(self.entity.check(sent_old, sent_new))
                    evidence.entities = self.entity.check_structured(sent_old, sent_new)
                except Exception as e:
                    logger.warning("Entity check failed: %s", e)

            if self.entity_position:
                try:
                    evidence.items.extend(self.entity_position.check(sent_old, sent_new))
                except Exception as e:
                    logger.warning("Entity position check failed: %s", e)

            if self.grammar:
                try:
                    evidence.items.extend(self.grammar.check(sent_old, sent_new))
                    evidence.grammar = self.grammar.check_structured(sent_old, sent_new)
                except Exception as e:
                    logger.warning("Grammar check failed: %s", e)

            if self.sparse:
                try:
                    evidence.items.extend(self.sparse.check(sent_old, sent_new))
                    evidence.sparse = self.sparse.check_structured(sent_old, sent_new)
                except Exception as e:
                    logger.warning("Sparse check failed: %s", e)

            # Compute dense findings if encoder available
            if self.dense_encoder:
                try:
                    evidence.dense = self._compute_dense_findings(sent_old, sent_new)
                except Exception as e:
                    logger.warning("Dense findings failed: %s", e)

            self._set_flags(evidence)
            results.append(evidence)

        return results
