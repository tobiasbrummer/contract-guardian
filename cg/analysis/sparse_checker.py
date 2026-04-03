"""
SPLADE-based sparse keyword checking.

This module provides keyword overlap analysis using sparse embeddings
from the SPLADE model. It identifies important keywords in each sentence
and computes overlap metrics.

Model Used:
    opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1
    - Multilingual sparse encoder
    - Outputs weighted keywords (high weight = important term)

Usage in Pipeline:
    Sparse keywords complement dense embeddings by providing:
    - Explicit keyword overlap (Jaccard similarity)
    - List of common/different important terms
    - Helps distinguish "same words, different meaning" vs
      "different words, same meaning"

Example:
    >>> checker = SparseChecker(manager)
    >>> evidence = checker.check(sent_old, sent_new)
    >>> for item in evidence:
    ...     print(f"{item.signal}: {item.details}")
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from cg.embeddings.model_manager import ModelManager, ModelType
from cg.models.evidence import EvidenceItem, SparseFindings

if TYPE_CHECKING:
    from cg.models.document import SentenceInfo

logger = logging.getLogger(__name__)


class SparseChecker:
    """
    SPLADE-based sparse keyword checking.

    Extracts weighted keywords from sentences and computes overlap
    metrics to assess lexical similarity.

    Attributes:
        manager: ModelManager for lazy loading
        min_weight: Minimum weight to consider a keyword (default 0.1)
        _encoder: Cached SparseEncoder (lazy loaded)

    Example:
        >>> checker = SparseChecker(manager)
        >>> results = checker.check(sent_old, sent_new)
        >>> for item in results:
        ...     if item.signal == "low_keyword_overlap":
        ...         print("Sentences use very different vocabulary")
    """

    def __init__(
        self,
        manager: ModelManager,
        min_weight: float = 0.1,
    ) -> None:
        """
        Initialize sparse checker.

        Args:
            manager: ModelManager for model loading
            min_weight: Minimum weight threshold for keywords
        """
        self.manager = manager
        self.min_weight = min_weight
        self._encoder: "SparseEncoder | None" = None

    def _ensure_encoder(self) -> "SparseEncoder":
        """Lazy load sparse encoder."""
        if self._encoder is None:
            from cg.embeddings import SparseEncoder
            self._encoder = SparseEncoder(self.manager)
        return self._encoder

    def check(
        self,
        sent_old: SentenceInfo,
        sent_new: SentenceInfo,
    ) -> list[EvidenceItem]:
        """
        Check keyword overlap between two sentences.

        Args:
            sent_old: Original sentence
            sent_new: Modified sentence

        Returns:
            List of EvidenceItem with sparse keyword findings:
            - keyword_overlap: Jaccard similarity of keywords
            - manhattan_distance: L1 distance on keyword weights (counts keyword differences)
            - common_keywords: Keywords present in both
            - low_keyword_overlap: Flag when Jaccard < 0.3
        """
        encoder = self._ensure_encoder()
        results: list[EvidenceItem] = []

        try:
            # Get weighted keywords: list of (word, start, end, weight)
            kw_old = encoder.encode_tokens(sent_old.text)
            kw_new = encoder.encode_tokens(sent_new.text)

            # Build weight dicts for all keywords (for Manhattan distance)
            weights_old: dict[str, float] = {
                t[0].lower(): t[3] for t in kw_old if t[3] >= self.min_weight
            }
            weights_new: dict[str, float] = {
                t[0].lower(): t[3] for t in kw_new if t[3] >= self.min_weight
            }

            # Extract keyword sets
            words_old = set(weights_old.keys())
            words_new = set(weights_new.keys())

            # Compute Jaccard similarity (set-based)
            union = words_old | words_new
            intersection = words_old & words_new
            jaccard = len(intersection) / len(union) if union else 1.0

            # Compute Manhattan distance (L1 on weights)
            # Counts how many keywords differ and by how much
            manhattan = 0.0
            all_keywords = union
            for kw in all_keywords:
                w_old = weights_old.get(kw, 0.0)
                w_new = weights_new.get(kw, 0.0)
                manhattan += abs(w_old - w_new)

            # Find differences
            missing = words_old - words_new
            added = words_new - words_old
            common = list(intersection)[:10]  # Top 10 common keywords

            # Add Jaccard overlap score
            results.append(EvidenceItem(
                source="sparse",
                signal="keyword_overlap",
                value=jaccard,
                details=f"Jaccard={jaccard:.2f}, common={len(intersection)}, "
                        f"only_old={len(missing)}, only_new={len(added)}",
            ))

            # Add Manhattan distance (L1 keyword difference)
            results.append(EvidenceItem(
                source="sparse",
                signal="manhattan_distance",
                value=manhattan,
                details=f"L1={manhattan:.2f} (sum of weight differences across {len(all_keywords)} keywords)",
            ))

            # Add common keywords if any
            if common:
                results.append(EvidenceItem(
                    source="sparse",
                    signal="common_keywords",
                    value=float(len(common)),
                    details=", ".join(sorted(common)[:10]),
                ))

            # Flag low overlap (different vocabulary)
            if jaccard < 0.3 and union:
                results.append(EvidenceItem(
                    source="sparse",
                    signal="low_keyword_overlap",
                    value=jaccard,
                    details=f"Sehr unterschiedliche Keywords: "
                            f"alt={list(missing)[:5]}, neu={list(added)[:5]}",
                ))

        except Exception as e:
            logger.warning("Sparse check failed: %s", e)

        return results

    def check_structured(
        self,
        sent_old: SentenceInfo,
        sent_new: SentenceInfo,
    ) -> SparseFindings:
        """
        Check keyword overlap and return structured findings.

        Like check(), but returns a SparseFindings object instead of
        EvidenceItems. Used for natural language prompt verbalization.

        Args:
            sent_old: Original sentence
            sent_new: Modified sentence

        Returns:
            SparseFindings with keyword analysis
        """
        encoder = self._ensure_encoder()
        findings = SparseFindings()

        try:
            # Get weighted keywords
            kw_old = encoder.encode_tokens(sent_old.text)
            kw_new = encoder.encode_tokens(sent_new.text)

            # Build weight dicts
            findings.keywords_old = {
                t[0].lower(): t[3] for t in kw_old if t[3] >= self.min_weight
            }
            findings.keywords_new = {
                t[0].lower(): t[3] for t in kw_new if t[3] >= self.min_weight
            }

            # Extract keyword sets
            words_old = set(findings.keywords_old.keys())
            words_new = set(findings.keywords_new.keys())

            # Compute sets
            findings.common = sorted(words_old & words_new)
            findings.removed = sorted(words_old - words_new)
            findings.added = sorted(words_new - words_old)

            # Compute Jaccard
            union = words_old | words_new
            intersection = words_old & words_new
            findings.jaccard = len(intersection) / len(union) if union else 1.0

            # Compute Manhattan distance
            all_keywords = union
            manhattan = 0.0
            for kw in all_keywords:
                w_old = findings.keywords_old.get(kw, 0.0)
                w_new = findings.keywords_new.get(kw, 0.0)
                manhattan += abs(w_old - w_new)
            findings.manhattan = manhattan

        except Exception as e:
            logger.warning("Sparse structured check failed: %s", e)

        return findings
