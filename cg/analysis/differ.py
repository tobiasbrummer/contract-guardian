"""
Sentence and word-level diffing between documents.

This module implements hierarchical document comparison:
1. Sentence-level: Match sentences between old and new documents
2. Word-level: For changed sentences, identify specific word changes

Algorithm Overview:
    Phase 1 - Hash-based Exact Matching:
        Compare sentence content hashes for O(1) exact matches.
        Most unchanged sentences are identified here.

    Phase 2 - Vector-based Re-alignment:
        For unmatched sentences, use semantic embeddings to find
        the best match (handles reworded or moved sentences).

    Phase 3 - Word-level LCS Diff:
        For sentences that matched but aren't exact, compute
        Longest Common Subsequence to identify specific changes.

Match Types:
    - exact: Identical content hash (no changes)
    - similar: High vector similarity (≥0.9), minor rewording
    - rescued: Lower similarity (≥0.4), significant changes

Output Structure:
    DiffResult contains:
    - matched: List of SentenceMatch with old/new indices and word changes
    - missing: Sentence indices only in old document (deleted)
    - added: Sentence indices only in new document (inserted)

Example:
    >>> differ = SentenceDiffer(dense_encoder, threshold_match=0.4)
    >>> result = differ.diff_documents(doc_old, doc_new)
    >>>
    >>> for match in result.matched:
    ...     if match.match_type != "exact":
    ...         print(f"Changed: {match.word_changes}")
    >>>
    >>> print(f"Deleted sentences: {result.missing}")
    >>> print(f"New sentences: {result.added}")
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from cg.ingest.hasher import sentences_changed

if TYPE_CHECKING:
    from cg.embeddings.dense_encoder import DenseEncoder
    from cg.models.document import DocumentInfo, SentenceInfo
    from cg.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


class WordChange(BaseModel):
    """
    A word-level change between two sentences.

    Attributes:
        change_type: Type of change (delete, insert, or replace)
        old_word: Word from old sentence (empty for inserts)
        new_word: Word from new sentence (empty for deletes)
        position_old: Index in old sentence token list (-1 if N/A)
        position_new: Index in new sentence token list (-1 if N/A)
    """

    change_type: Literal["delete", "insert", "replace"]
    old_word: str = ""
    new_word: str = ""
    position_old: int = -1
    position_new: int = -1


class SentenceMatch(BaseModel):
    """
    A matched pair of sentences between old and new documents.

    Attributes:
        old_idx: Index in old document's sentence list
        new_idx: Index in new document's sentence list
        score: Cosine similarity score (1.0 for exact, <1.0 for semantic match)
        euclidean_distance: Euclidean distance on unnormalized vectors
            (captures magnitude/intensity differences)
        match_type: How the match was found
        word_changes: List of word-level changes (empty for exact matches)
    """

    old_idx: int
    new_idx: int
    score: float
    euclidean_distance: float = Field(
        default=0.0,
        description="Euclidean distance on unnormalized vectors (magnitude difference)"
    )
    match_type: Literal["exact", "similar", "rescued"]
    word_changes: list[WordChange] = Field(default_factory=list)


class DiffResult(BaseModel):
    """
    Complete result of document diff operation.

    Attributes:
        matched: Sentence pairs that were matched (with any changes)
        missing: Sentence indices from old doc with no match (deleted)
        added: Sentence indices from new doc with no match (inserted)
    """

    matched: list[SentenceMatch] = Field(default_factory=list)
    missing: list[int] = Field(default_factory=list)  # Indices only in old
    added: list[int] = Field(default_factory=list)  # Indices only in new


class SentenceDiffer:
    """
    Find sentence mappings between two documents.

    Uses a multi-phase approach:
    1. Hash-based exact matching (fast, O(n))
    2. Vector similarity for unmatched sentences (semantic matching)
    3. LCS-based word diff for changed sentences

    Attributes:
        dense_encoder: Encoder for computing sentence embeddings
        vector_store: Optional vector store for accelerated search
        threshold_match: Minimum similarity for a valid match (default 0.4)
        threshold_good: Threshold for "similar" vs "rescued" classification

    Example:
        >>> differ = SentenceDiffer(
        ...     dense_encoder=encoder,
        ...     threshold_match=0.4,
        ...     threshold_good=0.9
        ... )
        >>> result = differ.diff_documents(old_doc, new_doc)
    """

    def __init__(
        self,
        dense_encoder: DenseEncoder,
        vector_store: VectorStore | None = None,
        threshold_match: float = 0.4,
        threshold_good: float = 0.9,
    ) -> None:
        """
        Initialize sentence differ.

        Args:
            dense_encoder: Encoder for computing semantic embeddings
            vector_store: Optional sqlite-vec store for accelerated search
            threshold_match: Minimum cosine similarity for valid match
            threshold_good: Threshold above which match is "similar" vs "rescued"
        """
        self.dense_encoder = dense_encoder
        self.vector_store = vector_store
        self.threshold_match = threshold_match
        self.threshold_good = threshold_good

    def diff_documents(
        self, doc_old: DocumentInfo, doc_new: DocumentInfo
    ) -> DiffResult:
        """
        Find differences between two documents.

        Algorithm:
            1. Hash-based matching (exact matches)
            2. Vector search for unmatched sentences (re-alignment)
            3. Word-level diff for changed sentences

        Args:
            doc_old: Original document with sentences
            doc_new: Modified document with sentences

        Returns:
            DiffResult with matched pairs, missing, and added sentences
        """
        # Get sentence hashes
        old_hashes = [s.content_hash for s in doc_old.sentences]
        new_hashes = [s.content_hash for s in doc_new.sentences]

        # Step 1: Hash-based exact matching
        missing_idx, added_idx, exact_matches = sentences_changed(old_hashes, new_hashes)

        result = DiffResult()

        # Add exact matches
        for old_idx, new_idx in exact_matches:
            result.matched.append(
                SentenceMatch(
                    old_idx=old_idx,
                    new_idx=new_idx,
                    score=1.0,
                    match_type="exact",
                )
            )

        # Step 2: Vector-based re-alignment for unmatched sentences
        if missing_idx:
            rescued = self._rescue_unmatched(
                doc_old, doc_new, missing_idx, set(added_idx)
            )

            for old_idx, new_idx, score, euclidean in rescued:
                if score >= self.threshold_match:
                    result.matched.append(
                        SentenceMatch(
                            old_idx=old_idx,
                            new_idx=new_idx,
                            score=score,
                            euclidean_distance=euclidean,
                            match_type="rescued" if score < self.threshold_good else "similar",
                        )
                    )
                    # Remove from missing/added
                    if old_idx in missing_idx:
                        missing_idx.remove(old_idx)
                    added_idx = [i for i in added_idx if i != new_idx]

        result.missing = list(missing_idx)
        result.added = list(added_idx)

        # Step 3: Word-level diff for non-exact matches
        for match in result.matched:
            if match.match_type != "exact":
                match.word_changes = self._word_level_diff(
                    doc_old.sentences[match.old_idx],
                    doc_new.sentences[match.new_idx],
                )

        return result

    def _rescue_unmatched(
        self,
        doc_old: DocumentInfo,
        doc_new: DocumentInfo,
        unmatched_old: list[int],
        available_new: set[int],
    ) -> list[tuple[int, int, float, float]]:
        """
        Re-alignment via vector similarity for unmatched sentences.

        For sentences that didn't match by hash, compute semantic similarity
        and find the best match. Uses text-matching task vectors.

        Computes both:
        - Cosine similarity (direction, semantic meaning)
        - Euclidean distance (magnitude, intensity difference)

        Args:
            doc_old: Original document
            doc_new: New document
            unmatched_old: Indices of unmatched old sentences
            available_new: Indices of unmatched new sentences

        Returns:
            List of (old_idx, new_idx, cosine_score, euclidean_dist) tuples
        """
        rescued: list[tuple[int, int, float, float]] = []
        used_new: set[int] = set()

        for old_idx in unmatched_old:
            sent_old = doc_old.sentences[old_idx]

            # Get or compute vector for old sentence
            if sent_old.dense_vec:
                old_vec = sent_old.get_dense_vec()
            else:
                # Compute on-the-fly with text-matching task
                tokens = self.dense_encoder.encode_tokens_for_matching(sent_old.text)
                if not tokens:
                    continue
                token_vecs = [t[3] for t in tokens]
                old_vec = self.dense_encoder.aggregate_to_sentence(token_vecs)
                # Store back for later use in collector
                sent_old.set_dense_vec(old_vec)

            # Find best match in available new sentences
            best_match: tuple[int, float, float] | None = None

            for new_idx in available_new:
                if new_idx in used_new:
                    continue

                sent_new = doc_new.sentences[new_idx]

                # Get or compute vector for new sentence
                if sent_new.dense_vec:
                    new_vec = sent_new.get_dense_vec()
                else:
                    tokens = self.dense_encoder.encode_tokens_for_matching(sent_new.text)
                    if not tokens:
                        continue
                    token_vecs = [t[3] for t in tokens]
                    new_vec = self.dense_encoder.aggregate_to_sentence(token_vecs)
                    # Store back
                    sent_new.set_dense_vec(new_vec)

                # Cosine similarity (direction)
                cosine = float(np.dot(old_vec, new_vec))
                # Euclidean distance (magnitude difference)
                euclidean = float(np.linalg.norm(old_vec - new_vec))

                if best_match is None or cosine > best_match[1]:
                    best_match = (new_idx, cosine, euclidean)

            if best_match and best_match[1] >= self.threshold_match:
                rescued.append((old_idx, best_match[0], best_match[1], best_match[2]))
                used_new.add(best_match[0])

        return rescued

    def _word_level_diff(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> list[WordChange]:
        """
        Word-level diff for a sentence pair using LCS algorithm.

        Computes Longest Common Subsequence to identify:
        - Deleted words (in old but not new)
        - Inserted words (in new but not old)
        - Replaced words (delete+insert at same position, merged)

        Args:
            sent_old: Original sentence with tokens
            sent_new: Modified sentence with tokens

        Returns:
            List of WordChange objects describing modifications
        """
        old_words = [t.text for t in sent_old.tokens]
        new_words = [t.text for t in sent_new.tokens]

        # LCS-based diff
        changes: list[WordChange] = []
        lcs = self._compute_lcs(old_words, new_words)

        old_ptr = 0
        new_ptr = 0

        for word in lcs:
            # Deletions before this LCS word
            while old_ptr < len(old_words) and old_words[old_ptr] != word:
                changes.append(
                    WordChange(
                        change_type="delete",
                        old_word=old_words[old_ptr],
                        position_old=old_ptr,
                    )
                )
                old_ptr += 1

            # Insertions before this LCS word
            while new_ptr < len(new_words) and new_words[new_ptr] != word:
                changes.append(
                    WordChange(
                        change_type="insert",
                        new_word=new_words[new_ptr],
                        position_new=new_ptr,
                    )
                )
                new_ptr += 1

            # Skip the matched word
            old_ptr += 1
            new_ptr += 1

        # Remaining deletions
        while old_ptr < len(old_words):
            changes.append(
                WordChange(
                    change_type="delete",
                    old_word=old_words[old_ptr],
                    position_old=old_ptr,
                )
            )
            old_ptr += 1

        # Remaining insertions
        while new_ptr < len(new_words):
            changes.append(
                WordChange(
                    change_type="insert",
                    new_word=new_words[new_ptr],
                    position_new=new_ptr,
                )
            )
            new_ptr += 1

        # Merge adjacent delete+insert into replace
        changes = self._merge_to_replace(changes)

        return changes

    def _compute_lcs(self, a: list[str], b: list[str]) -> list[str]:
        """
        Compute Longest Common Subsequence using dynamic programming.

        Uses case-insensitive comparison for robustness.

        Args:
            a: First word list (old sentence tokens)
            b: Second word list (new sentence tokens)

        Returns:
            List of words in the LCS (preserves order from 'a')
        """
        m, n = len(a), len(b)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if a[i - 1].lower() == b[j - 1].lower():
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

        # Backtrack to get LCS
        lcs: list[str] = []
        i, j = m, n
        while i > 0 and j > 0:
            if a[i - 1].lower() == b[j - 1].lower():
                lcs.append(a[i - 1])
                i -= 1
                j -= 1
            elif dp[i - 1][j] > dp[i][j - 1]:
                i -= 1
            else:
                j -= 1

        return lcs[::-1]

    def _merge_to_replace(self, changes: list[WordChange]) -> list[WordChange]:
        """
        Merge adjacent delete+insert into replace operations.

        Combines consecutive (delete, insert) pairs into single "replace"
        changes for cleaner output.

        Args:
            changes: Raw list of delete/insert changes

        Returns:
            Optimized list with replace operations where applicable
        """
        merged: list[WordChange] = []
        i = 0

        while i < len(changes):
            if (
                i + 1 < len(changes)
                and changes[i].change_type == "delete"
                and changes[i + 1].change_type == "insert"
            ):
                merged.append(
                    WordChange(
                        change_type="replace",
                        old_word=changes[i].old_word,
                        new_word=changes[i + 1].new_word,
                        position_old=changes[i].position_old,
                        position_new=changes[i + 1].position_new,
                    )
                )
                i += 2
            else:
                merged.append(changes[i])
                i += 1

        return merged
