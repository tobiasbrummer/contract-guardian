"""
Entity Position Checker - Detects entity changes via word-level diff.

This module uses LCS-based word diff to precisely identify which words changed,
then checks if those changed words are part of named entities.

Detection Types:
1. Entity Replacement: A word that's part of an entity was replaced with a different word
2. Entity Swap: Two entities exchanged positions in the sentence

Example:
    "Er spielte bei Kane County Cougars"
    "Er spielte bei Portland Sea Dogs"

    Diff: replace "Kane"→"Portland", replace "County"→"Sea", replace "Cougars"→"Dogs"
    → These words are part of entities → Entity replacement detected!
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from cg.models.evidence import EvidenceItem

if TYPE_CHECKING:
    from cg.models.document import EntityInfo, SentenceInfo

logger = logging.getLogger(__name__)


@dataclass
class WordChange:
    """A word-level change between two sentences."""
    change_type: str  # "delete", "insert", "replace"
    old_word: str = ""
    new_word: str = ""
    position_old: int = -1
    position_new: int = -1


class EntityPositionChecker:
    """
    Detects entity changes between sentence pairs using word-level diff.

    Uses LCS (Longest Common Subsequence) to find exactly which words changed,
    then checks if those words are part of named entities.

    This is more precise than position-based comparison because we know
    exactly what was modified.
    """

    def __init__(self) -> None:
        pass

    def check(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> list[EvidenceItem]:
        """
        Compare sentences using word diff and entity overlap.

        Args:
            sent_old: Original sentence with tokens and entities
            sent_new: Modified sentence with tokens and entities

        Returns:
            List of EvidenceItem for entity-related findings
        """
        results: list[EvidenceItem] = []

        # Get word lists from tokens (or split text if no tokens)
        old_words = self._get_words(sent_old)
        new_words = self._get_words(sent_new)

        if not old_words or not new_words:
            return []

        # Compute word-level diff
        changes = self._word_level_diff(old_words, new_words)

        if not changes:
            return []

        # Check if changed words are part of entities
        entity_changes = self._analyze_entity_changes(
            changes, sent_old, sent_new, old_words, new_words
        )

        for change_desc, change_type in entity_changes:
            signal = "entity_replacement" if change_type == "replacement" else "entity_swap"
            results.append(
                EvidenceItem(
                    source="entity",
                    signal=signal,
                    value=0.90,
                    details=change_desc,
                )
            )

        return results

    def _get_words(self, sent: SentenceInfo) -> list[str]:
        """Extract word list from sentence."""
        if sent.tokens:
            return [t.text for t in sent.tokens]
        return sent.text.split()

    def _word_level_diff(
        self, old_words: list[str], new_words: list[str]
    ) -> list[WordChange]:
        """
        Compute word-level diff using LCS algorithm.

        Returns list of changes (delete, insert, replace).
        """
        lcs = self._compute_lcs(old_words, new_words)

        changes: list[WordChange] = []
        old_ptr = 0
        new_ptr = 0

        for word in lcs:
            # Deletions before this LCS word
            while old_ptr < len(old_words) and old_words[old_ptr].lower() != word.lower():
                changes.append(WordChange(
                    change_type="delete",
                    old_word=old_words[old_ptr],
                    position_old=old_ptr,
                ))
                old_ptr += 1

            # Insertions before this LCS word
            while new_ptr < len(new_words) and new_words[new_ptr].lower() != word.lower():
                changes.append(WordChange(
                    change_type="insert",
                    new_word=new_words[new_ptr],
                    position_new=new_ptr,
                ))
                new_ptr += 1

            # Skip the matched word
            old_ptr += 1
            new_ptr += 1

        # Remaining deletions
        while old_ptr < len(old_words):
            changes.append(WordChange(
                change_type="delete",
                old_word=old_words[old_ptr],
                position_old=old_ptr,
            ))
            old_ptr += 1

        # Remaining insertions
        while new_ptr < len(new_words):
            changes.append(WordChange(
                change_type="insert",
                new_word=new_words[new_ptr],
                position_new=new_ptr,
            ))
            new_ptr += 1

        # Merge adjacent delete+insert into replace
        return self._merge_to_replace(changes)

    def _compute_lcs(self, a: list[str], b: list[str]) -> list[str]:
        """Compute Longest Common Subsequence (case-insensitive)."""
        m, n = len(a), len(b)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if a[i - 1].lower() == b[j - 1].lower():
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

        # Backtrack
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
        """Merge adjacent delete+insert into replace."""
        merged: list[WordChange] = []
        i = 0

        while i < len(changes):
            if (
                i + 1 < len(changes)
                and changes[i].change_type == "delete"
                and changes[i + 1].change_type == "insert"
            ):
                merged.append(WordChange(
                    change_type="replace",
                    old_word=changes[i].old_word,
                    new_word=changes[i + 1].new_word,
                    position_old=changes[i].position_old,
                    position_new=changes[i + 1].position_new,
                ))
                i += 2
            else:
                merged.append(changes[i])
                i += 1

        return merged

    def _analyze_entity_changes(
        self,
        changes: list[WordChange],
        sent_old: SentenceInfo,
        sent_new: SentenceInfo,
        old_words: list[str],
        new_words: list[str],
    ) -> list[tuple[str, str]]:
        """
        Check if changed words are part of entities.

        Returns list of (description, change_type) tuples.
        """
        results: list[tuple[str, str]] = []

        if not sent_old.entities and not sent_new.entities:
            return []

        # Build word-to-entity mappings
        old_word_to_entity = self._build_word_entity_map(sent_old, old_words)
        new_word_to_entity = self._build_word_entity_map(sent_new, new_words)

        # Track which entity pairs we've already reported
        reported_pairs: set[tuple[str, str]] = set()

        for change in changes:
            if change.change_type == "replace":
                old_entity = old_word_to_entity.get(change.position_old)
                new_entity = new_word_to_entity.get(change.position_new)

                if old_entity and new_entity:
                    # Both words are part of entities
                    if old_entity.text.lower() != new_entity.text.lower():
                        pair_key = (old_entity.text, new_entity.text)
                        if pair_key not in reported_pairs:
                            # Filter out spelling variants
                            if not self._is_spelling_variant(old_entity.text, new_entity.text):
                                results.append((
                                    f"Entity ersetzt: '{old_entity.text}' ({old_entity.ent_type}) "
                                    f"→ '{new_entity.text}' ({new_entity.ent_type})",
                                    "replacement"
                                ))
                                reported_pairs.add(pair_key)

                elif old_entity and not new_entity:
                    # Entity word replaced with non-entity word
                    pair_key = (old_entity.text, change.new_word)
                    if pair_key not in reported_pairs:
                        results.append((
                            f"Entity-Wort geändert: '{change.old_word}' (Teil von '{old_entity.text}') "
                            f"→ '{change.new_word}'",
                            "replacement"
                        ))
                        reported_pairs.add(pair_key)

        # Check for swaps: same entities in different order
        swap_result = self._detect_swaps(sent_old, sent_new)
        if swap_result:
            results.append((swap_result, "swap"))

        return results

    def _build_word_entity_map(
        self, sent: SentenceInfo, words: list[str]
    ) -> dict[int, EntityInfo]:
        """
        Map word positions to their containing entity.

        Uses character offsets to match words to entities.
        """
        if not sent.entities:
            return {}

        word_to_entity: dict[int, EntityInfo] = {}

        # Calculate character positions for each word
        char_pos = 0
        word_char_ranges: list[tuple[int, int]] = []

        for word in words:
            # Find word in text starting from char_pos
            idx = sent.text.find(word, char_pos)
            if idx >= 0:
                word_char_ranges.append((idx, idx + len(word)))
                char_pos = idx + len(word)
            else:
                # Fallback: estimate position
                word_char_ranges.append((char_pos, char_pos + len(word)))
                char_pos += len(word) + 1

        # Match words to entities by character overlap
        for word_idx, (word_start, word_end) in enumerate(word_char_ranges):
            for entity in sent.entities:
                # Check if word overlaps with entity span
                if word_start < entity.end and word_end > entity.start:
                    word_to_entity[word_idx] = entity
                    break

        return word_to_entity

    def _detect_swaps(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> str | None:
        """
        Detect if two entities swapped positions in a meaningful way.

        A swap is significant when:
        - Entity A and B both appear in both sentences
        - Their relative order changed
        - BUT the entity content actually changed (not just reordering a list)

        Harmless reordering (e.g., "IEEE, ACM, Sigma Xi" → "ACM, IEEE, Sigma Xi")
        is NOT reported because the entity sets are identical.
        """
        if not sent_old.entities or not sent_new.entities:
            return None

        # Get normalized entity texts
        old_normalized = {e.text.lower().strip() for e in sent_old.entities}
        new_normalized = {e.text.lower().strip() for e in sent_new.entities}

        # If entity SETS are identical → just reordering, no semantic change
        if old_normalized == new_normalized:
            # Same entities, just different order → harmless reordering
            logger.debug("Entity sets identical, skipping swap detection (harmless reordering)")
            return None

        # Get entity texts with positions
        old_entities = [(e.text.lower(), e.start, e) for e in sent_old.entities]
        new_entities = [(e.text.lower(), e.start, e) for e in sent_new.entities]

        # Find entities present in both sentences
        common = old_normalized & new_normalized

        if len(common) < 2:
            return None

        # Check for order changes among common entities
        old_order = [(text, pos) for text, pos, _ in old_entities if text in common]
        new_order = [(text, pos) for text, pos, _ in new_entities if text in common]

        old_order.sort(key=lambda x: x[1])
        new_order.sort(key=lambda x: x[1])

        old_sequence = [t for t, _ in old_order]
        new_sequence = [t for t, _ in new_order]

        if old_sequence != new_sequence:
            # Find which entities swapped - but only if there's also a content change
            # (This means some entities were added/removed, not just reordered)
            for i, (old_text, new_text) in enumerate(zip(old_sequence, new_sequence)):
                if old_text != new_text:
                    return f"Entity-Swap: Reihenfolge geändert ('{old_text}' ↔ '{new_text}')"

        return None

    def _is_spelling_variant(self, a: str, b: str) -> bool:
        """
        Check if two strings are just spelling/case/inflection variants.
        """
        a_norm = self._normalize(a)
        b_norm = self._normalize(b)

        # Exact match after normalization
        if a_norm == b_norm:
            return True

        # One is substring of other (compound word variant)
        if a_norm in b_norm or b_norm in a_norm:
            len_ratio = min(len(a_norm), len(b_norm)) / max(len(a_norm), len(b_norm))
            if len_ratio > 0.6:
                return True

        # Small edit distance
        if self._levenshtein(a_norm, b_norm) <= 2:
            return True

        return False

    def _normalize(self, text: str) -> str:
        """Normalize text for comparison."""
        text = text.lower()
        for suffix in ["s", "es", "en", "er", "em", "n"]:
            if text.endswith(suffix) and len(text) > len(suffix) + 2:
                text = text[:-len(suffix)]
                break
        return text.replace("-", "").replace(" ", "")

    def _levenshtein(self, s1: str, s2: str) -> int:
        """Calculate Levenshtein edit distance."""
        if len(s1) < len(s2):
            return self._levenshtein(s2, s1)
        if len(s2) == 0:
            return len(s1)

        previous_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row

        return previous_row[-1]
