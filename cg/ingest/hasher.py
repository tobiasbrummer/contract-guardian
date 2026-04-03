"""Deterministic hashing for words, sentences, and documents.

This module provides hash functions for content-based change detection
and deduplication. All hashing is deterministic: the same input always
produces the same hash, enabling reliable comparison across sessions.

Normalization Strategy:
    Before hashing, text is normalized to eliminate irrelevant differences:
    - Case folding (lowercase)
    - Whitespace normalization (collapse multiple spaces)
    - Punctuation removal (for word hashes only)
    
    This means "Hello  World" and "hello world" produce the same hash.

Hash Functions:
    - hash_word(): 12-char SHA-256 prefix for individual words
    - hash_sentence(): 16-char SHA-256 prefix for sentences
    - hash_document(): 24-char SHA-256 prefix for full documents

Change Detection:
    - words_changed(): Find added/removed words by hash comparison
    - sentences_changed(): Find added/removed/matched sentences

Performance Notes:
    Hash comparison is O(n) with small constant factors. Use these
    functions for fast preliminary filtering before expensive embedding
    comparisons.

Example:
    >>> from cg.ingest.hasher import (
    ...     hash_sentence, sentences_changed
    ... )
    >>>
    >>> old = ["Die Frist beträgt 30 Tage.", "Weitere Infos folgen."]
    >>> new = ["Die Frist beträgt 7 Tage.", "Weitere Infos folgen."]
    >>>
    >>> old_hashes = [hash_sentence(s) for s in old]
    >>> new_hashes = [hash_sentence(s) for s in new]
    >>>
    >>> missing, added, matches = sentences_changed(old_hashes, new_hashes)
    >>> # missing=[0], added=[0], matches=[(1, 1)]
"""

import hashlib
import re


def normalize_text(text: str) -> str:
    """Normalize text for stable sentence hashing.

    Applies case folding and whitespace normalization while
    preserving punctuation (important for sentence boundaries).

    Args:
        text: Input text to normalize.

    Returns:
        Normalized lowercase text with collapsed whitespace.

    Example:
        >>> normalize_text("  Hello   World!  ")
        'hello world!'
    """
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_word(word: str) -> str:
    """Normalize a single word for stable word hashing.

    Applies case folding and removes all non-alphanumeric characters.
    More aggressive than sentence normalization.

    Args:
        word: Input word to normalize.

    Returns:
        Normalized lowercase word with only alphanumeric characters.

    Example:
        >>> normalize_word("Hello!")
        'hello'
        >>> normalize_word("30,00€")
        '3000'
    """
    word = word.lower().strip()
    word = re.sub(r"[^\w]", "", word)
    return word


def hash_word(text: str) -> str:
    """Generate a deterministic hash for a single word.

    Uses SHA-256 with 12-character prefix (48 bits of entropy).
    Returns empty string for empty/whitespace-only input.

    Args:
        text: Word to hash.

    Returns:
        12-character hex string, or empty string if input is empty.

    Example:
        >>> hash_word("Vertrag")
        'a1b2c3d4e5f6'
    """
    normalized = normalize_word(text)
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode()).hexdigest()[:12]


def hash_sentence(text: str) -> str:
    """Generate a deterministic hash for a sentence.

    Uses SHA-256 with 16-character prefix (64 bits of entropy).
    Preserves punctuation in normalization.

    Args:
        text: Sentence to hash.

    Returns:
        16-character hex string.

    Example:
        >>> hash_sentence("Die Kündigungsfrist beträgt 30 Tage.")
        'a1b2c3d4e5f6g7h8'
    """
    normalized = normalize_text(text)
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


def hash_document(sentences: list[str]) -> str:
    """Generate a deterministic hash for a complete document.

    Computes hash over concatenated sentence hashes. This makes
    the document hash sensitive to sentence order.

    Args:
        sentences: List of sentence texts.

    Returns:
        24-character hex string (96 bits of entropy).

    Example:
        >>> hash_document(["Sentence one.", "Sentence two."])
        'a1b2c3d4e5f6g7h8i9j0k1l2'
    """
    combined = "|".join(hash_sentence(s) for s in sentences)
    return hashlib.sha256(combined.encode()).hexdigest()[:24]


def words_changed(
    old_hashes: list[str], new_hashes: list[str]
) -> tuple[set[int], set[int]]:
    """Fast detection of which words changed between two texts.

    Compares word hash lists to find additions and deletions.
    Does not detect modifications (those appear as delete + add).

    Args:
        old_hashes: Word hashes from original text.
        new_hashes: Word hashes from modified text.

    Returns:
        Tuple of (missing_indices, added_indices):
        - missing_indices: Set of indices in old_hashes not found in new
        - added_indices: Set of indices in new_hashes not found in old

    Example:
        >>> old = [hash_word(w) for w in ["Die", "30", "Tage"]]
        >>> new = [hash_word(w) for w in ["Die", "7", "Tage"]]
        >>> missing, added = words_changed(old, new)
        >>> # missing={1}, added={1}
    """
    old_set = set(old_hashes)
    new_set = set(new_hashes)

    missing = {i for i, h in enumerate(old_hashes) if h and h not in new_set}
    added = {i for i, h in enumerate(new_hashes) if h and h not in old_set}

    return missing, added


def sentences_changed(
    old_hashes: list[str], new_hashes: list[str]
) -> tuple[list[int], list[int], list[tuple[int, int]]]:
    """Fast detection of sentence changes between two documents.

    Compares sentence hash lists to find exact matches, additions,
    and deletions. Exact matches are paired in order of occurrence.

    Args:
        old_hashes: Sentence hashes from original document.
        new_hashes: Sentence hashes from modified document.

    Returns:
        Tuple of (missing, added, exact_matches):
        - missing: Indices of sentences only in old document
        - added: Indices of sentences only in new document
        - exact_matches: List of (old_idx, new_idx) for identical sentences

    Example:
        >>> old_hashes = [hash_sentence(s) for s in [
        ...     "Unchanged sentence.",
        ...     "This will change."
        ... ]]
        >>> new_hashes = [hash_sentence(s) for s in [
        ...     "Unchanged sentence.",
        ...     "This was changed."
        ... ]]
        >>> missing, added, matches = sentences_changed(old_hashes, new_hashes)
        >>> # missing=[1], added=[1], matches=[(0, 0)]
    """
    # Build hash -> indices maps for efficient lookup
    old_map: dict[str, list[int]] = {}
    for i, h in enumerate(old_hashes):
        old_map.setdefault(h, []).append(i)

    new_map: dict[str, list[int]] = {}
    for i, h in enumerate(new_hashes):
        new_map.setdefault(h, []).append(i)

    # Find exact matches (same hash = same content)
    exact_matches: list[tuple[int, int]] = []
    matched_old: set[int] = set()
    matched_new: set[int] = set()

    for h, old_indices in old_map.items():
        if h in new_map:
            new_indices = new_map[h]
            # Match in order of occurrence
            for old_idx, new_idx in zip(old_indices, new_indices):
                exact_matches.append((old_idx, new_idx))
                matched_old.add(old_idx)
                matched_new.add(new_idx)

    missing = [i for i in range(len(old_hashes)) if i not in matched_old]
    added = [i for i in range(len(new_hashes)) if i not in matched_new]

    return missing, added, exact_matches
