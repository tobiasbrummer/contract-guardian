"""Tests for hasher module."""

import pytest

from cg.ingest.hasher import (
    hash_document,
    hash_sentence,
    hash_word,
    normalize_text,
    normalize_word,
    sentences_changed,
    words_changed,
)


class TestNormalization:
    """Tests for text normalization."""

    def test_normalize_text_lowercase(self) -> None:
        assert normalize_text("Hello World") == "hello world"

    def test_normalize_text_whitespace(self) -> None:
        assert normalize_text("  hello   world  ") == "hello world"

    def test_normalize_text_newlines(self) -> None:
        assert normalize_text("hello\n\nworld") == "hello world"

    def test_normalize_word_lowercase(self) -> None:
        assert normalize_word("Hello") == "hello"

    def test_normalize_word_punctuation(self) -> None:
        assert normalize_word("hello!") == "hello"
        assert normalize_word("(test)") == "test"

    def test_normalize_word_empty(self) -> None:
        assert normalize_word("...") == ""


class TestHashing:
    """Tests for hashing functions."""

    def test_hash_word_deterministic(self) -> None:
        h1 = hash_word("hello")
        h2 = hash_word("hello")
        assert h1 == h2

    def test_hash_word_case_insensitive(self) -> None:
        h1 = hash_word("Hello")
        h2 = hash_word("hello")
        assert h1 == h2

    def test_hash_word_different_words(self) -> None:
        h1 = hash_word("hello")
        h2 = hash_word("world")
        assert h1 != h2

    def test_hash_word_empty(self) -> None:
        assert hash_word("") == ""
        assert hash_word("...") == ""

    def test_hash_sentence_deterministic(self) -> None:
        h1 = hash_sentence("This is a test.")
        h2 = hash_sentence("This is a test.")
        assert h1 == h2

    def test_hash_sentence_whitespace_insensitive(self) -> None:
        h1 = hash_sentence("This is a test.")
        h2 = hash_sentence("  This  is  a  test.  ")
        assert h1 == h2

    def test_hash_sentence_case_insensitive(self) -> None:
        h1 = hash_sentence("This is a TEST.")
        h2 = hash_sentence("this is a test.")
        assert h1 == h2

    def test_hash_document_deterministic(self) -> None:
        sentences = ["First sentence.", "Second sentence."]
        h1 = hash_document(sentences)
        h2 = hash_document(sentences)
        assert h1 == h2

    def test_hash_document_order_matters(self) -> None:
        h1 = hash_document(["First.", "Second."])
        h2 = hash_document(["Second.", "First."])
        assert h1 != h2


class TestWordsChanged:
    """Tests for word change detection."""

    def test_no_changes(self) -> None:
        old = [hash_word("a"), hash_word("b"), hash_word("c")]
        new = [hash_word("a"), hash_word("b"), hash_word("c")]
        missing, added = words_changed(old, new)
        assert missing == set()
        assert added == set()

    def test_word_missing(self) -> None:
        old = [hash_word("a"), hash_word("b"), hash_word("c")]
        new = [hash_word("a"), hash_word("c")]
        missing, added = words_changed(old, new)
        assert missing == {1}  # "b" at index 1
        assert added == set()

    def test_word_added(self) -> None:
        old = [hash_word("a"), hash_word("c")]
        new = [hash_word("a"), hash_word("b"), hash_word("c")]
        missing, added = words_changed(old, new)
        assert missing == set()
        assert added == {1}  # "b" at index 1

    def test_word_replaced(self) -> None:
        old = [hash_word("a"), hash_word("b"), hash_word("c")]
        new = [hash_word("a"), hash_word("x"), hash_word("c")]
        missing, added = words_changed(old, new)
        assert missing == {1}  # "b" missing
        assert added == {1}  # "x" added


class TestSentencesChanged:
    """Tests for sentence change detection."""

    def test_no_changes(self) -> None:
        old = [hash_sentence("First."), hash_sentence("Second.")]
        new = [hash_sentence("First."), hash_sentence("Second.")]
        missing, added, exact = sentences_changed(old, new)
        assert missing == []
        assert added == []
        assert exact == [(0, 0), (1, 1)]

    def test_sentence_missing(self) -> None:
        old = [hash_sentence("First."), hash_sentence("Second."), hash_sentence("Third.")]
        new = [hash_sentence("First."), hash_sentence("Third.")]
        missing, added, exact = sentences_changed(old, new)
        assert missing == [1]
        assert added == []
        assert (0, 0) in exact
        assert (2, 1) in exact

    def test_sentence_added(self) -> None:
        old = [hash_sentence("First."), hash_sentence("Third.")]
        new = [hash_sentence("First."), hash_sentence("Second."), hash_sentence("Third.")]
        missing, added, exact = sentences_changed(old, new)
        assert missing == []
        assert added == [1]

    def test_sentence_reordered(self) -> None:
        old = [hash_sentence("First."), hash_sentence("Second.")]
        new = [hash_sentence("Second."), hash_sentence("First.")]
        missing, added, exact = sentences_changed(old, new)
        # Should find matches even if reordered
        assert len(exact) == 2
