"""Tests for differ module."""

import pytest

from cg.analysis.differ import SentenceDiffer, WordChange
from cg.models.document import SentenceInfo, TokenInfo


class TestWordLevelDiff:
    """Tests for word-level diff."""

    @pytest.fixture
    def differ(self) -> SentenceDiffer:
        # Create differ without encoder for testing LCS logic
        return SentenceDiffer.__new__(SentenceDiffer)

    def test_compute_lcs_identical(self, differ: SentenceDiffer) -> None:
        a = ["the", "quick", "brown", "fox"]
        b = ["the", "quick", "brown", "fox"]
        lcs = differ._compute_lcs(a, b)
        assert lcs == ["the", "quick", "brown", "fox"]

    def test_compute_lcs_partial(self, differ: SentenceDiffer) -> None:
        a = ["the", "quick", "brown", "fox"]
        b = ["the", "slow", "brown", "dog"]
        lcs = differ._compute_lcs(a, b)
        assert "the" in lcs
        assert "brown" in lcs
        assert len(lcs) == 2

    def test_compute_lcs_empty(self, differ: SentenceDiffer) -> None:
        a = ["hello"]
        b = ["world"]
        lcs = differ._compute_lcs(a, b)
        assert lcs == []

    def test_merge_to_replace_simple(self, differ: SentenceDiffer) -> None:
        changes = [
            WordChange(change_type="delete", old_word="old", position_old=0),
            WordChange(change_type="insert", new_word="new", position_new=0),
        ]
        merged = differ._merge_to_replace(changes)
        assert len(merged) == 1
        assert merged[0].change_type == "replace"
        assert merged[0].old_word == "old"
        assert merged[0].new_word == "new"

    def test_merge_to_replace_mixed(self, differ: SentenceDiffer) -> None:
        changes = [
            WordChange(change_type="delete", old_word="old", position_old=0),
            WordChange(change_type="insert", new_word="new", position_new=0),
            WordChange(change_type="insert", new_word="extra", position_new=1),
        ]
        merged = differ._merge_to_replace(changes)
        assert len(merged) == 2
        assert merged[0].change_type == "replace"
        assert merged[1].change_type == "insert"

    def test_word_level_diff(self, differ: SentenceDiffer) -> None:
        sent_old = SentenceInfo(
            idx=0,
            text="Die Frist beträgt 6 Wochen.",
            char_offset=(0, 27),
            tokens=[
                TokenInfo(text="Die", original_text="Die", char_offset=(0, 3),
                         global_idx=0, sentence_idx=0, in_sentence_idx=0),
                TokenInfo(text="Frist", original_text="Frist", char_offset=(4, 9),
                         global_idx=1, sentence_idx=0, in_sentence_idx=1),
                TokenInfo(text="beträgt", original_text="beträgt", char_offset=(10, 17),
                         global_idx=2, sentence_idx=0, in_sentence_idx=2),
                TokenInfo(text="6", original_text="6", char_offset=(18, 19),
                         global_idx=3, sentence_idx=0, in_sentence_idx=3),
                TokenInfo(text="Wochen", original_text="Wochen", char_offset=(20, 26),
                         global_idx=4, sentence_idx=0, in_sentence_idx=4),
            ],
        )

        sent_new = SentenceInfo(
            idx=0,
            text="Die Frist beträgt 4 Wochen.",
            char_offset=(0, 27),
            tokens=[
                TokenInfo(text="Die", original_text="Die", char_offset=(0, 3),
                         global_idx=0, sentence_idx=0, in_sentence_idx=0),
                TokenInfo(text="Frist", original_text="Frist", char_offset=(4, 9),
                         global_idx=1, sentence_idx=0, in_sentence_idx=1),
                TokenInfo(text="beträgt", original_text="beträgt", char_offset=(10, 17),
                         global_idx=2, sentence_idx=0, in_sentence_idx=2),
                TokenInfo(text="4", original_text="4", char_offset=(18, 19),
                         global_idx=3, sentence_idx=0, in_sentence_idx=3),
                TokenInfo(text="Wochen", original_text="Wochen", char_offset=(20, 26),
                         global_idx=4, sentence_idx=0, in_sentence_idx=4),
            ],
        )

        changes = differ._word_level_diff(sent_old, sent_new)

        # Should detect "6" -> "4" as replace
        assert len(changes) == 1
        assert changes[0].change_type == "replace"
        assert changes[0].old_word == "6"
        assert changes[0].new_word == "4"
