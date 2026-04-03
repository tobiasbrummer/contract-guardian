"""
Sentence splitting using SpaCy (sentence boundary detection only).

This module provides efficient sentence segmentation optimized for legal/contract
text. It uses SpaCy's sentence boundary detection without full dependency parsing,
reserving the expensive full parse for grammar_checker.py where it's needed.

Design Decision - Two-Phase SpaCy Usage:
    Phase 1 (here): Fast sentence boundaries only
        - Uses 'senter' pipe if available
        - Falls back to 'tok2vec' + 'parser' otherwise
        - Output: Sentence boundaries with character offsets

    Phase 2 (grammar_checker.py): Full linguistic analysis
        - Runs complete pipeline: POS, Dependency, NER, Lemmatization
        - Only runs on changed sentences (not entire document)
        - Output: TokenInfo with linguistic features

Why Separate Phases:
    Full SpaCy parsing is expensive (~100ms per sentence for de_dep_news_trf).
    Sentence boundary detection alone is ~10x faster. Since we only need full
    parsing for sentences that have changes, we split the workload.

Model Choice:
    Default: de_dep_news_trf (German transformer model)
    - Best quality for legal German text
    - Handles complex clause structures
    - Download: python -m spacy download de_dep_news_trf

Example:
    >>> splitter = SentenceSplitter("de_dep_news_trf")
    >>> sentences = splitter.split(text)
    >>> for text, start, end in sentences:
    ...     print(f"[{start}:{end}] {text}")
    >>>
    >>> # With token offsets for alignment
    >>> detailed = splitter.split_with_tokens(text)
    >>> for sent_text, start, end, tokens in detailed:
    ...     print(f"Sentence: {sent_text}")
    ...     for tok_text, tok_start, tok_end in tokens:
    ...         print(f"  Token: {tok_text}")
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spacy.language import Language

logger = logging.getLogger(__name__)


class SentenceSplitter:
    """
    Split text into sentences via SpaCy (sentence boundary detection only).

    This class provides lazy-loaded sentence segmentation. The SpaCy model
    is only loaded when first needed, and can be unloaded to free memory.

    NOTE: SpaCy is used at TWO points in the pipeline:
        1. Here: ONLY for sentence boundaries (fast, only senter pipe)
        2. In grammar_checker.py: FULL parse (POS, Dependency, Lemma)

    Attributes:
        model_name: SpaCy model identifier (e.g., "de_dep_news_trf")
        _nlp: Cached Language instance (lazy loaded)

    Memory Management:
        Call unload() to free the SpaCy model when done processing.
        The model will be reloaded automatically on next split() call.

    Example:
        >>> splitter = SentenceSplitter("de_dep_news_trf")
        >>>
        >>> # Basic splitting
        >>> for text, start, end in splitter.split(document_text):
        ...     process_sentence(text)
        >>>
        >>> # With token boundaries
        >>> for sent_text, start, end, tokens in splitter.split_with_tokens(text):
        ...     for tok_text, tok_start, tok_end in tokens:
        ...         align_token(tok_text, tok_start)
        >>>
        >>> splitter.unload()  # Free ~500MB RAM
    """

    def __init__(self, model_name: str | None = None) -> None:
        """
        Initialize sentence splitter with SpaCy model name.

        Args:
            model_name: SpaCy model to use. If None, uses de_core_news_lg.
        """
        self.model_name = model_name or "de_core_news_lg"
        self._nlp: Language | None = None

    def _ensure_loaded(self) -> Language:
        """
        Load SpaCy model on demand with minimal pipeline.

        Configures pipeline for fast sentence splitting only:
        - Tries 'senter' pipe first (fastest)
        - Falls back to 'tok2vec' + 'parser' if senter unavailable

        Returns:
            Loaded SpaCy Language instance
        """
        if self._nlp is None:
            import spacy

            self._nlp = spacy.load(self.model_name, disable=["ner","lemmatizer","tagger","attribute_ruler"])
            
            # Only enable sentence boundary detection - no full parse here!
            # Full parse (POS, Dep) happens later in grammar_checker.py

            if "parser" in self._nlp.pipe_names:
                # Transformer models need 'transformer' + 'parser'
                # CNN models need 'tok2vec' + 'parser'
                if "transformer" in self._nlp.pipe_names:
                    self._nlp.select_pipes(enable=["transformer", "parser"])
                elif "tok2vec" in self._nlp.pipe_names:
                    self._nlp.select_pipes(enable=["tok2vec", "parser"])
                else:
                    logger.warning("No tok2vec/transformer found, using full pipeline")
            else:
                # Fallback: add sentencizer
                logger.warning("No sentence segmentation found, adding sentencizer")
                self._nlp.add_pipe("sentencizer")

            logger.info("Loaded SpaCy model %s for sentence splitting", self.model_name)

        return self._nlp

    def split(self, text: str) -> list[tuple[str, int, int]]:
        """
        Split text into sentences with character offsets.

        Args:
            text: Input text to segment

        Returns:
            List of (sentence_text, char_start, char_end) tuples.
            Offsets are relative to input text start.

        Example:
            >>> splitter.split("First sentence. Second sentence.")
            [("First sentence.", 0, 15), ("Second sentence.", 16, 32)]
        """
        nlp = self._ensure_loaded()
        doc = nlp(text)
        return [(sent.text, sent.start_char, sent.end_char) for sent in doc.sents]

    def split_with_tokens(
        self, text: str
    ) -> list[tuple[str, int, int, list[tuple[str, int, int]]]]:
        """
        Split text into sentences with token offsets.

        Provides both sentence and token boundaries in one pass.
        Whitespace-only tokens are filtered out.

        Args:
            text: Input text to segment

        Returns:
            List of tuples: (sentence_text, char_start, char_end, tokens)
            Where tokens is: [(token_text, token_start, token_end), ...]

        Note:
            Token offsets are absolute (relative to input text start),
            not relative to sentence start.

        Example:
            >>> result = splitter.split_with_tokens("Hello world.")
            >>> sent_text, start, end, tokens = result[0]
            >>> tokens[0]  # ("Hello", 0, 5)
        """
        nlp = self._ensure_loaded()
        doc = nlp(text)

        results = []
        for sent in doc.sents:
            tokens = [
                (token.text, token.idx, token.idx + len(token.text))
                for token in sent
                if not token.is_space
            ]
            results.append((sent.text, sent.start_char, sent.end_char, tokens))

        return results

    def unload(self) -> None:
        """
        Unload SpaCy model to free memory.

        Releases the SpaCy Language instance (~500MB for transformer models).
        Model will be reloaded automatically on next split() call.
        """
        self._nlp = None
        logger.info("Unloaded SpaCy model")
