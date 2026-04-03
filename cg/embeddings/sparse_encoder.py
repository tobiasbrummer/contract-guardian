"""OpenSearch sparse encoder (SPLADE-style) for keyword extraction.

This module provides sparse embeddings using the OpenSearch neural sparse
encoder. Unlike dense embeddings that capture semantic meaning in fixed-size
vectors, sparse embeddings assign importance weights to individual tokens,
highlighting which words are most relevant for retrieval/matching.

SPLADE Algorithm:
    SPLADE (Sparse Lexical and Expansion Model) works by:
    1. Processing text through a masked language model
    2. Applying log(1 + ReLU(logits)) transformation
    3. Max-pooling over the vocabulary dimension
    4. Resulting in a sparse vector where most weights are zero
    
    High weights indicate important/discriminative words.
    Words not in the text can still get weights (query expansion).

Use Cases:
    - Keyword extraction for search
    - Identifying important terms in sentences
    - Complementing dense similarity with lexical signals
    - Fast preliminary filtering before dense comparison

Output Format:
    Token-level data: [(word, char_start, char_end, weight), ...]
    
    - word: Token text
    - char_start/end: Character offsets
    - weight: SPLADE importance score (higher = more important)

Example:
    >>> from cg.embeddings import SparseEncoder, ModelManager
    >>> from cg.models import Settings
    >>>
    >>> manager = ModelManager(Settings())
    >>> encoder = SparseEncoder(manager)
    >>>
    >>> # Get all token weights
    >>> tokens = encoder.encode_tokens("Die Kündigungsfrist beträgt 30 Tage.")
    >>>
    >>> # Get top keywords
    >>> keywords = encoder.get_keywords(text, top_k=5, min_weight=1.0)
    >>> # [('Kündigungsfrist', 3.2), ('Tage', 2.1), ('30', 1.8), ...]
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray

from cg.embeddings.model_manager import ModelManager, ModelType

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class SparseEncoder:
    """OpenSearch SPLADE-style sparse encoder for keyword extraction.

    This encoder produces sparse token weights indicating keyword importance.
    Higher weights mean more discriminative/important terms.

    Key Features:
        - SPLADE-style log(1 + ReLU) activation
        - Max-pooling over vocabulary for final weights
        - Subword token merging (max weight)
        - Top-K keyword extraction

    Attributes:
        MAX_LENGTH: Maximum tokens per chunk (512).
        STRIDE: Overlap for long texts (128 tokens).
        manager: Reference to ModelManager.

    Example:
        >>> encoder = SparseEncoder(manager)
        >>> keywords = encoder.get_keywords(text, top_k=10)
    """

    MAX_LENGTH = 512
    STRIDE = 128

    def __init__(self, manager: ModelManager) -> None:
        """Initialize the sparse encoder.

        Args:
            manager: ModelManager instance for model lifecycle.
        """
        self.manager = manager
        self._tokenizer: object | None = None
        self._model: object | None = None

    def _ensure_loaded(self) -> tuple[object, object]:
        """Ensure the sparse model is loaded.

        Returns:
            Tuple of (tokenizer, model).
        """
        if self._model is None:
            data = self.manager.load(ModelType.SPARSE)
            self._tokenizer = data["tokenizer"]
            self._model = data["model"]
        return self._tokenizer, self._model  # type: ignore

    def encode_tokens(
        self, text: str
    ) -> list[tuple[str, int, int, float]]:
        """Compute SPLADE weights for all tokens in the text.

        Processes the text through the sparse encoder and returns
        importance weights for each token. Subword tokens are merged
        using max-pooling.

        Args:
            text: Input text to encode.

        Returns:
            List of (word, char_start, char_end, weight) tuples.
            Weight is the SPLADE importance score (higher = more important).
        """
        tokenizer, model = self._ensure_loaded()

        encoding = tokenizer(  # type: ignore
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.MAX_LENGTH,
            stride=self.STRIDE,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
        )

        input_ids = encoding["input_ids"].to(self.manager.device)
        offset_mappings = encoding["offset_mapping"]

        with torch.no_grad():
            outputs = model(input_ids)  # type: ignore
            logits = outputs.logits
            # SPLADE-style: log(1 + ReLU(x)), max pooling over vocabulary
            token_weights = (
                torch.log(1 + torch.relu(logits)).max(dim=-1).values.cpu().numpy()
            )

        results: list[tuple[str, int, int, float]] = []

        for i in range(len(input_ids)):
            offsets = offset_mappings[i].numpy()
            weights = token_weights[i]
            word_ids = encoding.word_ids(i)

            current_wid: int | None = None
            current_weights: list[float] = []
            current_offsets: list[tuple[int, int]] = []

            for j, wid in enumerate(word_ids):
                if wid is None:
                    if current_weights:
                        self._add_sparse_result(
                            results, text, current_weights, current_offsets
                        )
                        current_weights = []
                        current_offsets = []
                    continue

                if wid != current_wid:
                    if current_weights:
                        self._add_sparse_result(
                            results, text, current_weights, current_offsets
                        )
                    current_wid = wid
                    current_weights = [float(weights[j])]
                    current_offsets = [(int(offsets[j][0]), int(offsets[j][1]))]
                else:
                    current_weights.append(float(weights[j]))
                    current_offsets.append((int(offsets[j][0]), int(offsets[j][1])))

            if current_weights:
                self._add_sparse_result(results, text, current_weights, current_offsets)

        return results

    def _add_sparse_result(
        self,
        results: list[tuple[str, int, int, float]],
        text: str,
        weights: list[float],
        offsets: list[tuple[int, int]],
    ) -> None:
        """Add a sparse result, merging subword tokens.

        Subword tokens (e.g., "Kündig" + "##ungsfrist") are merged by:
        1. Combining character spans
        2. Taking max weight across subwords

        Args:
            results: Output list to append to.
            text: Original input text.
            weights: Weights for each subword token.
            offsets: Character offsets for each subword token.
        """
        start = offsets[0][0]
        end = offsets[-1][1]
        word = text[start:end]

        if not word.strip():
            return

        # Max pooling over subword weights
        weight = max(weights)
        results.append((word, start, end, weight))

    def get_keywords(
        self, text: str, top_k: int = 10, min_weight: float = 1.0
    ) -> list[tuple[str, float]]:
        """Extract top-K keywords from text.

        Convenience method that encodes text and returns the most
        important keywords sorted by weight.

        Args:
            text: Input text to analyze.
            top_k: Maximum number of keywords to return.
            min_weight: Minimum weight threshold (filters noise).

        Returns:
            List of (keyword, weight) tuples, sorted by weight descending.
        """
        tokens = self.encode_tokens(text)
        filtered = [(w, weight) for w, _, _, weight in tokens if weight >= min_weight]
        sorted_kw = sorted(filtered, key=lambda x: x[1], reverse=True)
        return sorted_kw[:top_k]

    def aggregate_to_sentence(
        self, token_weights: list[tuple[str, float]], top_k: int = 10
    ) -> list[str]:
        """Aggregate token weights to sentence-level keywords.

        Selects the top-K tokens by weight as representative keywords
        for the sentence.

        Args:
            token_weights: List of (word, weight) tuples.
            top_k: Number of keywords to keep.

        Returns:
            List of top keyword strings.
        """
        sorted_kw = sorted(token_weights, key=lambda x: x[1], reverse=True)
        return [word for word, _ in sorted_kw[:top_k]]

    def unload(self) -> None:
        """Unload the model from memory.

        Clears local references and delegates to ModelManager
        for proper cleanup.
        """
        self._tokenizer = None
        self._model = None
        self.manager.unload(ModelType.SPARSE)
