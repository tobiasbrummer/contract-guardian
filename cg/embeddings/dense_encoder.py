"""Jina v3 dense embeddings with sliding window and SLERP stitching.

This module provides dense semantic embeddings using the Jina v3 model.
It handles long documents via a sliding window approach with weighted
averaging (SLERP-like) for overlapping regions.

CRITICAL DESIGN DECISION - Task-Based Vector Spaces:
    Jina v3 uses task prefixes that produce DIFFERENT vector spaces:
    
    - retrieval.passage: Broader vector space optimized for retrieval.
        Use for storing/indexing documents.
    - text-matching: Tighter vector space optimized for similarity.
        Use for comparing sentences during diff analysis.
    
    V2 Bug: Using the same task everywhere caused all vectors to be
    too similar (>0.95), making meaningful comparison impossible.
    
    Solution: Use retrieval.passage for storage, text-matching for
    on-the-fly comparisons during analysis.

Sliding Window Algorithm:
    For texts longer than 8192 tokens:
    1. Process in overlapping chunks (stride=6000)
    2. Track which chunk each token came from
    3. Weight tokens by position (center = highest weight)
    4. Merge overlapping tokens with weighted average

Output Format:
    All encoding methods return token-level data:
    [(word, char_start, char_end, vector), ...]
    
    - word: The text of the token
    - char_start/end: Character offsets in original text
    - vector: 1024-dimensional normalized float32 array

Example:
    >>> from cg.embeddings import DenseEncoder, ModelManager
    >>> from cg.models import Settings
    >>>
    >>> manager = ModelManager(Settings())
    >>> encoder = DenseEncoder(manager)
    >>>
    >>> # For storage
    >>> tokens = encoder.encode_tokens_for_storage("Der Vertrag beginnt...")
    >>>
    >>> # For comparison
    >>> tokens = encoder.encode_tokens_for_matching("Der Vertrag startet...")
    >>>
    >>> # Aggregate to sentence
    >>> sentence_vec = encoder.aggregate_to_sentence([t[3] for t in tokens])
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from cg.embeddings.model_manager import ModelManager, ModelType

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Jina v3 task types - these produce different vector spaces!
JinaTask = Literal["retrieval.passage", "text-matching"]


class DenseEncoder:
    """Jina v3 dense embeddings with sliding window and SLERP stitching.

    This encoder wraps the Jina v3 model to provide token-level and
    sentence-level dense embeddings. It handles long documents via
    sliding window processing.

    Key Features:
        - Task-aware encoding (retrieval vs matching)
        - Sliding window for documents > 8192 tokens
        - Position-weighted merging for overlapping regions
        - L2-normalized output vectors

    Attributes:
        MAX_LENGTH: Maximum tokens per chunk (8192 for Jina v3).
        STRIDE: Overlap between chunks (6000 tokens).
        manager: Reference to ModelManager for loading/unloading.

    Example:
        >>> encoder = DenseEncoder(manager)
        >>> tokens = encoder.encode_tokens_for_matching(text)
        >>> vec = encoder.aggregate_to_sentence([t[3] for t in tokens])
    """

    MAX_LENGTH = 8192
    STRIDE = 6000

    def __init__(self, manager: ModelManager) -> None:
        """Initialize the dense encoder.

        Args:
            manager: ModelManager instance for model lifecycle.
        """
        self.manager = manager
        self._tokenizer: object | None = None
        self._model: object | None = None

    def _ensure_loaded(self) -> tuple[object, object]:
        """Ensure the Jina v3 model is loaded.

        Returns:
            Tuple of (tokenizer, model).
        """
        if self._model is None:
            data = self.manager.load(ModelType.DENSE)
            self._tokenizer = data["tokenizer"]
            self._model = data["model"]
        return self._tokenizer, self._model  # type: ignore

    def encode_tokens_for_storage(
        self, text: str
    ) -> list[tuple[str, int, int, NDArray[np.float32]]]:
        """Encode tokens for storage/indexing in the database.

        Uses the 'retrieval.passage' task which produces a broader
        vector space optimized for retrieval scenarios.

        Args:
            text: Input text to encode.

        Returns:
            List of (word, char_start, char_end, vector) tuples.
            Vectors are 1024-dim L2-normalized float32 arrays.
        """
        return self._encode_tokens(text, task="retrieval.passage")

    def encode_tokens_for_matching(
        self, text: str
    ) -> list[tuple[str, int, int, NDArray[np.float32]]]:
        """Encode tokens for similarity comparison during analysis.

        Uses the 'text-matching' task which produces a tighter vector
        space optimized for direct similarity comparison.

        Args:
            text: Input text to encode.

        Returns:
            List of (word, char_start, char_end, vector) tuples.
            Vectors are 1024-dim L2-normalized float32 arrays.
        """
        return self._encode_tokens(text, task="text-matching")

    def _encode_tokens(
        self, text: str, task: JinaTask = "retrieval.passage"
    ) -> list[tuple[str, int, int, NDArray[np.float32]]]:
        """Internal token encoding with sliding window processing.

        This is the core encoding method that handles:
        1. Adding the Jina v3 task prefix
        2. Tokenization with offset mapping
        3. Sliding window for long texts
        4. Position-weighted merging of overlaps
        5. L2 normalization of final vectors

        Args:
            text: Input text to encode.
            task: Jina v3 task prefix ('retrieval.passage' or 'text-matching').

        Returns:
            List of (word, char_start, char_end, vector) tuples.
        """
        tokenizer, model = self._ensure_loaded()

        # Jina v3 task prefix
        task_text = f"<|{task}|>{text}"

        # Full tokenization for offset mapping
        full_encoding = tokenizer(  # type: ignore
            task_text, return_tensors="pt", return_offsets_mapping=True
        )
        input_ids = full_encoding["input_ids"][0]
        offset_mapping = full_encoding["offset_mapping"][0].numpy()
        full_word_ids = full_encoding.word_ids(batch_index=0)
        total_tokens = len(input_ids)

        # Adjust offsets for task prefix (remove prefix offset)
        prefix_len = len(f"<|{task}|>")
        adjusted_offsets = []
        for start, end in offset_mapping:
            if start >= prefix_len:
                adjusted_offsets.append((start - prefix_len, end - prefix_len))
            else:
                adjusted_offsets.append((0, 0))  # Skip prefix tokens
        offset_mapping = np.array(adjusted_offsets)

        word_embeddings: dict[int, list[tuple[torch.Tensor, float]]] = {}
        word_infos: dict[int, tuple[str, tuple[int, int]]] = {}

        # Sliding window processing for long texts
        for start_idx in range(0, total_tokens, self.STRIDE):
            end_idx = min(start_idx + self.MAX_LENGTH, total_tokens)
            chunk_ids = input_ids[start_idx:end_idx].unsqueeze(0).to(self.manager.device)

            with torch.no_grad():
                outputs = model(input_ids=chunk_ids)  # type: ignore
                token_embeddings = outputs.last_hidden_state[0].cpu()

            chunk_word_ids = full_word_ids[start_idx:end_idx]

            current_wid: int | None = None
            current_vecs: list[torch.Tensor] = []
            current_indices: list[int] = []

            for i, wid in enumerate(chunk_word_ids):
                if wid is None:
                    continue

                if wid != current_wid:
                    if current_vecs and current_wid is not None:
                        self._store_word(
                            word_embeddings,
                            word_infos,
                            current_wid,
                            current_vecs,
                            current_indices,
                            text,
                            offset_mapping,
                            start_idx,
                            end_idx,
                        )
                    current_wid = wid
                    current_vecs = []
                    current_indices = []

                current_vecs.append(token_embeddings[i])
                current_indices.append(start_idx + i)

            if current_vecs and current_wid is not None:
                self._store_word(
                    word_embeddings,
                    word_infos,
                    current_wid,
                    current_vecs,
                    current_indices,
                    text,
                    offset_mapping,
                    start_idx,
                    end_idx,
                )

            if end_idx >= total_tokens:
                break

        # Merge overlapping windows with weighted average
        final_tokens: list[tuple[str, int, int, NDArray[np.float32]]] = []

        for wid in sorted(word_embeddings.keys()):
            vecs = word_embeddings[wid]
            text_str, (char_start, char_end) = word_infos[wid]

            if not text_str.strip():
                continue

            # Weighted merge of vectors from different windows
            final_vec = vecs[0][0]
            total_weight = vecs[0][1]

            for vec, weight in vecs[1:]:
                # SLERP-like weighted combination
                final_vec = final_vec * total_weight + vec * weight
                total_weight += weight
                final_vec = final_vec / total_weight

            # L2 normalize - convert to float32 first (BFloat16 doesn't support numpy)
            vec_np = final_vec.float().cpu().numpy().astype(np.float32)
            norm = np.linalg.norm(vec_np)
            if norm > 0:
                vec_np = vec_np / norm

            final_tokens.append((text_str, char_start, char_end, vec_np))

        return final_tokens

    def _store_word(
        self,
        store: dict[int, list[tuple[torch.Tensor, float]]],
        infos: dict[int, tuple[str, tuple[int, int]]],
        wid: int,
        vecs: list[torch.Tensor],
        indices: list[int],
        text: str,
        offsets: NDArray[np.int64],
        chunk_start: int,
        chunk_end: int,
    ) -> None:
        """Store word embedding with position-based weight.

        Words near the center of a chunk get higher weight than those
        at the edges. This improves merging quality for overlapping regions.

        Args:
            store: Dict mapping word_id to list of (vector, weight) tuples.
            infos: Dict mapping word_id to (text, (start, end)) tuples.
            wid: Word ID from tokenizer.
            vecs: List of subword token embeddings for this word.
            indices: Global token indices for this word.
            text: Original input text.
            offsets: Character offset mapping array.
            chunk_start: Start index of current chunk.
            chunk_end: End index of current chunk.
        """
        start_global = indices[0]
        end_global = indices[-1]

        char_start = int(offsets[start_global][0])
        char_end = int(offsets[end_global][1])

        # Skip if offsets are invalid (prefix tokens)
        if char_start == 0 and char_end == 0:
            return

        word_str = text[char_start:char_end]
        mean_vec = torch.stack(vecs).mean(dim=0)

        # Weight based on position in chunk (center = higher weight)
        chunk_len = chunk_end - chunk_start
        rel_pos = (indices[len(indices) // 2] - chunk_start) / chunk_len
        weight = 1.0 - 2.0 * abs(0.5 - rel_pos)
        weight = max(0.1, weight)

        if wid not in store:
            store[wid] = []
            infos[wid] = (word_str, (char_start, char_end))

        store[wid].append((mean_vec, weight))

    def aggregate_to_sentence(
        self, token_vecs: list[NDArray[np.float32]]
    ) -> NDArray[np.float32]:
        """Aggregate token vectors to a single sentence vector.

        Uses normalized mean pooling: average all token vectors,
        then L2-normalize the result.

        Args:
            token_vecs: List of token embedding vectors.

        Returns:
            1024-dim L2-normalized sentence embedding.

        Raises:
            ValueError: If token_vecs is empty.
        """
        if not token_vecs:
            raise ValueError("No tokens to aggregate")

        stacked = np.stack(token_vecs)
        mean_vec = np.mean(stacked, axis=0)
        norm = np.linalg.norm(mean_vec)

        if norm > 0:
            mean_vec = mean_vec / norm

        return mean_vec.astype(np.float32)

    @staticmethod
    def slerp(v0: torch.Tensor, v1: torch.Tensor, t: float = 0.5) -> torch.Tensor:
        """Spherical Linear Interpolation between two vectors.

        Used for smooth blending of vectors from overlapping windows.
        SLERP maintains constant angular velocity, unlike linear interpolation.

        Args:
            v0: First vector.
            v1: Second vector.
            t: Interpolation parameter (0=v0, 1=v1, 0.5=midpoint).

        Returns:
            Interpolated vector.
        """
        v0_norm = v0 / torch.norm(v0)
        v1_norm = v1 / torch.norm(v1)

        dot = torch.clamp(torch.dot(v0_norm.flatten(), v1_norm.flatten()), -1.0, 1.0)
        theta = torch.acos(dot)

        if theta.abs() < 1e-6:
            return v0 * (1 - t) + v1 * t

        sin_theta = torch.sin(theta)
        return (torch.sin((1 - t) * theta) * v0 + torch.sin(t * theta) * v1) / sin_theta

    def unload(self) -> None:
        """Unload the model from memory.

        Clears local references and delegates to ModelManager
        for proper GPU memory cleanup.
        """
        self._tokenizer = None
        self._model = None
        self.manager.unload(ModelType.DENSE)
