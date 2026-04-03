"""
sqlite-vec wrapper for vector search on sentence and word level.

This module provides high-performance vector similarity search using the
sqlite-vec extension. It enables:
- Sentence-level search: Find semantically similar sentences across documents
- Token-level search: Fine-grained word alignment within sentences

Architecture:
    VectorStore wraps sqlite-vec's virtual table functionality:
    - sentence_vectors: Index for sentence-level embeddings (fast matching)
    - token_vectors: Index for token-level embeddings (detailed analysis)

Vector Math:
    sqlite-vec returns L2 distance by default. For cosine similarity with
    normalized vectors (as Jina produces), we convert:
        similarity = 1.0 - (distance / 2.0)

    This works because for unit vectors:
        ||a - b||² = 2 - 2⟨a,b⟩
        distance = ||a - b||
        cosine = 1 - distance²/2 ≈ 1 - distance/2 (approximation)

Graceful Degradation:
    If sqlite-vec extension is not available:
    - All search methods return empty lists
    - All insert methods silently succeed
    - System continues with fallback (slower Python-based search)

Example:
    >>> store = VectorStore(Path("contracts.db"))
    >>> await store.initialize()  # Loads extension
    >>> if store.available:
    ...     await store.add_sentence_vector(123, embedding)
    ...     results = await store.search_similar_sentences(query_vec)
"""

from __future__ import annotations

import logging
from pathlib import Path

import aiosqlite
import numpy as np
from numpy.typing import NDArray

from cg.storage.schema import EMBEDDING_DIM

logger = logging.getLogger(__name__)


class VectorStore:
    """
    sqlite-vec wrapper for vector search on sentence and word level.

    Provides async vector similarity search using sqlite-vec extension.
    Operates at two granularities:
    - Sentence vectors: Fast semantic matching for finding related clauses
    - Token vectors: Word-level alignment for detailed diff analysis

    Attributes:
        db_path: Path to SQLite database file
        _vec_available: Whether sqlite-vec extension loaded successfully

    Search Thresholds:
        - Sentences: 0.4 default (broader matching for semantic similarity)
        - Tokens: 0.5 default (tighter matching for word alignment)

    Example:
        >>> store = VectorStore(Path("contracts.db"))
        >>> success = await store.initialize()
        >>>
        >>> # Sentence search
        >>> await store.add_sentence_vector(sent_id, sent_embedding)
        >>> matches = await store.search_similar_sentences(query_vec, limit=10)
        >>> for sentence_id, similarity in matches:
        ...     print(f"Sentence {sentence_id}: {similarity:.2f}")
        >>>
        >>> # Token search within sentence
        >>> matches = await store.search_tokens_in_sentence(
        ...     query_vec, sentence_id=42, limit=5
        ... )
    """

    def __init__(self, db_path: Path) -> None:
        """
        Initialize vector store with database path.

        Args:
            db_path: Path to SQLite database file (must exist and have
                     base schema already created by DocumentRepository)
        """
        self.db_path = db_path
        self._vec_available = False

    async def initialize(self) -> bool:
        """
        Initialize and check if sqlite-vec is available.

        Attempts to load the sqlite-vec extension. If successful, vector
        search is available. If not, the store operates in degraded mode
        where all operations silently succeed but return no results.

        Returns:
            True if sqlite-vec loaded successfully, False otherwise
        """
        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.enable_load_extension(True)
                await db.load_extension("vec0")
                self._vec_available = True
                logger.info("sqlite-vec initialized")
                return True
        except Exception as e:
            logger.warning("sqlite-vec not available: %s", e)
            self._vec_available = False
            return False

    @property
    def available(self) -> bool:
        """
        Check if vector search is available.

        Returns:
            True if sqlite-vec extension is loaded, False otherwise
        """
        return self._vec_available

    # === Sentence-Level (fast matching) ===

    async def add_sentence_vector(
        self, sentence_id: int, vector: NDArray[np.float32]
    ) -> None:
        """
        Add sentence vector to index.

        Args:
            sentence_id: Database ID from sentences table
            vector: Embedding vector (must be EMBEDDING_DIM dimensions)

        Raises:
            ValueError: If vector has wrong dimensions
        """
        if not self._vec_available:
            return

        if vector.shape[0] != EMBEDDING_DIM:
            raise ValueError(f"Expected {EMBEDDING_DIM} dims, got {vector.shape[0]}")

        async with aiosqlite.connect(self.db_path) as db:
            await db.enable_load_extension(True)
            await db.load_extension("vec0")
            await db.execute(
                "INSERT OR REPLACE INTO sentence_vectors (sentence_id, embedding) VALUES (?, ?)",
                (sentence_id, vector.tobytes()),
            )
            await db.commit()

    async def add_sentence_vectors_batch(
        self, vectors: list[tuple[int, NDArray[np.float32]]]
    ) -> None:
        """
        Batch insert sentence vectors for efficiency.

        More efficient than individual inserts - uses single transaction.

        Args:
            vectors: List of (sentence_id, embedding) tuples
        """
        if not self._vec_available or not vectors:
            return

        async with aiosqlite.connect(self.db_path) as db:
            await db.enable_load_extension(True)
            await db.load_extension("vec0")
            await db.executemany(
                "INSERT OR REPLACE INTO sentence_vectors (sentence_id, embedding) VALUES (?, ?)",
                [(sid, vec.tobytes()) for sid, vec in vectors],
            )
            await db.commit()

    async def search_similar_sentences(
        self,
        query_vector: NDArray[np.float32],
        limit: int = 10,
        threshold: float = 0.4,
    ) -> list[tuple[int, float]]:
        """
        Find similar sentences using vector search.

        Args:
            query_vector: Query embedding (from encode_tokens_for_matching)
            limit: Maximum results to return
            threshold: Minimum similarity score (0.0 to 1.0)

        Returns:
            List of (sentence_id, similarity_score) tuples, sorted by score

        Note:
            Fetches limit*2 candidates then filters by threshold to ensure
            we get enough high-quality matches.
        """
        if not self._vec_available:
            return []

        async with aiosqlite.connect(self.db_path) as db:
            await db.enable_load_extension(True)
            await db.load_extension("vec0")

            # sqlite-vec uses distance (lower is better), convert to similarity
            async with db.execute(
                """
                SELECT sentence_id, distance
                FROM sentence_vectors
                WHERE embedding MATCH ?
                ORDER BY distance
                LIMIT ?
                """,
                (query_vector.tobytes(), limit * 2),  # Get more, filter by threshold
            ) as cursor:
                rows = await cursor.fetchall()

        # Convert distance to similarity score (cosine: 1 - distance/2)
        results = []
        for sentence_id, distance in rows:
            similarity = 1.0 - (distance / 2.0)
            if similarity >= threshold:
                results.append((sentence_id, similarity))

        return results[:limit]

    # === Token-Level (detailed analysis) ===

    async def add_token_vector(
        self, token_id: int, vector: NDArray[np.float32]
    ) -> None:
        """
        Add token vector to index for word-level search.

        Args:
            token_id: Database ID from tokens table
            vector: Token embedding (must be EMBEDDING_DIM dimensions)

        Raises:
            ValueError: If vector has wrong dimensions
        """
        if not self._vec_available:
            return

        if vector.shape[0] != EMBEDDING_DIM:
            raise ValueError(f"Expected {EMBEDDING_DIM} dims, got {vector.shape[0]}")

        async with aiosqlite.connect(self.db_path) as db:
            await db.enable_load_extension(True)
            await db.load_extension("vec0")
            await db.execute(
                "INSERT OR REPLACE INTO token_vectors (token_id, embedding) VALUES (?, ?)",
                (token_id, vector.tobytes()),
            )
            await db.commit()

    async def add_token_vectors_batch(
        self, vectors: list[tuple[int, NDArray[np.float32]]]
    ) -> None:
        """
        Batch insert token vectors for efficiency.

        Args:
            vectors: List of (token_id, embedding) tuples
        """
        if not self._vec_available or not vectors:
            return

        async with aiosqlite.connect(self.db_path) as db:
            await db.enable_load_extension(True)
            await db.load_extension("vec0")
            await db.executemany(
                "INSERT OR REPLACE INTO token_vectors (token_id, embedding) VALUES (?, ?)",
                [(tid, vec.tobytes()) for tid, vec in vectors],
            )
            await db.commit()

    async def search_similar_tokens(
        self,
        query_vector: NDArray[np.float32],
        limit: int = 10,
        threshold: float = 0.5,
    ) -> list[tuple[int, float]]:
        """
        Find similar tokens across all documents.

        Args:
            query_vector: Query embedding
            limit: Maximum results to return
            threshold: Minimum similarity score (0.0 to 1.0)

        Returns:
            List of (token_id, similarity_score) tuples
        """
        if not self._vec_available:
            return []

        async with aiosqlite.connect(self.db_path) as db:
            await db.enable_load_extension(True)
            await db.load_extension("vec0")

            async with db.execute(
                """
                SELECT token_id, distance
                FROM token_vectors
                WHERE embedding MATCH ?
                ORDER BY distance
                LIMIT ?
                """,
                (query_vector.tobytes(), limit * 2),
            ) as cursor:
                rows = await cursor.fetchall()

        results = []
        for token_id, distance in rows:
            similarity = 1.0 - (distance / 2.0)
            if similarity >= threshold:
                results.append((token_id, similarity))

        return results[:limit]

    async def search_tokens_in_sentence(
        self,
        query_vector: NDArray[np.float32],
        sentence_id: int,
        limit: int = 5,
    ) -> list[tuple[int, float]]:
        """
        Search tokens only in a specific sentence (for word alignment).

        Used during diff analysis to find which token in the aligned
        sentence best matches a token from the other document.

        Args:
            query_vector: Token embedding to match
            sentence_id: Limit search to tokens in this sentence
            limit: Maximum results to return

        Returns:
            List of (token_id, similarity_score) tuples
        """
        if not self._vec_available:
            return []

        async with aiosqlite.connect(self.db_path) as db:
            await db.enable_load_extension(True)
            await db.load_extension("vec0")

            # Join with tokens table to filter by sentence
            async with db.execute(
                """
                SELECT tv.token_id, tv.distance
                FROM token_vectors tv
                JOIN tokens t ON tv.token_id = t.id
                WHERE t.sentence_id = ?
                  AND tv.embedding MATCH ?
                ORDER BY tv.distance
                LIMIT ?
                """,
                (sentence_id, query_vector.tobytes(), limit),
            ) as cursor:
                rows = await cursor.fetchall()

        return [(token_id, 1.0 - (distance / 2.0)) for token_id, distance in rows]

    async def search_tokens_in_document(
        self,
        query_vector: NDArray[np.float32],
        doc_id: str,
        limit: int = 20,
    ) -> list[tuple[int, float]]:
        """
        Search tokens in a document (for re-alignment).

        Searches all tokens across all sentences in a document.
        Useful for finding where content moved to a different section.

        Args:
            query_vector: Token embedding to match
            doc_id: Document UUID to search within
            limit: Maximum results to return

        Returns:
            List of (token_id, similarity_score) tuples
        """
        if not self._vec_available:
            return []

        async with aiosqlite.connect(self.db_path) as db:
            await db.enable_load_extension(True)
            await db.load_extension("vec0")

            # Join with tokens and sentences to filter by document
            async with db.execute(
                """
                SELECT tv.token_id, tv.distance
                FROM token_vectors tv
                JOIN tokens t ON tv.token_id = t.id
                JOIN sentences s ON t.sentence_id = s.id
                WHERE s.doc_id = ?
                  AND tv.embedding MATCH ?
                ORDER BY tv.distance
                LIMIT ?
                """,
                (doc_id, query_vector.tobytes(), limit),
            ) as cursor:
                rows = await cursor.fetchall()

        return [(token_id, 1.0 - (distance / 2.0)) for token_id, distance in rows]
