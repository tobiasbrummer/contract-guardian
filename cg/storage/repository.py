"""
CRUD operations for documents and sentences.

This module implements the persistence layer for Contract Guardian, providing
asynchronous database operations for storing and retrieving documents with their
hierarchical structure (documents → sentences → tokens).

Architecture:
    DocumentRepository handles all database operations:
    - Document-level: save, load, delete entire document trees
    - Sentence-level: query sentences by content hash (for caching)
    - Schema management: automatic table creation and sqlite-vec extension loading

Caching Strategy:
    Content-based caching at two levels:
    1. Document-level: If a document's content_hash matches a stored document,
       skip all processing and return cached version
    2. Sentence-level: If a sentence's content_hash matches, reuse its embeddings
       even if the parent document is different (useful for template clauses)

Example:
    >>> repo = DocumentRepository(Path("contracts.db"))
    >>> await repo.initialize()
    >>> await repo.save_document(doc)
    >>> loaded = await repo.get_document(doc.id)
    >>> cached = await repo.get_by_hash(doc.content_hash)  # Cache hit

Note:
    All operations are async using aiosqlite for non-blocking I/O.
    The repository handles sqlite-vec extension gracefully - if not available,
    vector search falls back to VectorStore returning empty results.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite

from cg.models.document import (
    DocumentInfo,
    EntityInfo,
    SentenceInfo,
    TokenInfo,
)
from cg.storage.schema import SCHEMA_SQL, VECTOR_SCHEMA_SQL

if TYPE_CHECKING:
    from cg.models.config import Settings

logger = logging.getLogger(__name__)


class DocumentRepository:
    """
    CRUD for documents and sentences with async SQLite operations.

    This repository manages the full document hierarchy:
    - DocumentInfo (root level, unique by id and content_hash)
    - SentenceInfo (children of documents, with embeddings and entities)
    - TokenInfo (children of sentences, with fine-grained embeddings)

    Database Schema:
        documents: Core document metadata and full text
        sentences: Sentence data with embeddings stored as BLOB
        tokens: Token-level data for word-level analysis

    Attributes:
        db_path: Path to SQLite database file
        _initialized: Whether schema has been created

    Thread Safety:
        Each async method creates its own connection, so multiple
        coroutines can safely call methods concurrently.

    Example:
        >>> repo = DocumentRepository(Path("./data/contracts.db"))
        >>> await repo.initialize()  # Creates tables if needed
        >>>
        >>> # Save document
        >>> doc_id = await repo.save_document(doc_info)
        >>>
        >>> # Load by ID or content hash
        >>> doc = await repo.get_document(doc_id)
        >>> cached = await repo.get_by_hash("sha256:abc123...")
        >>>
        >>> # Sentence-level cache lookup
        >>> result = await repo.find_sentence_by_hash("sha256:def456...")
        >>> if result:
        ...     doc_id, sentence = result
    """

    def __init__(self, db_path: Path) -> None:
        """
        Initialize repository with database path.

        Args:
            db_path: Path to SQLite database file. Parent directories
                     will be created automatically on initialize().

        Note:
            Does not create database or tables until initialize() is called.
        """
        self.db_path = db_path
        self._initialized = False

    async def initialize(self) -> None:
        """
        Initialize database schema and optionally load vector extension.

        Creates:
            - Parent directories if needed
            - All tables defined in SCHEMA_SQL
            - Vector tables (VECTOR_SCHEMA_SQL) if sqlite-vec is available

        Note:
            Safe to call multiple times - uses _initialized flag to skip
            redundant initialization. Vector extension failure is logged
            as warning, not raised as error.
        """
        if self._initialized:
            return

        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(SCHEMA_SQL)
            await db.commit()

            # Try to load sqlite-vec extension
            try:
                await db.enable_load_extension(True)
                # Extension path may vary by system
                await db.load_extension("vec0")
                await db.executescript(VECTOR_SCHEMA_SQL)
                await db.commit()
                logger.info("sqlite-vec extension loaded")
            except Exception as e:
                logger.warning("sqlite-vec not available: %s", e)

        self._initialized = True

    async def save_document(self, doc: DocumentInfo) -> str:
        """
        Save document with all sentences and tokens to database.

        Persists the entire document hierarchy in a single transaction:
        1. Insert/replace document record
        2. For each sentence: insert with serialized embeddings and entities
        3. For each token in sentence: insert with all linguistic features

        Args:
            doc: DocumentInfo with populated sentences and tokens

        Returns:
            Document ID (same as doc.id)

        Note:
            Uses INSERT OR REPLACE - calling with same doc.id will overwrite.
            Entities are JSON-serialized for storage. Dense vectors are stored
            as binary BLOBs (see document.py for format).
        """
        async with aiosqlite.connect(self.db_path) as db:
            # Insert document
            await db.execute(
                """
                INSERT OR REPLACE INTO documents
                (id, source_path, source_type, content_hash, full_text, created_at, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.id,
                    doc.source_path,
                    doc.source_type,
                    doc.content_hash,
                    doc.full_text,
                    doc.created_at,
                    "{}",
                ),
            )

            # Insert sentences
            for sent in doc.sentences:
                cursor = await db.execute(
                    """
                    INSERT OR REPLACE INTO sentences
                    (doc_id, idx, text, content_hash, char_start, char_end,
                     dense_vec, sparse_keywords, entities)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc.id,
                        sent.idx,
                        sent.text,
                        sent.content_hash,
                        sent.char_offset[0],
                        sent.char_offset[1],
                        sent.dense_vec,
                        json.dumps(sent.sparse_keywords),
                        json.dumps([e.model_dump() for e in sent.entities]),
                    ),
                )
                sentence_id = cursor.lastrowid

                # Insert tokens
                for token in sent.tokens:
                    await db.execute(
                        """
                        INSERT OR REPLACE INTO tokens
                        (sentence_id, idx, text, original_text, content_hash,
                         char_start, char_end, pos, dep, lemma, head_idx,
                         ent_type, ent_text, sparse_weight, dense_vec)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sentence_id,
                            token.in_sentence_idx,
                            token.text,
                            token.original_text,
                            token.content_hash,
                            token.char_offset[0],
                            token.char_offset[1],
                            token.pos,
                            token.dep,
                            token.lemma,
                            token.head_idx,
                            token.ent_type,
                            token.ent_text,
                            token.sparse_weight,
                            token.dense_vec,
                        ),
                    )

            await db.commit()

        logger.info("Saved document %s with %d sentences", doc.id, len(doc.sentences))
        return doc.id

    async def get_document(self, doc_id: str) -> DocumentInfo | None:
        """
        Load document by ID with all sentences and tokens.

        Reconstructs the full document hierarchy from database:
        1. Fetch document record
        2. Fetch all sentences for document (ordered by idx)
        3. For each sentence, fetch all tokens (ordered by idx)
        4. Deserialize JSON fields (entities, sparse_keywords)

        Args:
            doc_id: Document UUID

        Returns:
            Fully populated DocumentInfo, or None if not found

        Note:
            Token global_idx is reset to 0 on load - must be recalculated
            if needed for cross-sentence token references.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row

            # Get document
            async with db.execute(
                "SELECT * FROM documents WHERE id = ?", (doc_id,)
            ) as cursor:
                row = await cursor.fetchone()
                if not row:
                    return None

            doc = DocumentInfo(
                id=row["id"],
                source_path=row["source_path"] or "",
                source_type=row["source_type"] or "text",
                full_text=row["full_text"] or "",
                created_at=row["created_at"] or "",
                content_hash=row["content_hash"] or "",
            )

            # Get sentences
            async with db.execute(
                "SELECT * FROM sentences WHERE doc_id = ? ORDER BY idx", (doc_id,)
            ) as cursor:
                sent_rows = await cursor.fetchall()

            for sent_row in sent_rows:
                sent = SentenceInfo(
                    idx=sent_row["idx"],
                    text=sent_row["text"],
                    char_offset=(sent_row["char_start"], sent_row["char_end"]),
                    content_hash=sent_row["content_hash"] or "",
                    dense_vec=sent_row["dense_vec"] or b"",
                    sparse_keywords=json.loads(sent_row["sparse_keywords"] or "[]"),
                    entities=[
                        EntityInfo(**e)
                        for e in json.loads(sent_row["entities"] or "[]")
                    ],
                )

                # Get tokens for this sentence
                async with db.execute(
                    "SELECT * FROM tokens WHERE sentence_id = ? ORDER BY idx",
                    (sent_row["id"],),
                ) as cursor:
                    token_rows = await cursor.fetchall()

                for i, token_row in enumerate(token_rows):
                    token = TokenInfo(
                        text=token_row["text"],
                        original_text=token_row["original_text"] or "",
                        char_offset=(token_row["char_start"], token_row["char_end"]),
                        content_hash=token_row["content_hash"] or "",
                        global_idx=0,  # Will be recalculated
                        sentence_idx=sent.idx,
                        in_sentence_idx=token_row["idx"],
                        pos=token_row["pos"] or "",
                        dep=token_row["dep"] or "",
                        lemma=token_row["lemma"] or "",
                        head_idx=token_row["head_idx"] or -1,
                        ent_type=token_row["ent_type"] or "",
                        ent_text=token_row["ent_text"] or "",
                        sparse_weight=token_row["sparse_weight"] or 0.0,
                        dense_vec=token_row["dense_vec"] or b"",
                    )
                    sent.tokens.append(token)

                doc.sentences.append(sent)

            return doc

    async def get_by_hash(self, content_hash: str) -> DocumentInfo | None:
        """
        Find document by content hash (cache hit).

        This is the primary caching mechanism: if a document with the same
        normalized content exists, return it instead of reprocessing.

        Args:
            content_hash: SHA-256 hash of normalized document content

        Returns:
            Cached DocumentInfo if found, None otherwise

        Example:
            >>> # Check cache before processing
            >>> existing = await repo.get_by_hash(hasher.hash_text(normalized_text))
            >>> if existing:
            ...     return existing  # Skip all NLP processing
        """
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT id FROM documents WHERE content_hash = ?", (content_hash,)
            ) as cursor:
                row = await cursor.fetchone()
                if not row:
                    return None
                return await self.get_document(row[0])

    async def find_sentence_by_hash(
        self, content_hash: str
    ) -> tuple[str, SentenceInfo] | None:
        """
        Find sentence by content hash (sentence-level cache).

        Enables reuse of sentence embeddings across documents. Common use case:
        template clauses that appear in many contracts can share embeddings.

        Args:
            content_hash: SHA-256 hash of normalized sentence text

        Returns:
            Tuple of (doc_id, SentenceInfo) if found, None otherwise.
            Note: Returns sentence WITHOUT tokens (tokens not loaded).

        Example:
            >>> # Check if sentence already processed
            >>> result = await repo.find_sentence_by_hash(sentence_hash)
            >>> if result:
            ...     doc_id, cached_sentence = result
            ...     # Reuse cached_sentence.dense_vec instead of re-encoding
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT doc_id, * FROM sentences WHERE content_hash = ? LIMIT 1",
                (content_hash,),
            ) as cursor:
                row = await cursor.fetchone()
                if not row:
                    return None

                sent = SentenceInfo(
                    idx=row["idx"],
                    text=row["text"],
                    char_offset=(row["char_start"], row["char_end"]),
                    content_hash=row["content_hash"] or "",
                    dense_vec=row["dense_vec"] or b"",
                    sparse_keywords=json.loads(row["sparse_keywords"] or "[]"),
                    entities=[
                        EntityInfo(**e) for e in json.loads(row["entities"] or "[]")
                    ],
                )
                return (row["doc_id"], sent)

    async def delete_document(self, doc_id: str) -> bool:
        """
        Delete document and all related data via cascading.

        Removes document and relies on ON DELETE CASCADE for cleanup:
        - Sentences referencing this document
        - Tokens referencing those sentences

        Args:
            doc_id: Document UUID to delete

        Returns:
            True if document was deleted, False if not found
        """
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "DELETE FROM documents WHERE id = ?", (doc_id,)
            )
            await db.commit()
            return cursor.rowcount > 0
