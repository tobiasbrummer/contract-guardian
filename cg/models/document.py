"""Document data models for Contract Guardian.

This module defines the core data structures for representing documents
at multiple granularity levels: tokens (words), sentences, and full documents.

Data Model Hierarchy:
    DocumentInfo
    └── SentenceInfo (list)
        └── TokenInfo (list)
        └── EntityInfo (list)

Design Principles:
    1. Immutable after creation (Pydantic frozen models)
    2. Embeddings stored as bytes for efficient serialization
    3. All character offsets reference original document text
    4. Hash fields enable fast change detection and caching

Serialization:
    All models support JSON serialization via Pydantic. Dense vectors
    are stored as bytes and must be converted via get_dense_vec()/set_dense_vec().

Example:
    >>> from cg.models.document import TokenInfo, SentenceInfo
    >>> token = TokenInfo(
    ...     text="Vertrag",
    ...     original_text="Vertrag",
    ...     char_offset=(0, 7),
    ...     global_idx=0,
    ...     sentence_idx=0,
    ...     in_sentence_idx=0,
    ...     pos="NOUN",
    ...     lemma="Vertrag"
    ... )
    >>> sentence = SentenceInfo(
    ...     idx=0,
    ...     text="Der Vertrag beginnt am 1. Januar.",
    ...     char_offset=(0, 33),
    ...     tokens=[token]
    ... )
"""

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field


class TokenInfo(BaseModel):
    """A single word/token with all linguistic and embedding metadata.

    Tokens are the atomic units of text analysis. Each token carries:
    - Position information (character offsets, indices)
    - Linguistic annotations (POS, dependency, lemma)
    - Entity information (if part of a named entity)
    - Dense and sparse embeddings for similarity computation

    Attributes:
        text: Cleaned/normalized token text.
        original_text: Original text before any normalization.
        char_offset: (start, end) character positions in source document.
        content_hash: SHA-256 hash for change detection.
        global_idx: Token index across entire document.
        sentence_idx: Index of containing sentence.
        in_sentence_idx: Token index within its sentence.
        pos: Part-of-speech tag (NOUN, VERB, ADJ, NUM, PROPN, etc.).
        dep: Dependency relation (nsubj, dobj, ROOT, etc.).
        lemma: Dictionary/base form of the word.
        head_idx: Index of syntactic head token (for dependency tree).
        ent_type: Named entity type if token is part of an entity.
        ent_text: Full text of the entity (may span multiple tokens).
        dense_vec: Serialized 1024-dim Jina v3 embedding.
        sparse_weight: SPLADE importance weight for this token.

    Example:
        >>> token = TokenInfo(
        ...     text="100",
        ...     original_text="100",
        ...     char_offset=(45, 48),
        ...     global_idx=10,
        ...     sentence_idx=1,
        ...     in_sentence_idx=5,
        ...     pos="NUM",
        ...     ent_type="money",
        ...     ent_text="100 Euro"
        ... )
    """

    text: str
    original_text: str
    char_offset: tuple[int, int]

    # Hash for fast change detection
    content_hash: str = ""

    # Indices
    global_idx: int
    sentence_idx: int
    in_sentence_idx: int

    # SpaCy annotations (POS-Tagging + Dependency Parsing)
    pos: str = ""  # NOUN, VERB, ADJ, ADV, NUM, PROPN, etc.
    dep: str = ""  # nsubj, dobj, iobj, pobj, ROOT, etc.
    lemma: str = ""  # Base form (e.g., "gehen" for "ging")
    head_idx: int = -1  # Index of syntactic head in sentence

    # GLiNER Entity (prepared for NetworkX graph)
    ent_type: str = ""  # person, organization, date, money, duration, etc.
    ent_text: str = ""  # Full entity text (can span multiple tokens)

    # Embeddings (serialized as bytes for storage efficiency)
    dense_vec: bytes = b""  # np.float32 array -> bytes
    sparse_weight: float = 0.0  # SPLADE importance weight

    model_config = {"arbitrary_types_allowed": True}

    def get_dense_vec(self) -> NDArray[np.float32]:
        """Deserialize the dense embedding vector.

        Returns:
            1024-dimensional float32 numpy array.

        Raises:
            ValueError: If dense vector was never set.
        """
        if not self.dense_vec:
            raise ValueError("Dense vector not set")
        return np.frombuffer(self.dense_vec, dtype=np.float32).copy()

    def set_dense_vec(self, vec: NDArray[np.float32]) -> None:
        """Serialize and store a dense embedding vector.

        Args:
            vec: 1024-dimensional float32 numpy array.
        """
        self.dense_vec = vec.astype(np.float32).tobytes()


class EntityInfo(BaseModel):
    """A named entity extracted from text via GLiNER.

    Entities represent real-world objects mentioned in the text:
    persons, organizations, locations, dates, monetary amounts, etc.

    Attributes:
        text: The entity text as it appears in the document.
        ent_type: Entity type classification (person, organization,
            location, date, money, duration, number, etc.).
        start: Character offset where entity begins.
        end: Character offset where entity ends.

    Example:
        >>> entity = EntityInfo(
        ...     text="Deutsche Bank AG",
        ...     ent_type="organization",
        ...     start=156,
        ...     end=172
        ... )
    """

    text: str
    ent_type: str
    start: int
    end: int


class SentenceInfo(BaseModel):
    """A sentence with aggregated embeddings and extracted entities.

    Sentences are the primary unit for change detection and comparison.
    Each sentence aggregates token embeddings and maintains a list of
    entities for semantic analysis.

    Attributes:
        idx: Sentence index within the document.
        text: Full sentence text.
        char_offset: (start, end) character positions in source document.
        tokens: List of TokenInfo objects for each word.
        content_hash: SHA-256 hash for change detection and caching.
        dense_vec: Aggregated sentence embedding (mean of token vectors).
        sparse_keywords: Top-K keywords by SPLADE weight.
        entities: Named entities found in this sentence.

    Example:
        >>> sentence = SentenceInfo(
        ...     idx=5,
        ...     text="Die Kündigungsfrist beträgt 30 Tage.",
        ...     char_offset=(500, 536),
        ...     sparse_keywords=["Kündigungsfrist", "Tage", "30"]
        ... )
    """

    idx: int
    text: str
    char_offset: tuple[int, int]
    tokens: list[TokenInfo] = Field(default_factory=list)

    # Hash for cache/dedupe
    content_hash: str = ""

    # Aggregated embeddings
    dense_vec: bytes = b""  # Aggregated from token vectors
    sparse_keywords: list[str] = Field(default_factory=list)  # Top-K by weight

    # Entities in sentence (for NetworkX graph analysis)
    entities: list[EntityInfo] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}

    def get_dense_vec(self) -> NDArray[np.float32]:
        """Deserialize the aggregated sentence embedding.

        Returns:
            1024-dimensional float32 numpy array.

        Raises:
            ValueError: If dense vector was never set.
        """
        if not self.dense_vec:
            raise ValueError("Dense vector not set")
        return np.frombuffer(self.dense_vec, dtype=np.float32).copy()

    def set_dense_vec(self, vec: NDArray[np.float32]) -> None:
        """Serialize and store the aggregated sentence embedding.

        Args:
            vec: 1024-dimensional float32 numpy array.
        """
        self.dense_vec = vec.astype(np.float32).tobytes()


class DocumentInfo(BaseModel):
    """A complete document with all sentences and metadata.

    DocumentInfo is the top-level container for ingested documents.
    It stores the full text, parsed sentences, and document-level metadata.

    Attributes:
        id: Unique document identifier (typically UUID or content hash).
        source_path: Original file path (for reference/debugging).
        source_type: Document format (pdf, docx, or plain text).
        full_text: Complete extracted text content.
        sentences: List of SentenceInfo objects in document order.
        created_at: ISO 8601 timestamp of ingestion.
        content_hash: Hash computed over all sentence hashes for
            document-level change detection.

    Example:
        >>> doc = DocumentInfo(
        ...     id="doc_abc123",
        ...     source_path="/contracts/agb_v2.pdf",
        ...     source_type="pdf",
        ...     full_text="...",
        ...     sentences=[...],
        ...     created_at="2024-01-15T10:30:00Z"
        ... )
    """

    id: str
    source_path: str = ""
    source_type: Literal["pdf", "docx", "text"] = "text"

    full_text: str
    sentences: list[SentenceInfo] = Field(default_factory=list)

    # Document-level metadata
    created_at: str = ""  # ISO 8601 timestamp
    content_hash: str = ""  # Hash over all sentence hashes
