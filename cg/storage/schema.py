"""SQLite database schema with sqlite-vec for vector search.

This module defines the database schema for storing documents, sentences,
tokens, and analysis results. It uses sqlite-vec for efficient approximate
nearest neighbor (ANN) vector search.

Database Structure:
    documents: Complete document metadata and full text.
    sentences: Individual sentences with embeddings and entities.
    tokens: Word-level data with linguistic annotations.
    analyses: Stored analysis results (old vs new document comparisons).
    sentence_vectors: sqlite-vec virtual table for sentence ANN search.
    token_vectors: sqlite-vec virtual table for token ANN search.

Key Design Decisions:
    1. Content hashing for deduplication and change detection
    2. BLOB storage for embeddings (efficient binary format)
    3. JSON columns for flexible metadata (entities, sparse keywords)
    4. Cascading deletes to maintain referential integrity
    5. Indices on hash columns for fast lookup

Vector Search with sqlite-vec:
    sqlite-vec provides approximate nearest neighbor search using
    hierarchical navigable small world (HNSW) graphs. The virtual
    tables store 1024-dimensional float32 vectors from Jina v3.
    
    Query example:
        SELECT sentence_id, distance
        FROM sentence_vectors
        WHERE embedding MATCH ?
        ORDER BY distance
        LIMIT 10;

Schema Constants:
    SCHEMA_SQL: Core relational tables.
    VECTOR_SCHEMA_SQL: sqlite-vec virtual tables (loaded after extension).
    EMBEDDING_DIM: Vector dimension (1024 for Jina v3).

Example:
    >>> import sqlite3
    >>> conn = sqlite3.connect("guardian.db")
    >>> conn.executescript(SCHEMA_SQL)
    >>> conn.enable_load_extension(True)
    >>> conn.load_extension("vec0")
    >>> conn.executescript(VECTOR_SCHEMA_SQL)
"""

SCHEMA_SQL = """
-- Documents: Complete ingested documents with metadata.
-- content_hash enables deduplication and change detection at document level.
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    source_path TEXT,
    source_type TEXT,
    content_hash TEXT UNIQUE,
    full_text TEXT,
    created_at TEXT,
    metadata JSON
);

CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash);

-- Sentences: Individual sentences with embeddings and extracted entities.
-- dense_vec stores the 1024-dim Jina v3 embedding as BLOB.
-- sparse_keywords and entities are JSON arrays for flexibility.
CREATE TABLE IF NOT EXISTS sentences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
    idx INTEGER,
    text TEXT,
    content_hash TEXT,
    char_start INTEGER,
    char_end INTEGER,
    dense_vec BLOB,
    sparse_keywords JSON,
    entities JSON,
    UNIQUE(doc_id, idx)
);

CREATE INDEX IF NOT EXISTS idx_sentences_doc ON sentences(doc_id);
CREATE INDEX IF NOT EXISTS idx_sentences_hash ON sentences(content_hash);

-- Tokens: Word-level data with full linguistic annotations.
-- Includes SpaCy POS/dependency tags, GLiNER entities, and embeddings.
-- head_idx enables reconstructing dependency trees for NetworkX.
CREATE TABLE IF NOT EXISTS tokens (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sentence_id INTEGER REFERENCES sentences(id) ON DELETE CASCADE,
    idx INTEGER,
    text TEXT,
    original_text TEXT,
    content_hash TEXT,
    char_start INTEGER,
    char_end INTEGER,
    -- SpaCy annotations (POS + Dependency parsing)
    pos TEXT,           -- NOUN, VERB, ADJ, NUM, PROPN, etc.
    dep TEXT,           -- nsubj, dobj, ROOT, etc.
    lemma TEXT,         -- Dictionary form
    head_idx INTEGER,   -- Index of syntactic head (for dependency tree)
    -- GLiNER Named Entity
    ent_type TEXT,      -- person, organization, date, money, etc.
    ent_text TEXT,      -- Full entity span text
    -- Embeddings
    sparse_weight REAL, -- SPLADE importance weight
    dense_vec BLOB,     -- 1024-dim Jina v3 embedding
    UNIQUE(sentence_id, idx)
);

CREATE INDEX IF NOT EXISTS idx_tokens_sentence ON tokens(sentence_id);
CREATE INDEX IF NOT EXISTS idx_tokens_hash ON tokens(content_hash);

-- Analyses: Stored results of document comparisons.
-- result column contains JSON-serialized AnalysisResult.
CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    doc_old_id TEXT REFERENCES documents(id),
    doc_new_id TEXT REFERENCES documents(id),
    analyzed_at TEXT,
    result JSON
);

CREATE INDEX IF NOT EXISTS idx_analyses_docs ON analyses(doc_old_id, doc_new_id);
"""

# sqlite-vec virtual tables for approximate nearest neighbor search.
# These must be created AFTER loading the sqlite-vec extension.
VECTOR_SCHEMA_SQL = """
-- Vector index for sentences: enables fast semantic similarity search.
-- Used for matching sentences between document versions.
CREATE VIRTUAL TABLE IF NOT EXISTS sentence_vectors USING vec0(
    sentence_id INTEGER PRIMARY KEY,
    embedding FLOAT[1024]
);

-- Vector index for tokens: enables word-level semantic search.
-- Used for finding similar terms across documents.
CREATE VIRTUAL TABLE IF NOT EXISTS token_vectors USING vec0(
    token_id INTEGER PRIMARY KEY,
    embedding FLOAT[1024]
);
"""

# Jina v3 embedding dimension (fixed by model architecture)
EMBEDDING_DIM = 1024
