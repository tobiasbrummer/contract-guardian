"""
FastAPI dependencies for Contract Guardian.

This module provides dependency injection functions for the FastAPI app.
Uses caching to ensure expensive resources (models, database connections)
are shared across requests.

Dependency Graph:
    get_settings() -> Settings (cached globally via lru_cache)
    get_repository(settings) -> DocumentRepository (async, per-request init)
    get_vector_store(settings) -> VectorStore (async, per-request init)
    get_model_manager(settings) -> ModelManager (singleton)
    get_dense_encoder(manager) -> DenseEncoder (per-request)

Usage in Routes:
    @app.post("/analyze")
    async def analyze(
        manager: ModelManager = Depends(get_model_manager),
        encoder: DenseEncoder = Depends(get_dense_encoder),
    ):
        ...

Note:
    ModelManager is cached as a module-level singleton because it holds
    loaded ML models that are expensive to reload.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends

from cg.embeddings import DenseEncoder, ModelManager
from cg.models import Settings
from cg.storage import DocumentRepository, VectorStore


@lru_cache
def get_settings() -> Settings:
    """
    Get cached application settings.

    Uses lru_cache to ensure settings are loaded once from environment.

    Returns:
        Singleton Settings instance
    """
    return Settings()


async def get_repository(
    settings: Annotated[Settings, Depends(get_settings)],
) -> DocumentRepository:
    """
    Get initialized document repository.

    Creates and initializes repository for each request.
    Database schema is created if it doesn't exist.

    Args:
        settings: Injected Settings instance

    Returns:
        Initialized DocumentRepository
    """
    repo = DocumentRepository(settings.db_path)
    await repo.initialize()
    return repo


async def get_vector_store(
    settings: Annotated[Settings, Depends(get_settings)],
) -> VectorStore:
    """
    Get initialized vector store.

    Creates and initializes vector store for each request.
    sqlite-vec extension is loaded if available.

    Args:
        settings: Injected Settings instance

    Returns:
        Initialized VectorStore
    """
    store = VectorStore(settings.db_path)
    await store.initialize()
    return store


# Model manager is expensive, cache it as singleton
_model_manager: ModelManager | None = None


def get_model_manager(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ModelManager:
    """
    Get model manager singleton.

    ModelManager holds loaded ML models and is expensive to create.
    Cached at module level to persist across requests.

    Args:
        settings: Injected Settings instance

    Returns:
        Singleton ModelManager instance
    """
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager(settings)
    return _model_manager


def get_dense_encoder(
    manager: Annotated[ModelManager, Depends(get_model_manager)],
) -> DenseEncoder:
    """
    Get dense encoder for embedding generation.

    Creates new DenseEncoder wrapping the shared ModelManager.

    Args:
        manager: Injected ModelManager instance

    Returns:
        DenseEncoder for text embedding
    """
    return DenseEncoder(manager)
