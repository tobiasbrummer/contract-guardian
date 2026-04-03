"""Embedding engine for Contract Guardian."""

from cg.embeddings.dense_encoder import DenseEncoder
from cg.embeddings.model_manager import ModelManager, ModelType
from cg.embeddings.sparse_encoder import SparseEncoder

__all__ = [
    "DenseEncoder",
    "ModelManager",
    "ModelType",
    "SparseEncoder",
]
