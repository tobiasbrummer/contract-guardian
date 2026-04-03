"""Configuration models for Contract Guardian.

This module provides Pydantic-based configuration classes for the entire
Contract Guardian system. Configuration can be set via:

1. Environment variables (prefixed with GUARDIAN_)
2. Direct instantiation with keyword arguments
3. Configuration files (via pydantic-settings)

Environment Variable Examples:
    GUARDIAN_DB_PATH=/path/to/db.sqlite
    GUARDIAN_MODEL_CACHE_DIR=/path/to/models
    GUARDIAN_HARDWARE__DEVICE=cuda
    GUARDIAN_MODELS__DENSE=jinaai/jina-embeddings-v3

Classes:
    ModelPaths: HuggingFace model IDs or local paths for all ML models.
    ThresholdConfig: Numeric thresholds for anomaly detection algorithms.
    HardwareConfig: GPU/CPU settings and memory limits.
    Settings: Main configuration aggregating all sub-configs.

Example:
    >>> from cg.models.config import Settings
    >>> settings = Settings()
    >>> print(settings.models.dense)
    'jinaai/jina-embeddings-v3'
    >>> print(settings.hardware.device)
    'auto'
"""

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings

# Default model cache directory - can be overridden via GUARDIAN_MODEL_DIR env var
DEFAULT_MODEL_DIR = Path(
    os.environ.get("GUARDIAN_MODEL_DIR", "/home/t0bybr/Dokumente/AI/models")
)


class ModelPaths(BaseModel):
    """HuggingFace model IDs or local paths for all ML models.

    Each model serves a specific purpose in the analysis pipeline:

    Attributes:
        dense: Jina v3 for dense token/sentence embeddings (1024-dim).
            Used for semantic similarity and retrieval.
        sparse: OpenSearch SPLADE-style encoder for keyword extraction.
            Produces sparse vectors highlighting important terms.
        nli: mDeBERTa multilingual NLI model for contradiction detection.
            Outputs entailment/neutral/contradiction probabilities.
        spacy: German SpaCy transformer model for NLP tasks.
            Used for sentence splitting, POS tagging, dependency parsing.
        gliner: GLiNER model for named entity recognition.
            Detects persons, organizations, locations, dates, money, etc.
        llm: Local GGUF model filename for final verdict generation.
            Loaded via llama-cpp-python for GPU-accelerated inference.
    """

    dense: str = "jinaai/jina-embeddings-v3"
    sparse: str = "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1"
    nli: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    spacy: str = "de_dep_news_trf"
    sentences: str = "de_core_news_lg"
    gliner: str = "knowledgator/gliner-x-large"  # Multilingual GLiNER model


class LLMConfig(BaseModel):
    """Configuration for the LLM.

    Supports both llama.cpp server and direct transformers loading.

    Attributes:
        base_url: Base URL of the llama.cpp server (when use_transformers=False).
        model: Model name for llama.cpp router.
        model_id: HuggingFace model ID for transformers (e.g., "Qwen/Qwen3-14B").
        use_transformers: If True, use transformers+outlines instead of llama.cpp.
        load_in_4bit: Enable 4-bit quantization via bitsandbytes.
        use_flash_attention: Enable Flash Attention 2.
        use_double_quant: Enable double quantization for better memory.
        kv_cache_dtype: Data type for KV cache ("fp16", "fp8", or "int8").
        temperature: Sampling temperature (0.0 = deterministic).
        max_tokens: Maximum tokens in response.
    """

    # llama.cpp settings
    base_url: str = "http://localhost:8103"
    model: str = "granite-4.0-h-small-Q8_0"

    # Transformers settings
    #model_id: str = "Qwen/Qwen3-14B"
    model_id: str = "Qwen/Qwen3-8B"
    use_transformers: bool = False  # Set to True to use transformers
    load_in_4bit: bool = True  # CUDA 13.1 required, disabled for now
    use_flash_attention: bool = True
    use_double_quant: bool = True
    kv_cache_dtype: str = "fp8"

    temperature: float = 0.0
    max_tokens: int = 2048


class ThresholdConfig(BaseModel):
    """Thresholds for anomaly detection algorithms.

    These values control sensitivity of various detection mechanisms.
    Lower thresholds = more sensitive (more false positives).
    Higher thresholds = less sensitive (more false negatives).

    Attributes:
        sentence_match_min: Minimum cosine similarity to consider a sentence
            as "matched" between old and new document. Below this threshold,
            the sentence is considered missing/added. Default: 0.4
        sentence_match_good: Cosine similarity above which a match is
            considered "good" (nearly identical). Default: 0.9
        nli_contradiction: NLI contradiction probability threshold.
            Above this, flag as potential semantic contradiction. Default: 0.8
        quantity_change_min: Minimum relative change in numeric values
            to flag as quantity drift. 0.05 = 5% change. Default: 0.05
    """

    sentence_match_min: float = Field(
        default=0.4, description="Below this: sentence is missing"
    )
    sentence_match_good: float = Field(
        default=0.9, description="Above this: good match"
    )
    nli_contradiction: float = Field(
        default=0.8, description="NLI contradiction threshold"
    )
    quantity_change_min: float = Field(
        default=0.05, description="Relative change threshold for numbers"
    )


class HardwareConfig(BaseModel):
    """Hardware configuration for ML model execution.

    Controls device selection and memory management for efficient
    model loading and inference.

    Attributes:
        device: Compute device selection.
            - "auto": Automatically detect best available (CUDA > MPS > CPU)
            - "cuda": Force NVIDIA GPU
            - "mps": Force Apple Silicon GPU
            - "cpu": Force CPU execution
        max_gpu_memory_gb: Maximum GPU memory budget for model swapping.
            When loading a new model would exceed this, older models are
            unloaded first. Default: 8.0 GB
        batch_size: Default batch size for batch processing operations.
            Adjust based on available GPU memory. Default: 32
    """

    device: Literal["cuda", "mps", "cpu", "auto"] = "auto"
    max_gpu_memory_gb: float = Field(default=8.0, description="For model swapping")
    batch_size: int = Field(default=32, description="For batch processing")


class Settings(BaseSettings):
    """Main configuration aggregating all Contract Guardian settings.

    This is the primary configuration class. Instantiate once and pass
    to components that need configuration. Supports environment variable
    override with GUARDIAN_ prefix.

    Attributes:
        db_path: Path to SQLite database file. Created if not exists.
        model_cache_dir: Directory for caching downloaded HuggingFace models.
        models: Model paths/IDs configuration.
        thresholds: Anomaly detection thresholds.
        hardware: Hardware/device configuration.
        llm: LLM API configuration (base_url, model, temperature).

    Example:
        >>> settings = Settings(
        ...     db_path=Path("/data/contracts.db"),
        ...     hardware=HardwareConfig(device="cuda", batch_size=64)
        ... )
    """

    # Paths
    db_path: Path = Field(default=Path("./data/guardian.db"))
    model_cache_dir: Path = Field(default=DEFAULT_MODEL_DIR)

    # Models
    models: ModelPaths = Field(default_factory=ModelPaths)

    # Thresholds
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)

    # Hardware
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)

    # LLM API
    llm: LLMConfig = Field(default_factory=LLMConfig)

    model_config = {
        "env_prefix": "GUARDIAN_",
        "env_nested_delimiter": "__",
    }


def get_settings() -> Settings:
    """Get a Settings instance with default configuration.

    This is a convenience function for quick access to settings.
    For dependency injection, prefer creating Settings explicitly.

    Returns:
        Settings instance with values from environment or defaults.
    """
    return Settings()
