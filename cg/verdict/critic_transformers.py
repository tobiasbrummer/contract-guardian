"""
Transformers-based LLM critic using outlines for structured generation.

This module provides an alternative to the llama.cpp-based critic,
using HuggingFace transformers with:
- bitsandbytes 4-bit quantization
- Flash Attention 2
- outlines for guaranteed JSON output

Memory Optimization:
    - 4-bit NF4 quantization reduces model size by ~4x
    - Double quantization reduces quantization overhead
    - Flash Attention 2 reduces memory from O(n²) to O(n)
    - 8-bit KV cache further reduces memory for long sequences

Example:
    >>> from cg.models import Settings
    >>> settings = Settings()
    >>> settings.llm.use_transformers = True
    >>> critic = TransformersCritic(settings)
    >>> verdict = critic.evaluate(evidence)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch

from cg.models.config import Settings
from cg.models.evidence import ChangeType, ChangeVerdict, SentenceEvidence
from cg.verdict.prompts import CRITIC_SYSTEM_PROMPT, build_full_prompt, format_evidence_summary
from cg.verdict.schemas import VerdictOutput

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


class TransformersCritic:
    """
    LLM critic using transformers + outlines for structured generation.

    Uses bitsandbytes 4-bit quantization and outlines to guarantee
    valid JSON output without relying on post-hoc parsing.

    Attributes:
        settings: Configuration with LLM settings
        model: Loaded transformers model (4-bit quantized)
        tokenizer: Model tokenizer
        generator: outlines JSON generator

    Example:
        >>> critic = TransformersCritic(settings)
        >>> with critic:
        ...     verdict = critic.evaluate(evidence)
    """

    def __init__(self, settings: Settings) -> None:
        """
        Initialize the transformers-based critic.

        Args:
            settings: Settings with llm config (model_id, quantization options)
        """
        self.settings = settings
        self._model: PreTrainedModel | None = None
        self._tokenizer: PreTrainedTokenizer | None = None
        self._generator: Any = None

        logger.info(
            "TransformersCritic initialized: model=%s, 4bit=%s, flash_attn=%s",
            settings.llm.model_id,
            settings.llm.load_in_4bit,
            settings.llm.use_flash_attention,
        )

    @property
    def model(self) -> PreTrainedModel:
        """Lazy-load the model on first access."""
        if self._model is None:
            self._load_model()
        return self._model  # type: ignore

    @property
    def tokenizer(self) -> PreTrainedTokenizer:
        """Lazy-load the tokenizer on first access."""
        if self._tokenizer is None:
            self._load_model()
        return self._tokenizer  # type: ignore

    @property
    def generator(self) -> Any:
        """Lazy-load the outlines generator on first access."""
        if self._generator is None:
            self._create_generator()
        return self._generator

    def _load_model(self) -> None:
        """Load model and tokenizer with 4-bit quantization."""
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        llm_config = self.settings.llm
        logger.info("Loading model %s...", llm_config.model_id)

        # Configure 4-bit quantization
        bnb_config = None
        if llm_config.load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=llm_config.use_double_quant,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        # Determine attention implementation
        attn_impl = "flash_attention_2" if llm_config.use_flash_attention else "sdpa"

        # Load model
        self._model = AutoModelForCausalLM.from_pretrained(
            llm_config.model_id,
            quantization_config=bnb_config,
            attn_implementation=attn_impl,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

        # Load tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            llm_config.model_id,
            trust_remote_code=True,
        )

        logger.info(
            "Model loaded: %s, dtype=%s, device=%s",
            llm_config.model_id,
            self._model.dtype,
            self._model.device,
        )

    def _create_generator(self) -> None:
        """Create outlines model wrapper for structured output."""
        import outlines

        logger.info("Creating outlines model wrapper...")

        # outlines 1.2.x API: just wrap the model, call with schema in evaluate()
        self._generator = outlines.from_transformers(self.model, self.tokenizer)

    def evaluate(
        self,
        evidence: SentenceEvidence,
        context_before: str = "",  # noqa: ARG002
        context_after: str = "",  # noqa: ARG002
    ) -> ChangeVerdict:
        """
        Evaluate a change using structured generation.

        Args:
            evidence: SentenceEvidence from analysis pipeline
            context_before: Unused (kept for API compatibility)
            context_after: Unused (kept for API compatibility)

        Returns:
            ChangeVerdict with classification and explanation
        """
        # Build prompts
        system_prompt = CRITIC_SYSTEM_PROMPT
        user_prompt = build_full_prompt(evidence)

        # Format with chat template
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        logger.log(logging.INFO, "Prompt: %s", prompt_text)
        logger.debug("Generating verdict for: %s...", evidence.text_old[:50])

        # Generate with outlines: model(prompt, Schema) returns JSON string
        try:
            # Call outlines model with schema type as second argument
            json_str = self.generator(prompt_text, VerdictOutput, max_new_tokens=500)
            logger.debug("Raw generator output: %s", json_str[:200] if json_str else "None")

            # Parse JSON string to Pydantic model
            result = VerdictOutput.model_validate_json(json_str)

            # Map to internal types
            change_type = ChangeType(result.change_type.value)
            risk_score = result.severity / 100.0

            return ChangeVerdict(
                change_type=change_type,
                risk_score=risk_score,
                explanation=result.reasoning,
                evidence_summary=format_evidence_summary(evidence),
                sentence_idx_old=evidence.old_sentence_idx,
                sentence_idx_new=evidence.new_sentence_idx,
            )

        except Exception as e:
            logger.error("Generation failed: %s", e)
            # Fallback to neutral verdict
            return ChangeVerdict(
                change_type=ChangeType.MODIFICATION,
                risk_score=0.5,
                explanation=f"Fehler bei Generation: {e}",
                evidence_summary=format_evidence_summary(evidence),
                sentence_idx_old=evidence.old_sentence_idx,
                sentence_idx_new=evidence.new_sentence_idx,
            )

    def evaluate_batch(
        self,
        evidences: list[SentenceEvidence],
        contexts: list[tuple[str, str]] | None = None,
    ) -> list[ChangeVerdict]:
        """
        Evaluate multiple changes sequentially.

        Args:
            evidences: List of SentenceEvidence from analysis pipeline
            contexts: Optional list of (before, after) context tuples

        Returns:
            List of ChangeVerdict, one per input evidence
        """
        if contexts is None:
            contexts = [("", "") for _ in evidences]

        return [
            self.evaluate(ev, ctx[0], ctx[1])
            for ev, ctx in zip(evidences, contexts, strict=False)
        ]

    def unload(self) -> None:
        """Unload model from GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._generator is not None:
            del self._generator
            self._generator = None

        # Force garbage collection
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Model unloaded from memory")

    def __enter__(self) -> TransformersCritic:
        """Context manager entry - load model."""
        _ = self.model  # Trigger lazy loading
        return self

    def __exit__(self, *args: Any) -> None:
        """Context manager exit - unload model."""
        self.unload()
