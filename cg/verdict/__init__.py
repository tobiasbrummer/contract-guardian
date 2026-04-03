"""Verdict module for Contract Guardian."""

from cg.verdict.critic import ChatTemplate, LLMCritic
from cg.verdict.prompts import (
    CRITIC_SYSTEM_PROMPT,  # Legacy alias
    SYSTEM_PROMPT,
    build_chat_messages,
    build_full_prompt,
    format_evidence_summary,
)
from cg.verdict.schemas import ChangeTypeLabel, VerdictOutput

# Optional transformers-based critic (requires llm extras)
try:
    from cg.verdict.critic_transformers import TransformersCritic
except ImportError:
    TransformersCritic = None  # type: ignore[misc, assignment]

__all__ = [
    "ChangeTypeLabel",
    "ChatTemplate",
    "CRITIC_SYSTEM_PROMPT",
    "LLMCritic",
    "SYSTEM_PROMPT",
    "TransformersCritic",
    "VerdictOutput",
    "build_chat_messages",
    "build_full_prompt",
    "format_evidence_summary",
]

