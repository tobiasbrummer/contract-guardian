"""Pydantic schemas for structured LLM output.

This module defines Pydantic models used with `outlines` for guaranteed
structured generation. Instead of relying on GBNF grammar parsing,
outlines uses the schema to constrain token generation.

Usage:
    import outlines
    from cg.verdict.schemas import VerdictOutput

    generator = outlines.generate.json(model, VerdictOutput)
    result: VerdictOutput = generator(prompt)
"""

from enum import Enum

from pydantic import BaseModel, Field


class ChangeTypeLabel(str, Enum):
    """Classification labels for text changes.

    These map to the internal ChangeType enum but are used
    for LLM output parsing.
    """

    TRIVIAL = "trivial"
    PARAPHRASE = "paraphrase"
    MODIFICATION = "modification"
    CONTRADICTION = "contradiction"


class VerdictOutput(BaseModel):
    """Structured output schema for verdict generation.

    This schema is used by outlines to constrain LLM generation,
    ensuring valid JSON output every time.

    Attributes:
        reasoning: Brief analysis explaining the classification decision.
        change_type: The classification label.
        severity: Risk score from 0-100.
            0-15: trivial
            16-40: paraphrase
            41-75: modification
            76-100: contradiction
    """

    reasoning: str = Field(
        description="Brief analysis of the change explaining the classification"
    )
    change_type: ChangeTypeLabel = Field(
        description="Classification: trivial, paraphrase, modification, or contradiction"
    )
    severity: int = Field(
        ge=0,
        le=100,
        description="Risk severity score from 0-100",
    )
