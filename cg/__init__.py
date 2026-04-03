"""Contract Guardian - Local-first contract change analysis."""

__version__ = "0.1.0"

from cg.models import (
    AnalysisResult,
    ChangeType,
    ChangeVerdict,
    DocumentInfo,
    EvidenceItem,
    SentenceEvidence,
    SentenceInfo,
    Settings,
    TokenInfo,
)

__all__ = [
    "__version__",
    "AnalysisResult",
    "ChangeType",
    "ChangeVerdict",
    "DocumentInfo",
    "EvidenceItem",
    "SentenceEvidence",
    "SentenceInfo",
    "Settings",
    "TokenInfo",
]
