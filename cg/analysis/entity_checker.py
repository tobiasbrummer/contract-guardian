"""
Domain-aware GLiNER entity checking.

This module extracts and compares named entities between sentence pairs using
a two-stage pipeline:
1. Zero-shot classification to detect text domain (legal, financial, etc.)
2. GLiNER NER with domain-specific entity labels

Model Used:
    knowledgator/gliner-x-large - Multilingual GLiNER model (XLM-RoBERTa)

Domain-Specific Labels:
    legal: party, law_firm, court, contract_term, penalty, duration, date
    financial: company, amount, currency, percentage, institution, date
    general: person, organization, location, date, money
    music: artist, song, album, instrument, genre

Detection Types:
    - entity_changed: Same type, similar text but modified
    - entity_missing: Entity present in old, absent in new
    - entity_added: Entity present in new, absent in old

Example:
    >>> checker = EntityChecker(manager)
    >>> evidence = checker.check(sent_old, sent_new)
    >>> for item in evidence:
    ...     print(f"{item.signal}: {item.details}")
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from cg.embeddings.model_manager import ModelManager, ModelType
from cg.models.document import EntityInfo
from cg.models.evidence import EntityFindings, EvidenceItem

if TYPE_CHECKING:
    from cg.models.document import SentenceInfo

logger = logging.getLogger(__name__)


# ============================================================
# DOMAIN CONFIGURATION
# ============================================================

# Domain -> Entity Labels mapping
DOMAIN_LABELS = {
    "legal": {
        "labels": ["party", "law_firm", "court", "contract_term", "penalty", "duration", "date"],
    },
    "financial": {
        "labels": ["company", "amount", "currency", "percentage", "institution", "date"],
    },
    "general": {
        "labels": ["person", "organization", "location", "date", "money"],
    },
    "music": {
        "labels": ["artist", "song", "album", "instrument", "genre"],
    },
    "technology": {
        "labels": ["person", "company", "product", "location", "date"],
    },
}

# Descriptive domain labels for zero-shot classification
DOMAIN_CANDIDATES = {
    "legal": "Rechtsthemen, Verträge, Gesetze, Anwälte, Gerichte",
    "financial": "Finanzen, Banken, Zinsen, Geld, Aktien, Investments",
    "music": "Musik, Konzerte, Instrumente, Künstler, Songs, Orchester",
    "technology": "Technologie, Software, Computer, Internet, Smartphones",
    "general": "Allgemeine Nachrichten, Personen, Unternehmen",
}


class EntityChecker:
    """
    Domain-aware GLiNER entity checking.

    Uses a two-stage pipeline:
    1. Zero-shot classification detects text domain
    2. GLiNER extracts entities with domain-specific labels

    This reduces false positives by only looking for relevant entity types
    (e.g., "genre" labels for music text instead of "organization").

    Attributes:
        manager: ModelManager for lazy loading
        _gliner: Cached GLiNER model
        _classifier: Cached zero-shot classifier pipeline
    """

    # Default labels for backward compatibility
    DEFAULT_LABELS = ["person", "organization", "location", "date", "money"]

    def __init__(self, manager: ModelManager) -> None:
        """
        Initialize entity checker.

        Args:
            manager: ModelManager for model loading and device management
        """
        self.manager = manager
        self._gliner: Any | None = None
        self._classifier: Any | None = None

    def _ensure_gliner_loaded(self) -> Any:
        """Ensure GLiNER model is loaded."""
        if self._gliner is None:
            self._gliner = self.manager.load(ModelType.GLINER)
        return self._gliner

    def _ensure_classifier_loaded(self) -> Any:
        """Ensure zero-shot classifier is loaded."""
        if self._classifier is None:
            import torch
            from transformers import pipeline

            # Reuse the NLI model for zero-shot classification
            device = 0 if torch.cuda.is_available() else -1
            self._classifier = pipeline(
                "zero-shot-classification",
                model=self.manager.settings.models.nli,
                device=device,
            )
        return self._classifier

    def classify_domain(self, text: str) -> tuple[str, float]:
        """
        Classify text into one of the predefined domains.

        Args:
            text: Input text to classify

        Returns:
            (domain, confidence) tuple
        """
        classifier = self._ensure_classifier_loaded()

        candidate_labels = list(DOMAIN_CANDIDATES.values())

        result = classifier(
            text,
            candidate_labels,
            hypothesis_template="Dieser Text handelt von {}.",
            multi_label=False,
        )

        # Map back to domain key
        best_label = result["labels"][0]
        confidence = result["scores"][0]

        domain = "general"
        for key, desc in DOMAIN_CANDIDATES.items():
            if desc == best_label:
                domain = key
                break

        return domain, confidence

    def get_labels_for_domain(self, domain: str) -> list[str]:
        """Get entity labels for a specific domain."""
        domain_config = DOMAIN_LABELS.get(domain, DOMAIN_LABELS["general"])
        return domain_config["labels"]

    def check(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> list[EvidenceItem]:
        """
        Compare entities between sentence pairs.

        Uses pre-computed entities from SentenceInfo (extracted during ingestion).

        Args:
            sent_old: Original sentence with entities
            sent_new: Modified sentence with entities

        Returns:
            List of EvidenceItem for entity changes
        """
        # Use pre-computed entities from SentenceInfo
        old_ents = {(e.text, e.ent_type) for e in sent_old.entities}
        new_ents = {(e.text, e.ent_type) for e in sent_new.entities}

        results: list[EvidenceItem] = []

        # Missing entities
        for text, etype in old_ents - new_ents:
            similar = self._find_similar(text, etype, new_ents)
            if similar:
                results.append(
                    EvidenceItem(
                        source="entity",
                        signal="entity_changed",
                        value=0.9,
                        details=f"Entity geändert: {text} -> {similar}",
                    )
                )
            else:
                results.append(
                    EvidenceItem(
                        source="entity",
                        signal="entity_missing",
                        value=1.0,
                        details=f"Entity fehlt: {text} ({etype})",
                    )
                )

        # New entities
        for text, etype in new_ents - old_ents:
            if not self._is_similar_to_any(text, etype, old_ents):
                results.append(
                    EvidenceItem(
                        source="entity",
                        signal="entity_added",
                        value=0.8,
                        details=f"Neue Entity: {text} ({etype})",
                    )
                )

        return results

    def check_structured(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> EntityFindings:
        """
        Compare entities and return structured findings.

        Args:
            sent_old: Original sentence
            sent_new: Modified sentence

        Returns:
            EntityFindings with all detected changes
        """
        # Ensure entities are extracted if missing
        if not sent_old.entities:
            sent_old.entities = self.extract_entities(sent_old.text)
        if not sent_new.entities:
            sent_new.entities = self.extract_entities(sent_new.text)

        # Map entity tuples
        old_ents = [(e.text, e.ent_type) for e in sent_old.entities]
        new_ents = [(e.text, e.ent_type) for e in sent_new.entities]

        old_set = set(old_ents)
        new_set = set(new_ents)

        findings = EntityFindings(
            entities_old=old_ents,
            entities_new=new_ents,
        )

        # Find common entities (identical in both)
        findings.common = sorted(old_set & new_set)

        # Track which entities have been matched
        matched_old: set[tuple[str, str]] = set()
        matched_new: set[tuple[str, str]] = set()

        # Find changed entities (same type, similar text)
        for text, etype in old_set - new_set:
            similar = self._find_similar(text, etype, new_set - matched_new)
            if similar:
                findings.changed.append((text, similar, etype))
                matched_old.add((text, etype))
                matched_new.add((similar, etype))

        # Remaining unmatched old entities are removed
        for text, etype in old_set - new_set:
            if (text, etype) not in matched_old:
                findings.removed.append((text, etype))

        # Remaining unmatched new entities are added
        for text, etype in new_set - old_set:
            if (text, etype) not in matched_new:
                if not self._is_similar_to_any(text, etype, old_set):
                    findings.added.append((text, etype))

        # Sort for consistent output
        findings.removed.sort()
        findings.added.sort()
        findings.changed.sort()

        return findings

    def _find_similar(
        self, text: str, etype: str, candidates: set[tuple[str, str]]
    ) -> str | None:
        """
        Find similar entity of same type in candidates.

        Uses substring matching and character bigram Jaccard similarity.
        """
        text_lower = text.lower()

        for cand_text, cand_type in candidates:
            if cand_type != etype:
                continue

            cand_lower = cand_text.lower()

            # Exact substring match
            if text_lower in cand_lower or cand_lower in text_lower:
                return cand_text

            # Levenshtein-like similarity (simple)
            if self._similar_strings(text_lower, cand_lower):
                return cand_text

        return None

    def _is_similar_to_any(
        self, text: str, etype: str, candidates: set[tuple[str, str]]
    ) -> bool:
        """Check if entity text is similar to any candidate."""
        return self._find_similar(text, etype, candidates) is not None

    def _similar_strings(self, a: str, b: str, threshold: float = 0.8) -> bool:
        """Simple string similarity check using character bigram Jaccard."""
        if not a or not b:
            return False

        a_bigrams = set(a[i : i + 2] for i in range(len(a) - 1))
        b_bigrams = set(b[i : i + 2] for i in range(len(b) - 1))

        if not a_bigrams or not b_bigrams:
            return a == b

        intersection = len(a_bigrams & b_bigrams)
        union = len(a_bigrams | b_bigrams)

        return (intersection / union) >= threshold

    def extract_entities(
        self,
        text: str,
        labels: list[str] | None = None,
        threshold: float = 0.5,
        use_domain_detection: bool = True,
    ) -> list[EntityInfo]:
        """
        Extract entities with domain-aware GLiNER.

        If use_domain_detection=True, first classifies the text domain
        and uses domain-specific labels. Otherwise uses provided labels
        or defaults.

        Args:
            text: Input text to analyze
            labels: Optional explicit labels (overrides domain detection)
            threshold: Confidence threshold for entity extraction
            use_domain_detection: Whether to auto-detect domain

        Returns:
            List of EntityInfo with text, type, and character offsets
        """
        gliner = self._ensure_gliner_loaded()

        # Determine labels to use
        if labels is not None:
            final_labels = labels
        elif use_domain_detection:
            domain, confidence = self.classify_domain(text)
            final_labels = self.get_labels_for_domain(domain)
            logger.debug("Domain: %s (%.2f) -> Labels: %s", domain, confidence, final_labels)
        else:
            final_labels = self.DEFAULT_LABELS

        # Extract entities with GLiNER
        try:
            raw_entities = gliner.predict_entities(text, final_labels, threshold=threshold)
        except Exception as e:
            logger.warning("GLiNER prediction failed: %s", e)
            return []

        # Convert to EntityInfo list
        entities = []
        for ent in raw_entities:
            entities.append(
                EntityInfo(
                    text=ent["text"],
                    ent_type=ent["label"],
                    start=ent.get("start", 0),
                    end=ent.get("end", 0),
                )
            )

        return entities

    def extract_entities_batch(
        self,
        texts: list[str],
        threshold: float = 0.5,
    ) -> list[list[EntityInfo]]:
        """
        Extract entities from multiple texts.

        Uses the same domain for all texts (based on first text).

        Args:
            texts: List of input texts
            threshold: Confidence threshold

        Returns:
            List of entity lists for each text
        """
        if not texts:
            return []

        # Detect domain from first text
        domain, _ = self.classify_domain(texts[0])
        labels = self.get_labels_for_domain(domain)

        results = []
        for text in texts:
            entities = self.extract_entities(
                text, labels=labels, threshold=threshold, use_domain_detection=False
            )
            results.append(entities)

        return results

    def unload(self) -> None:
        """Unload models to free memory."""
        self._gliner = None
        self._classifier = None
        self.manager.unload(ModelType.GLINER)
