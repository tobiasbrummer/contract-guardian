"""
Stanza-based grammar checking with full morphological analysis.

This module performs deep linguistic analysis using Stanza instead of SpaCy,
providing better German grammar support including:
- Tense (Tempus): Present, Past, Perfect, Future
- Mood (Modus): Indicative, Subjunctive
- Voice (Genus Verbi): Active, Passive, Copula constructions
- Semantic roles: Actor (Akteur), Recipient (Empfanger), Theme (Inhalt)
- Modal verbs with obligation levels
- Negation detection
- Discourse markers

Based on the analysis logic from stanza_pipeline.py.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cg.embeddings.model_manager import ModelManager, ModelType
from cg.models.evidence import EvidenceItem, GrammarFindings

if TYPE_CHECKING:
    from cg.models.document import SentenceInfo

logger = logging.getLogger(__name__)


@dataclass
class SyntaxAnalysis:
    """Complete syntactic analysis of a sentence."""

    root_verb: str = ""
    root_lemma: str = ""
    tense: str = "unknown"  # Pres, Past, Perf, Fut
    mood: str = "indicative"  # indicative, subjunctive
    voice: str = "active"  # active, passive, copula

    # Semantic roles
    actors: list[str] = None  # Subjekt/Agens
    recipients: list[str] = None  # Dativ-Objekt/Patiens
    themes: list[str] = None  # Akkusativ-Objekt/Thema

    # Modifiers
    modals: list[str] = None
    negation_words: list[str] = None
    has_negation: bool = False
    attributes: list[str] = None  # Adjectives/Adverbs
    discourse_markers: list[str] = None

    def __post_init__(self) -> None:
        if self.actors is None:
            self.actors = []
        if self.recipients is None:
            self.recipients = []
        if self.themes is None:
            self.themes = []
        if self.modals is None:
            self.modals = []
        if self.negation_words is None:
            self.negation_words = []
        if self.attributes is None:
            self.attributes = []
        if self.discourse_markers is None:
            self.discourse_markers = []


class GrammarChecker:
    """
    Stanza-based grammar checking with full morphological analysis.

    Provides comprehensive German grammar analysis including tense, mood,
    voice, semantic roles, and discourse markers.

    Attributes:
        manager: ModelManager for Stanza model loading
        _nlp: Cached Stanza Pipeline (lazy loaded)
    """

    # German modal verbs with obligation levels
    MODAL_VERBS = {
        "müssen": "strong_obligation",
        "sollen": "recommendation",
        "können": "permission",
        "dürfen": "permission",
        "wollen": "intention",
        "mögen": "possibility",
    }

    # Negation words
    NEGATION_WORDS = {
        "nicht", "kein", "keine", "keiner", "keinem", "keinen", "keines",
        "nie", "niemals", "nirgends", "weder", "nichts",
    }

    # Discourse markers with their semantic function
    DISCOURSE_MARKERS = {
        "aber": "contrast",
        "jedoch": "contrast",
        "allerdings": "contrast",
        "dennoch": "contrast",
        "weil": "causal",
        "da": "causal",
        "denn": "causal",
        "deshalb": "causal",
        "daher": "causal",
        "und": "addition",
        "sowie": "addition",
        "oder": "alternative",
        "falls": "conditional",
        "wenn": "conditional",
        "obwohl": "concessive",
        "trotzdem": "concessive",
    }

    def __init__(self, manager: ModelManager) -> None:
        """Initialize grammar checker with ModelManager."""
        self.manager = manager
        self._nlp: Any | None = None

    def _ensure_loaded(self) -> Any:
        """Ensure Stanza pipeline is loaded."""
        if self._nlp is None:
            self._nlp = self.manager.load(ModelType.STANZA)
        return self._nlp

    def analyze_sentence(self, text: str) -> SyntaxAnalysis:
        """
        Perform complete syntactic analysis of a sentence.

        Args:
            text: Sentence text to analyze

        Returns:
            SyntaxAnalysis with all extracted features
        """
        nlp = self._ensure_loaded()
        doc = nlp(text)

        if not doc.sentences:
            return SyntaxAnalysis()

        sent = doc.sentences[0]
        analysis = SyntaxAnalysis()

        # Find root and copula
        root_word = None
        copula_word = None

        for word in sent.words:
            if word.head == 0:  # Root
                root_word = word
                break

        if root_word:
            analysis.root_verb = root_word.text
            analysis.root_lemma = root_word.lemma.lower()

            # Check for copula
            for word in sent.words:
                if word.head == root_word.id and word.deprel == "cop":
                    copula_word = word
                    break

        # Determine tense, mood, voice
        analysis.tense, analysis.mood = self._extract_tense_mood(sent, root_word, copula_word)
        analysis.voice = self._extract_voice(sent, root_word, copula_word)

        # Extract semantic roles
        analysis.actors, analysis.recipients, analysis.themes = self._extract_roles(
            sent, root_word, copula_word, analysis.voice == "passive"
        )

        # Extract modifiers
        analysis.modals = self._extract_modals(sent)
        analysis.negation_words, analysis.has_negation = self._extract_negation(sent)
        analysis.attributes = self._extract_attributes(sent)
        analysis.discourse_markers = self._extract_discourse_markers(sent)

        return analysis

    def _parse_feats(self, feats_str: str | None) -> dict[str, str]:
        """Parse Stanza feature string into dict."""
        if not feats_str:
            return {}
        result = {}
        for item in feats_str.split("|"):
            if "=" in item:
                key, val = item.split("=", 1)
                result[key] = val
        return result

    def _extract_tense_mood(
        self, sent: Any, root_word: Any, copula_word: Any
    ) -> tuple[str, str]:
        """Extract tense and mood from sentence."""
        if not root_word:
            return "unknown", "indicative"

        # Determine which word carries tense/mood
        target = copula_word if copula_word else root_word

        # If no copula, check for auxiliary
        if not copula_word:
            for word in sent.words:
                if word.head == root_word.id and word.deprel in ("aux", "aux:pass"):
                    target = word
                    break

        feats = self._parse_feats(target.feats)
        tense = feats.get("Tense", "unknown")
        mood_raw = feats.get("Mood", "Ind")

        # Map mood
        mood = "subjunctive" if mood_raw == "Sub" else "indicative"

        # Check for Perfect (haben/sein + Partizip II)
        if not copula_word and tense == "Pres":
            root_feats = self._parse_feats(root_word.feats)
            if root_feats.get("VerbForm") == "Part":
                tense = "Perf"

        # Map tense to German terms
        tense_map = {
            "Pres": "present",
            "Past": "past",
            "Perf": "perfect",
            "Fut": "future",
        }
        tense = tense_map.get(tense, tense.lower() if tense else "unknown")

        return tense, mood

    def _extract_voice(
        self, sent: Any, root_word: Any, copula_word: Any
    ) -> str:
        """Extract voice (active/passive/copula)."""
        if copula_word:
            return "copula"

        if not root_word:
            return "active"

        # Check for passive (werden + Partizip II as aux:pass)
        for word in sent.words:
            if word.deprel == "aux:pass" and word.head == root_word.id:
                return "passive"

        return "active"

    def _get_noun_phrase(self, sent: Any, head_word: Any) -> str:
        """
        Reconstruct the full noun phrase for a given head word.
        
        Collects the head word plus all its direct dependents that form
        the noun phrase (det, flat, compound, appos, amod).
        """
        # Collect words that belong to this NP
        np_words = [(head_word.id, head_word.text)]
        
        # Find all children that are part of the NP
        np_deps = {"det", "flat", "flat:name", "compound", "appos", "amod", "nmod"}
        for word in sent.words:
            if word.head == head_word.id and word.deprel in np_deps:
                np_words.append((word.id, word.text))
                # Also get their children (e.g., "Tabaci River" where both are flat)
                for child in sent.words:
                    if child.head == word.id and child.deprel in np_deps:
                        np_words.append((child.id, child.text))
        
        # Sort by position and join
        np_words.sort(key=lambda x: x[0])
        return " ".join(w[1] for w in np_words)

    def _extract_nmod_entities(self, sent: Any, word: Any) -> list[str]:
        """
        Extract entities from nmod chains (e.g., "des Flusses Leurda").
        
        Returns proper nouns found in the nmod subtree.
        """
        entities = []
        
        # Look for nmod children
        for child in sent.words:
            if child.head == word.id and child.deprel.startswith("nmod"):
                # Check if this child has a proper noun child (the actual name)
                for grandchild in sent.words:
                    if grandchild.head == child.id:
                        if grandchild.upos in ("PROPN", "NNP") or grandchild.deprel in ("flat", "flat:name", "appos"):
                            entities.append(self._get_noun_phrase(sent, grandchild))
                # Also check if the nmod word itself is a proper noun
                if child.upos in ("PROPN", "NNP"):
                    entities.append(self._get_noun_phrase(sent, child))
                # Recurse into deeper nmods
                entities.extend(self._extract_nmod_entities(sent, child))
        
        return entities

    def _extract_roles(
        self,
        sent: Any,
        root_word: Any,
        copula_word: Any,
        is_passive: bool,
    ) -> tuple[list[str], list[str], list[str]]:
        """Extract semantic roles (actor, recipient, theme) with full noun phrases."""
        actors: list[str] = []
        recipients: list[str] = []
        themes: list[str] = []

        if not root_word:
            return actors, recipients, themes

        if copula_word:
            # Copula construction: subject -> actor, predicate -> theme
            themes.append(root_word.text)
            for word in sent.words:
                if word.head == root_word.id:
                    if word.deprel == "nsubj":
                        # Get full noun phrase for subject
                        actors.append(self._get_noun_phrase(sent, word))
                    elif word.deprel in ("nmod", "obl"):
                        # Get full phrase and also extract named entities from children
                        themes.append(self._get_noun_phrase(sent, word))
                        # Extract proper nouns from nmod chains (e.g., "Flusses Leurda")
                        themes.extend(self._extract_nmod_entities(sent, word))
        else:
            # Regular verb construction
            for word in sent.words:
                if word.head != root_word.id:
                    continue

                feats = self._parse_feats(word.feats)
                case = feats.get("Case", "")

                # Handle passive agent (von + Dativ)
                if is_passive and word.deprel.startswith("obl"):
                    # Check for "von" preposition
                    children = [w for w in sent.words if w.head == word.id]
                    if any(ch.lemma == "von" for ch in children):
                        actors.append(self._get_noun_phrase(sent, word))
                        continue

                # Subject
                if word.deprel.startswith("nsubj"):
                    phrase = self._get_noun_phrase(sent, word)
                    if is_passive:
                        recipients.append(phrase)
                    else:
                        actors.append(phrase)

                # Dative -> recipient
                elif case == "Dat":
                    recipients.append(self._get_noun_phrase(sent, word))

                # Accusative -> theme
                elif case == "Acc":
                    themes.append(self._get_noun_phrase(sent, word))

                # Oblique arguments
                elif word.deprel.startswith("obl") and word.text not in actors:
                    themes.append(self._get_noun_phrase(sent, word))
                    themes.extend(self._extract_nmod_entities(sent, word))

                # Object without case (fallback)
                elif word.deprel == "obj" and not case:
                    themes.append(self._get_noun_phrase(sent, word))

        return actors, recipients, themes

    def _extract_modals(self, sent: Any) -> list[str]:
        """Extract modal verbs."""
        modals = []
        for word in sent.words:
            lemma = word.lemma.lower()
            if lemma in self.MODAL_VERBS:
                modals.append(lemma)
        return modals

    def _extract_negation(self, sent: Any) -> tuple[list[str], bool]:
        """Extract negation words and flag."""
        negations = []
        for word in sent.words:
            if word.lemma.lower() in self.NEGATION_WORDS:
                negations.append(word.text.lower())
        return negations, bool(negations)

    def _extract_attributes(self, sent: Any) -> list[str]:
        """Extract adjectives and relevant adverbs."""
        attrs = []
        for word in sent.words:
            if word.upos in ("ADJ", "ADV"):
                # Skip negation words that happen to be adverbs
                if word.lemma.lower() not in self.NEGATION_WORDS:
                    attrs.append(word.text)
        return attrs

    def _extract_discourse_markers(self, sent: Any) -> list[str]:
        """Extract discourse markers with their function."""
        markers = []
        for word in sent.words:
            lemma = word.lemma.lower()
            if lemma in self.DISCOURSE_MARKERS:
                function = self.DISCOURSE_MARKERS[lemma]
                markers.append(f"{word.text} ({function})")
        return markers

    def check(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> list[EvidenceItem]:
        """
        Check for grammatical changes between sentence pairs.

        Args:
            sent_old: Original sentence
            sent_new: Modified sentence

        Returns:
            List of EvidenceItem for detected grammar changes
        """
        results: list[EvidenceItem] = []

        old_analysis = self.analyze_sentence(sent_old.text)
        new_analysis = self.analyze_sentence(sent_new.text)

        # Tense change
        if old_analysis.tense != new_analysis.tense:
            results.append(
                EvidenceItem(
                    source="grammar",
                    signal="tense_changed",
                    value=0.85,
                    details=f"Tempus: {old_analysis.tense} -> {new_analysis.tense}",
                )
            )

        # Mood change (indicative <-> subjunctive is significant!)
        if old_analysis.mood != new_analysis.mood:
            results.append(
                EvidenceItem(
                    source="grammar",
                    signal="mood_changed",
                    value=0.95,
                    details=f"Modus: {old_analysis.mood} -> {new_analysis.mood}",
                )
            )

        # Voice change
        if old_analysis.voice != new_analysis.voice:
            results.append(
                EvidenceItem(
                    source="grammar",
                    signal="voice_changed",
                    value=0.85,
                    details=f"Genus Verbi: {old_analysis.voice} -> {new_analysis.voice}",
                )
            )

        # Modal verb changes
        old_modals = set(old_analysis.modals)
        new_modals = set(new_analysis.modals)
        if old_modals != new_modals:
            old_str = ", ".join(sorted(old_modals)) or "keine"
            new_str = ", ".join(sorted(new_modals)) or "keine"
            results.append(
                EvidenceItem(
                    source="grammar",
                    signal="modal_changed",
                    value=0.9,
                    details=f"Modalverb: {old_str} -> {new_str}",
                )
            )

        # Negation changes (critical!)
        if old_analysis.has_negation != new_analysis.has_negation:
            change = "hinzugefugt" if new_analysis.has_negation else "entfernt"
            results.append(
                EvidenceItem(
                    source="grammar",
                    signal="negation_changed",
                    value=1.0,
                    details=f"Negation {change}",
                )
            )

        # Root verb change
        if old_analysis.root_lemma and new_analysis.root_lemma:
            if old_analysis.root_lemma != new_analysis.root_lemma:
                results.append(
                    EvidenceItem(
                        source="grammar",
                        signal="root_changed",
                        value=0.8,
                        details=f"Hauptverb: {old_analysis.root_lemma} -> {new_analysis.root_lemma}",
                    )
                )

        # Role swaps (actor <-> recipient/theme)
        role_swap = self._detect_role_swap(old_analysis, new_analysis)
        if role_swap:
            results.append(
                EvidenceItem(
                    source="grammar",
                    signal="role_swap",
                    value=0.95,
                    details=role_swap,
                )
            )

        # Attribute (Adjective/Adverb) changes - NEU
        attr_changes = self._compare_attributes(
            old_analysis.attributes, new_analysis.attributes
        )
        for old_attr, new_attr in attr_changes:
            results.append(
                EvidenceItem(
                    source="grammar",
                    signal="attribute_changed",
                    value=0.8,
                    details=f"Eigenschaft geändert: '{old_attr}' -> '{new_attr}'",
                )
            )

        # Discourse marker changes
        old_markers = set(old_analysis.discourse_markers)
        new_markers = set(new_analysis.discourse_markers)
        if old_markers != new_markers:
            added = new_markers - old_markers
            removed = old_markers - new_markers
            if added or removed:
                parts = []
                if added:
                    parts.append(f"neu: {', '.join(added)}")
                if removed:
                    parts.append(f"entfernt: {', '.join(removed)}")
                results.append(
                    EvidenceItem(
                        source="grammar",
                        signal="discourse_changed",
                        value=0.7,
                        details=f"Diskursmarker {'; '.join(parts)}",
                    )
                )

        return results

    def _compare_attributes(
        self, old_attrs: list[str], new_attrs: list[str]
    ) -> list[tuple[str, str]]:
        """
        Vergleicht Adjektive/Adverbien. Findet Paare, die sich geändert haben könnten,
        anstatt nur Hinzufügungen/Entfernungen zu listen.

        Heuristik: Wenn die Anzahl gleich ist aber Inhalte anders,
        paaren wir sie (z.B. 'erfolgreich' vs 'politisch').
        """
        changes: list[tuple[str, str]] = []
        s_old = set(old_attrs)
        s_new = set(new_attrs)

        removed = list(s_old - s_new)
        added = list(s_new - s_old)

        # Wenn wir gleich viele entfernt und hinzugefügt haben, ist es wahrscheinlich ein Austausch
        if removed and added and len(removed) == len(added):
            for r, a in zip(sorted(removed), sorted(added)):
                changes.append((r, a))

        return changes

    def _detect_role_swap(
        self, old: SyntaxAnalysis, new: SyntaxAnalysis
    ) -> str:
        """Detect if semantic roles were swapped using Fuzzy Matching."""
        swaps = []

        def is_fuzzy_match(term: str, target_list: list[str]) -> bool:
            """Check overlap instead of exact match."""
            term_lower = term.lower()
            for target in target_list:
                target_lower = target.lower()
                # Exakter Match
                if term_lower == target_lower:
                    return True
                # Partial Match ("Tabaci River" in "Fluss Tabaci")
                term_parts = set(term_lower.split())
                target_parts = set(target_lower.split())
                if term_parts & target_parts:  # Wenn sie Wörter teilen
                    return True
            return False

        # Actor became recipient/theme
        for actor in old.actors:
            if is_fuzzy_match(actor, new.recipients):
                swaps.append(f"'{actor}' war Akteur, ist jetzt Empfanger")
            elif is_fuzzy_match(actor, new.themes):
                swaps.append(f"'{actor}' war Akteur, ist jetzt Thema")

        # Recipient/Theme became actor
        for recip in old.recipients:
            if is_fuzzy_match(recip, new.actors):
                swaps.append(f"'{recip}' war Empfanger, ist jetzt Akteur")

        for theme in old.themes:
            if is_fuzzy_match(theme, new.actors):
                swaps.append(f"'{theme}' war Thema, ist jetzt Akteur")

        return "; ".join(swaps)

    def check_structured(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> GrammarFindings:
        """
        Check for grammatical changes and return structured findings.

        Args:
            sent_old: Original sentence
            sent_new: Modified sentence

        Returns:
            GrammarFindings with all detected changes
        """
        old = self.analyze_sentence(sent_old.text)
        new = self.analyze_sentence(sent_new.text)

        findings = GrammarFindings()

        # Negation
        if old.has_negation != new.has_negation:
            findings.negation_added = new.has_negation
            findings.negation_words = new.negation_words if new.has_negation else old.negation_words

        # Modals
        if old.modals != new.modals:
            findings.modal_old = old.modals
            findings.modal_new = new.modals

        # Root verb
        findings.root_old = old.root_lemma or None
        findings.root_new = new.root_lemma or None

        # Tense (Stanza)
        findings.tense_old = old.tense
        findings.tense_new = new.tense

        # Mood (Stanza)
        findings.mood_old = old.mood
        findings.mood_new = new.mood

        # Discourse markers (Stanza)
        old_markers = set(old.discourse_markers)
        new_markers = set(new.discourse_markers)
        findings.discourse_added = sorted(new_markers - old_markers)
        findings.discourse_removed = sorted(old_markers - new_markers)

        # Voice change
        if old.voice != new.voice:
            if old.voice == "active" and new.voice == "passive":
                findings.voice_change = "aktiv_zu_passiv"
            elif old.voice == "passive" and new.voice == "active":
                findings.voice_change = "passiv_zu_aktiv"
            elif old.voice == "copula" or new.voice == "copula":
                findings.voice_change = f"{old.voice}_zu_{new.voice}"

        # Role swaps
        role_swap = self._detect_role_swap(old, new)
        if role_swap:
            findings.subj_obj_swaps = [s.strip() for s in role_swap.split(";") if s.strip()]

        # NEU: Attribute changes
        findings.attribute_changes = self._compare_attributes(old.attributes, new.attributes)

        return findings

    def annotate_tokens(self, text: str) -> list[dict[str, str | int]]:
        """
        Annotate tokens with POS, dependency, and lemma.

        Used for TokenInfo population during document ingestion.

        Args:
            text: Input text to parse

        Returns:
            List of dicts with token annotations
        """
        nlp = self._ensure_loaded()
        doc = nlp(text)

        tokens = []
        for sent in doc.sentences:
            for word in sent.words:
                tokens.append({
                    "text": word.text,
                    "pos": word.upos,
                    "dep": word.deprel,
                    "lemma": word.lemma,
                    "head_idx": word.head - 1 if word.head > 0 else word.id - 1,
                    "idx": word.id - 1,
                    "char_start": word.start_char,
                    "char_end": word.end_char,
                    "feats": word.feats or "",
                })

        return tokens

    def unload(self) -> None:
        """Unload Stanza model to free memory."""
        self._nlp = None
        self.manager.unload(ModelType.STANZA)
