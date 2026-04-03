"""
LLM prompts for verdict generation with Fact Injection.

This module defines prompts for the LLM critic using a "Fact Injection"
approach: all analysis is pre-computed and passed as structured signals.
The LLM only aggregates and applies logic rules - no hallucination risk.

Prompt Philosophy:
    - LLM receives pre-computed FACTS, not raw evidence
    - Signals are verbalized (e.g., 95% → "Extrem Hoch")
    - Explicit IF-THEN logic rules guide the decision
    - LLM generates reasoning BEFORE verdict (forced by GBNF grammar)

Signal Verbalization:
    NLI scores are converted to verbal confidence levels:
    - 95%+ → "Extrem Hoch"
    - 80%+ → "Hoch"
    - 60%+ → "Mittel"
    - <60% → "Niedrig"

Output (via GBNF):
    {"reasoning": "...", "label": "trivial|semantic|content|critical", "severity": 0-100}
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cg.models.evidence import (
        DenseFindings,
        EntityFindings,
        GrammarFindings,
        QuantityFindings,
        SentenceEvidence,
        SparseFindings,
    )


# ==========================================
# HELPER KONSTANTEN & FUNKTIONEN
# ==========================================

ENTITY_TYPE_DE = {
    "person": "Person",
    "organization": "Organisation",
    "location": "Ort",
    "date": "Datum",
    "time": "Uhrzeit",
    "duration": "Zeitraum",
    "money": "Geldbetrag",
    "percentage": "Prozentangabe",
    "number": "Zahl",
}


def _verbalize_confidence(score: float) -> str:
    """Wandelt Score (0-1) in verbale Sicherheit um."""
    if score >= 0.95:
        return "eindeutig"
    elif score >= 0.80:
        return "mit hoher Wahrscheinlichkeit"
    elif score >= 0.60:
        return "tendenziell"
    return "unsicher"


def _format_entity(text: str, etype: str) -> str:
    """Format: 'Text (Typ)'"""
    type_de = ENTITY_TYPE_DE.get(etype, etype)
    return f"'{text}' ({type_de})"


def _cosine_hint(cosine: float) -> str:
    if cosine >= 0.90:
        return "sehr ähnliche Bedeutung"
    elif cosine >= 0.70:
        return "ähnliche Bedeutung"
    elif cosine >= 0.50:
        return "teilweise ähnliche Bedeutung"
    return "unterschiedliche Bedeutung"


def _euclidean_hint(euclidean: float) -> str:
    if euclidean < 0.3:
        return "fast identische Intensität"
    elif euclidean < 0.6:
        return "leicht unterschiedliche Betonung"
    elif euclidean < 1.0:
        return "merklich unterschiedliche Intensität"
    return "stark unterschiedliche Betonung"


# ==========================================
# HAUPT VERBALIZE FUNKTIONEN (XML OPTIMIZED)
# ==========================================


def _verbalize_nli_label(signal: str, score: float) -> str:
    """
    Liefert nur den erklärenden Text. Der Score und das Label
    sollten im XML-Attribut stehen (<nli_model score='...'>).
    """
    label_map = {
        "entailment": "eine logische Folgerung vorliegt (B ist Konsequenz aus A)",
        "contradiction": "ein logischer Widerspruch besteht (B verneint oder ändert A)",
        "neutral": "Informationen hinzugefügt oder entfernt wurden (kein direkter Widerspruch)",
    }

    classification = label_map.get(signal.lower(), "die Beziehung unklar ist")
    confidence = _verbalize_confidence(score)

    return f"Die Analyse deutet {confidence} darauf hin, dass {classification}."


def _verbalize_entities(findings: EntityFindings) -> str:
    """
    Listet Entitäts-Änderungen auf.
    Rückgabe: String mit Zeilenumbrüchen (ohne Markdown Header).
    """
    # Wenn gar nichts gefunden wurde
    if not findings.entities_old and not findings.entities_new:
        return ""

    sentences = []

    # 1. Änderungen (Wichtigste zuerst)
    for o, n, e in findings.changed:
        sentences.append(f"KRITISCH - Geändert: {_format_entity(o, e)} → '{n}'.")

    # 2. Hinzugefügt / Entfernt
    if findings.removed:
        items = ", ".join(_format_entity(t, e) for t, e in findings.removed)
        sentences.append(f"Entfernt: {items}.")

    if findings.added:
        items = ", ".join(_format_entity(t, e) for t, e in findings.added)
        sentences.append(f"Hinzugefügt: {items}.")

    # 3. Gemeinsame (Nur als Kontext, falls wir sonst wenig Info haben)
    if findings.common and not findings.changed:
        # Wir limitieren auf 3 Beispiele, um Token zu sparen
        example_common = ", ".join(_format_entity(t, e) for t, e in findings.common[:3])
        sentences.append(f"Identische Ankerpunkte: {example_common}...")

    if not sentences:
        return ""  # Wird vom Builder dann ignoriert

    return "\n".join(f"- {s}" for s in sentences)


def _verbalize_quantities(findings: QuantityFindings) -> str:
    """
    Fokus auf Zahlenänderungen mit Delta-Berechnung.
    """
    if not findings.quantities_old and not findings.quantities_new:
        return ""

    sentences = []

    # 1. Änderungen
    for old_surface, new_surface, rel_change in findings.changed:
        change_pct = rel_change * 100
        direction = f"+{change_pct:.0f}%" if rel_change > 0 else f"{change_pct:.0f}%"
        sentences.append(
            f"KRITISCH - Wert geändert: '{old_surface}' → '{new_surface}' (Delta: {direction})."
        )

    # 2. Weg/Neu
    if findings.removed:
        for surface, _value, _unit in findings.removed:
            sentences.append(f"Entfernt: Wert '{surface}'.")

    if findings.added:
        for surface, _value, _unit in findings.added:
            sentences.append(f"Hinzugefügt: Wert '{surface}'.")

    # 3. Identisch (nur Kontext)
    if not findings.has_changes and findings.quantities_old:
        surfaces = [q[0] for q in findings.quantities_old[:5]]
        sentences.append(f"Konstante Werte: {', '.join(surfaces)}.")

    if not sentences:
        return ""

    return "\n".join(f"- {s}" for s in sentences)


TENSE_DE = {
    "present": "Präsens (Gegenwart)",
    "past": "Präteritum (Vergangenheit)",
    "perfect": "Perfekt (abgeschlossen)",
    "future": "Futur (Zukunft)",
    "unknown": "unbekannt",
}

MOOD_DE = {
    "indicative": "Indikativ (Tatsache)",
    "subjunctive": "Konjunktiv (Möglichkeit/Wunsch)",
}


def _verbalize_grammar(findings: GrammarFindings) -> str:
    """
    Fokus auf strukturelle Änderungen (Negation, Modalität, Tempus, Modus).
    """
    if not findings.has_changes:
        return "Keine relevanten syntaktischen Änderungen."

    sentences = []

    # Hauptverb
    if findings.root_old and findings.root_new and findings.root_old != findings.root_new:
        sentences.append(f"Aktion (Verb) geändert: '{findings.root_old}' → '{findings.root_new}'.")

    # Negation (Sehr wichtig für NLI Check)
    if findings.negation_added is True:
        sentences.append("KRITISCH: Verneinung hinzugefügt (Bedeutungsumkehr!).")
    elif findings.negation_added is False:
        sentences.append("KRITISCH: Verneinung entfernt (Bedeutungsumkehr!).")

    # Modalverben (Dürfen vs Müssen)
    if findings.modal_old != findings.modal_new:
        old_str = "/".join(findings.modal_old) or "keines"
        new_str = "/".join(findings.modal_new) or "keines"
        sentences.append(f"Pflicht/Möglichkeit geändert: {old_str} → {new_str}.")

    # Tempus (Stanza) - wichtig für zeitliche Bedeutung
    if findings.tense_old and findings.tense_new and findings.tense_old != findings.tense_new:
        old_tense = TENSE_DE.get(findings.tense_old, findings.tense_old)
        new_tense = TENSE_DE.get(findings.tense_new, findings.tense_new)
        sentences.append(f"Zeitform geändert: {old_tense} → {new_tense}.")

    # Modus (Stanza) - sehr wichtig! Indikativ vs Konjunktiv
    if findings.mood_old and findings.mood_new and findings.mood_old != findings.mood_new:
        old_mood = MOOD_DE.get(findings.mood_old, findings.mood_old)
        new_mood = MOOD_DE.get(findings.mood_new, findings.mood_new)
        sentences.append(f"KRITISCH: Aussageform geändert: {old_mood} → {new_mood}.")

    # Diskursmarker
    if findings.discourse_added:
        sentences.append(f"Diskursmarker hinzugefügt: {', '.join(findings.discourse_added)}.")
    if findings.discourse_removed:
        sentences.append(f"Diskursmarker entfernt: {', '.join(findings.discourse_removed)}.")

    # Subjekt/Objekt Tausch
    for swap in findings.subj_obj_swaps:
        sentences.append(f"KRITISCH: Rollentausch (Wer tut was?): {swap}.")

    # NEU: Attribut-Änderungen (Adjektive/Adverbien)
    if hasattr(findings, "attribute_changes") and findings.attribute_changes:
        for old_a, new_a in findings.attribute_changes:
            sentences.append(f"KRITISCH: Eigenschaft (Adjektiv) geändert: '{old_a}' → '{new_a}'.")

    # Voice (Aktiv/Passiv)
    if findings.voice_change:
        voice_de = findings.voice_change.replace("_zu_", " → ").replace("aktiv", "Aktiv").replace("passiv", "Passiv")
        sentences.append(f"Stiländerung: {voice_de}.")

    if not sentences:
        return "Nur triviale Umstellungen."

    return "\n".join(f"- {s}" for s in sentences)


def _verbalize_entity_positions(evidence_items: list) -> str:
    """
    Verbalisiert Entity-Position-Signale (Swaps und Replacements).

    Diese kommen vom EntityPositionChecker (LCS-Diff basiert) und zeigen
    an, wo Entities vertauscht oder ersetzt wurden.
    """
    # Filter relevant items
    pos_items = [
        item for item in evidence_items
        if item.signal in ("entity_replacement", "entity_swap")
    ]

    if not pos_items:
        return ""

    sentences = []
    for item in pos_items:
        if item.signal == "entity_swap":
            sentences.append(f"KRITISCH: {item.details}")
        elif item.signal == "entity_replacement":
            sentences.append(f"KRITISCH: {item.details}")

    return "\n".join(f"- {s}" for s in sentences)


def _verbalize_dense(findings: DenseFindings) -> str:
    """
    Kompakte Vektor-Zusammenfassung.
    """
    if findings is None:
        return ""

    # Kurzform für XML-Content
    return (
        f"Kosinus-Ähnlichkeit: {findings.cosine_similarity:.2f} ({findings.similarity_level}). "
        f"Interpretation: {_cosine_hint(findings.cosine_similarity)}."
    )


def _verbalize_sparse(findings: SparseFindings) -> str:
    """
    Keyword-Analyse (limitiert auf die wichtigsten Terms).
    """
    # Jaccard
    jaccard_pct = findings.jaccard * 100
    base_info = f"Wortschatz-Überlappung: {jaccard_pct:.0f}%."

    changes = []

    # Wir sortieren und limitieren auf Top 5, um Context Window zu schonen
    if findings.removed:
        removed_str = ", ".join(sorted(findings.removed)[:5])
        changes.append(f"Fehlende Begriffe: {removed_str}")

    if findings.added:
        added_str = ", ".join(sorted(findings.added)[:5])
        changes.append(f"Neue Begriffe: {added_str}")

    if not changes:
        return f"{base_info} (Vokabular weitgehend identisch)."

    return f"{base_info} " + " ".join(changes)


# === System Prompt (Fact Aggregation Engine) ===

CRITIC_SYSTEM_PROMPT = """Du bist ein JSON-Generator.
ANTWORTE NUR MIT JSON. KEIN MARKDOWN.
Schema:
1. <think>Dein Denkprozess</think>
2. Das JSON Objekt: { "reasoning": "...", "change_type": "...", "severity": 0-100 }"""

# Legacy alias
SYSTEM_PROMPT = CRITIC_SYSTEM_PROMPT


def build_full_prompt(evidence: SentenceEvidence) -> str:
    """
    Baut den vollständigen User-Prompt aus allen strukturierten Findings.

    Verwendet die strukturierten Findings aus dem SentenceEvidence-Objekt
    und verbalisiert sie für den LLM-Prompt.

    Args:
        evidence: SentenceEvidence mit Texten und strukturierten Findings

    Returns:
        Vollständiger Prompt mit allen verbalisierten Analysen
    """
    # Liste für die Prompt-Zeilen
    xml = []

    # 1. Root Container öffnen
    xml.append("<case_file>")

    # 2. Die Texte (Die "Wahrheit")
    xml.append("  <evidence_text>")
    xml.append(f"    <text_a_original>{evidence.text_old}</text_a_original>")
    xml.append(f"    <text_b_variant>{evidence.text_new}</text_b_variant>")
    xml.append("  </evidence_text>")

    # 3. Die Metriken (Die "Indizien")
    xml.append("  <automated_signals>")

    # NLI - Hier extrahieren wir die Werte direkt, falls möglich, für maximale Präzision
    if evidence.nli_signal and evidence.nli_score is not None:
        # Wir geben dem Modell das Label direkt als Attribut -> sehr starkes Signal
        xml.append(
            f"    <nli_model label='{evidence.nli_signal}' confidence='{evidence.nli_score:.2f}'>"
        )
        # Optional: Den verbalisierten Text als Content
        xml.append(f"      {_verbalize_nli_label(evidence.nli_signal, evidence.nli_score)}")
        xml.append("    </nli_model>")

    # Vektoren (Semantik & Keywords)
    xml.append("    <vector_metrics>")
    if evidence.dense:
        xml.append(f"      <semantic_dense>{_verbalize_dense(evidence.dense)}</semantic_dense>")
    if evidence.sparse:
        xml.append(f"      <lexical_sparse>{_verbalize_sparse(evidence.sparse)}</lexical_sparse>")
    xml.append("    </vector_metrics>")

    # Entitäten (GLiNER) - Wichtigster Check für Fakten
    if evidence.entities:
        xml.append("    <entity_analysis_gliner>")
        xml.append(f"      {_verbalize_entities(evidence.entities)}")
        xml.append("    </entity_analysis_gliner>")

    # Entity-Position-Analyse (LCS-Diff) - Swaps und Replacements
    entity_pos_text = _verbalize_entity_positions(evidence.items)
    if entity_pos_text:
        xml.append("    <entity_position_analysis>")
        xml.append(f"      {entity_pos_text}")
        xml.append("    </entity_position_analysis>")

    # Zahlen/Quantities
    if evidence.quantities:
        xml.append("    <quantities_check>")
        xml.append(f"      {_verbalize_quantities(evidence.quantities)}")
        xml.append("    </quantities_check>")

    # Grammatik/Syntax (Stanza)
    if evidence.grammar:
        xml.append("    <syntax_diff_stanza>")
        xml.append(f"      {_verbalize_grammar(evidence.grammar)}")
        xml.append("    </syntax_diff_stanza>")

    xml.append("  </automated_signals>")
    xml.append("</case_file>")

    # 4. Die Instruktion (Außerhalb der Daten, damit sie nicht "überlesen" wird)
    xml.append("")

    # AM ENDE DER FUNKTION: Die Instruction schärfen
    xml.append("\n<instruction>")

    # Hier injizieren wir den Hinweis!
    nli_hint = ""
    if evidence.nli_signal:
        nli_hint = f"HINWEIS: Das NLI-Modell meldet '{evidence.nli_signal}' ({evidence.nli_score:.2f})."

    xml.append(f"{nli_hint} Starte deine Analyse im <think> Block.")
    xml.append("Prüfe Diskrepanzen zwischen NLI und Text. Generiere danach das JSON.")
    xml.append("</instruction>")

    return "\n".join(xml)


def build_chat_messages(
    evidence: SentenceEvidence,
    context_before: str = "",  # noqa: ARG001
    context_after: str = "",  # noqa: ARG001
) -> list[dict[str, str]]:
    """
    Build chat messages for OpenAI-style API.

    Args:
        evidence: SentenceEvidence containing texts and structured findings
        context_before: Optional preceding sentence for context (unused)
        context_after: Optional following sentence for context (unused)

    Returns:
        List of message dicts with 'role' and 'content' keys
    """
    user_content = build_full_prompt(evidence)

    return [
        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def format_evidence_summary(evidence: SentenceEvidence) -> str:
    """
    Format evidence items as a summary string.

    Args:
        evidence: SentenceEvidence with collected evidence items

    Returns:
        Semicolon-separated summary string, or "Keine Beweise" if empty
    """
    if not evidence.items:
        return "Keine Beweise"

    summaries: list[str] = []

    if evidence.has_contradiction:
        summaries.append("Widerspruch erkannt")

    if evidence.has_entity_change:
        summaries.append(f"Entity-Änderungen: {len(evidence.changed_entities)}")

    if evidence.has_quantity_change:
        summaries.append(f"Zahlen-Änderungen: {len(evidence.changed_quantities)}")

    if evidence.has_grammar_change:
        grammar_items = [i for i in evidence.items if i.source == "grammar"]
        signals = [i.signal for i in grammar_items]
        if "negation_changed" in signals:
            summaries.append("Negation geändert")
        if "modal_changed" in signals:
            summaries.append("Modalverb geändert")

    return "; ".join(summaries) if summaries else "Keine kritischen Beweise"
