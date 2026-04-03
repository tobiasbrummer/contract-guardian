#!/usr/bin/env python3
"""
Test script for prompt verbalization with mock data.

Usage:
    PYTHONPATH=. python cg/scripts/test_verbalization.py

Shows the generated prompt sections for different scenarios.
"""

from cg.models.evidence import (
    DenseFindings,
    EntityFindings,
    GrammarFindings,
    QuantityFindings,
    SparseFindings,
)
from cg.verdict.prompts import (
    _verbalize_dense,
    _verbalize_entities,
    _verbalize_grammar,
    _verbalize_quantities,
    _verbalize_sparse,
    build_full_prompt,
)


def test_entity_verbalization():
    """Test various entity scenarios."""

    print("=" * 60)
    print("TEST: Entity-Verbalisierung")
    print("=" * 60)

    # Scenario 1: PAWS-X typischer Fall - Entities entfernt
    print("\n--- Szenario 1: Entities entfernt (PAWS-X Stil) ---")
    findings1 = EntityFindings(
        entities_old=[
            ("Fannie Flono", "person"),
            ("Augusta", "location"),
            ("GA", "location"),
        ],
        entities_new=[
            ("Fannie Flono", "person"),
        ],
        removed=[("Augusta", "location"), ("GA", "location")],
        common=[("Fannie Flono", "person")],
    )
    print(_verbalize_entities(findings1))

    # Scenario 2: Entities hinzugefügt
    print("\n--- Szenario 2: Entities hinzugefügt ---")
    findings2 = EntityFindings(
        entities_old=[("Max Müller", "person")],
        entities_new=[
            ("Max Müller", "person"),
            ("Acme GmbH", "organization"),
            ("Berlin", "location"),
        ],
        added=[("Acme GmbH", "organization"), ("Berlin", "location")],
        common=[("Max Müller", "person")],
    )
    print(_verbalize_entities(findings2))

    # Scenario 3: Entity geändert
    print("\n--- Szenario 3: Entity geändert ---")
    findings3 = EntityFindings(
        entities_old=[("500 Euro", "money")],
        entities_new=[("750 Euro", "money")],
        changed=[("500 Euro", "750 Euro", "money")],
    )
    print(_verbalize_entities(findings3))

    # Scenario 4: Kombination
    print("\n--- Szenario 4: Mehrere Änderungen ---")
    findings4 = EntityFindings(
        entities_old=[
            ("Max Müller", "person"),
            ("1. Januar 2024", "date"),
            ("500 Euro", "money"),
        ],
        entities_new=[
            ("Maximilian Müller", "person"),
            ("1. Februar 2024", "date"),
            ("Berlin", "location"),
        ],
        changed=[
            ("Max Müller", "Maximilian Müller", "person"),
            ("1. Januar 2024", "1. Februar 2024", "date"),
        ],
        removed=[("500 Euro", "money")],
        added=[("Berlin", "location")],
    )
    print(_verbalize_entities(findings4))

    # Scenario 5: Keine Entities
    print("\n--- Szenario 5: Keine Entities ---")
    findings5 = EntityFindings()
    result = _verbalize_entities(findings5)
    print(result if result else "(Kein Output - keine Entities)")

    # Scenario 6: Identische Entities
    print("\n--- Szenario 6: Identische Entities (keine Änderung) ---")
    findings6 = EntityFindings(
        entities_old=[("Berlin", "location"), ("Max", "person")],
        entities_new=[("Berlin", "location"), ("Max", "person")],
        common=[("Berlin", "location"), ("Max", "person")],
    )
    print(_verbalize_entities(findings6))


def test_quantity_verbalization():
    """Test various quantity/number scenarios."""

    print("=" * 60)
    print("TEST: Quantity/Zahlen-Verbalisierung")
    print("=" * 60)

    # Scenario 1: Zahl erhöht
    print("\n--- Szenario 1: Zahl erhöht ---")
    findings1 = QuantityFindings(
        quantities_old=[("100 Euro", 100, "euro")],
        quantities_new=[("150 Euro", 150, "euro")],
        changed=[("100 Euro", "150 Euro", 0.5)],
    )
    print(_verbalize_quantities(findings1))

    # Scenario 2: Frist verkürzt
    print("\n--- Szenario 2: Frist verkürzt ---")
    findings2 = QuantityFindings(
        quantities_old=[("30 Tage", 30, "day")],
        quantities_new=[("7 Tage", 7, "day")],
        changed=[("30 Tage", "7 Tage", -0.767)],
    )
    print(_verbalize_quantities(findings2))

    # Scenario 3: Zahl entfernt
    print("\n--- Szenario 3: Zahl entfernt ---")
    findings3 = QuantityFindings(
        quantities_old=[("500 Euro", 500, "euro"), ("30 Tage", 30, "day")],
        quantities_new=[("30 Tage", 30, "day")],
        removed=[("500 Euro", 500, "euro")],
    )
    print(_verbalize_quantities(findings3))

    # Scenario 4: Zahl hinzugefügt
    print("\n--- Szenario 4: Zahl hinzugefügt ---")
    findings4 = QuantityFindings(
        quantities_old=[],
        quantities_new=[("14 Tage", 14, "day")],
        added=[("14 Tage", 14, "day")],
    )
    print(_verbalize_quantities(findings4))

    # Scenario 5: Mehrere Änderungen
    print("\n--- Szenario 5: Mehrere Änderungen ---")
    findings5 = QuantityFindings(
        quantities_old=[("100 Euro", 100, "euro"), ("30 Tage", 30, "day")],
        quantities_new=[("150 Euro", 150, "euro"), ("14 Tage", 14, "day"), ("5%", 5, "percent")],
        changed=[("100 Euro", "150 Euro", 0.5), ("30 Tage", "14 Tage", -0.533)],
        added=[("5%", 5, "percent")],
    )
    print(_verbalize_quantities(findings5))

    # Scenario 6: Keine Zahlen
    print("\n--- Szenario 6: Keine Zahlen ---")
    findings6 = QuantityFindings()
    result = _verbalize_quantities(findings6)
    print(result if result else "(Kein Output - keine Zahlen)")

    # Scenario 7: Identische Zahlen
    print("\n--- Szenario 7: Identische Zahlen ---")
    findings7 = QuantityFindings(
        quantities_old=[("100 Euro", 100, "euro")],
        quantities_new=[("100 Euro", 100, "euro")],
    )
    print(_verbalize_quantities(findings7))


def test_dense_verbalization():
    """Test various dense/semantic scenarios."""

    print("=" * 60)
    print("TEST: Dense/Semantische Verbalisierung")
    print("=" * 60)

    # Scenario 1: Sehr ähnlich (identisch)
    print("\n--- Szenario 1: Nahezu identisch ---")
    findings1 = DenseFindings(
        cosine_similarity=0.98,
        euclidean_distance=0.15,
    )
    print(_verbalize_dense(findings1))

    # Scenario 2: Gleiche Bedeutung, andere Betonung
    print("\n--- Szenario 2: Gleiche Bedeutung, andere Betonung ---")
    findings2 = DenseFindings(
        cosine_similarity=0.92,
        euclidean_distance=0.75,
    )
    print(_verbalize_dense(findings2))

    # Scenario 3: Mittlere Ähnlichkeit
    print("\n--- Szenario 3: Mittlere Ähnlichkeit ---")
    findings3 = DenseFindings(
        cosine_similarity=0.75,
        euclidean_distance=0.55,
    )
    print(_verbalize_dense(findings3))

    # Scenario 4: Niedrige Ähnlichkeit (unterschiedlich)
    print("\n--- Szenario 4: Unterschiedliche Bedeutung ---")
    findings4 = DenseFindings(
        cosine_similarity=0.35,
        euclidean_distance=1.2,
    )
    print(_verbalize_dense(findings4))


def test_sparse_verbalization():
    """Test various sparse/keyword scenarios."""

    print("=" * 60)
    print("TEST: Sparse/Keyword-Verbalisierung")
    print("=" * 60)

    # Scenario 1: Niedrige Überlappung
    print("\n--- Szenario 1: Niedrige Überlappung ---")
    findings1 = SparseFindings(
        keywords_old={"vertrag": 0.8, "frist": 0.6, "kündigung": 0.5},
        keywords_new={"vereinbarung": 0.7, "termin": 0.5},
        common=[],
        removed=["vertrag", "frist", "kündigung"],
        added=["vereinbarung", "termin"],
        jaccard=0.0,
        manhattan=3.1,
    )
    print(_verbalize_sparse(findings1))

    # Scenario 2: Hohe Überlappung
    print("\n--- Szenario 2: Hohe Überlappung ---")
    findings2 = SparseFindings(
        keywords_old={"vertrag": 0.8, "frist": 0.6, "partei": 0.5},
        keywords_new={"vertrag": 0.8, "frist": 0.7, "partei": 0.5},
        common=["vertrag", "frist", "partei"],
        removed=[],
        added=[],
        jaccard=1.0,
        manhattan=0.1,
    )
    print(_verbalize_sparse(findings2))

    # Scenario 3: Mittlere Überlappung mit vielen Keywords
    print("\n--- Szenario 3: Mittlere Überlappung ---")
    findings3 = SparseFindings(
        keywords_old={"mieter": 0.9, "vermieter": 0.8, "wohnung": 0.7, "kaution": 0.6},
        keywords_new={"mieter": 0.9, "vermieter": 0.8, "haus": 0.7, "zahlung": 0.5},
        common=["mieter", "vermieter"],
        removed=["wohnung", "kaution"],
        added=["haus", "zahlung"],
        jaccard=0.33,
        manhattan=2.5,
    )
    print(_verbalize_sparse(findings3))

    # Scenario 4: Keine Keywords
    print("\n--- Szenario 4: Keine Keywords ---")
    findings4 = SparseFindings()
    result = _verbalize_sparse(findings4)
    print(result if result else "(Kein Output - keine Keywords)")


def test_grammar_verbalization():
    """Test various grammar scenarios."""

    print("=" * 60)
    print("TEST: Grammatik-Verbalisierung")
    print("=" * 60)

    # Scenario 1: Negation hinzugefügt
    print("\n--- Szenario 1: Negation hinzugefügt ---")
    findings1 = GrammarFindings(
        negation_added=True,
        negation_words=["nicht"],
    )
    print(_verbalize_grammar(findings1))

    # Scenario 2: Modalverb geändert
    print("\n--- Szenario 2: Modalverb geändert ---")
    findings2 = GrammarFindings(
        modal_old=["müssen"],
        modal_new=["können"],
    )
    print(_verbalize_grammar(findings2))

    # Scenario 3: Subjekt-Objekt-Tausch
    print("\n--- Szenario 3: Subjekt-Objekt-Tausch ---")
    findings3 = GrammarFindings(
        subj_obj_swaps=["'Mieter' war Subjekt, ist jetzt Objekt"],
    )
    print(_verbalize_grammar(findings3))

    # Scenario 4: Aktiv zu Passiv
    print("\n--- Szenario 4: Aktiv zu Passiv ---")
    findings4 = GrammarFindings(
        voice_change="aktiv_zu_passiv",
    )
    print(_verbalize_grammar(findings4))

    # Scenario 5: Kombination mehrerer Änderungen
    print("\n--- Szenario 5: Mehrere Änderungen kombiniert ---")
    findings5 = GrammarFindings(
        negation_added=True,
        negation_words=["nicht", "kein"],
        modal_old=["müssen", "sollen"],
        modal_new=["können"],
        subj_obj_swaps=[
            "'Vermieter' war Subjekt, ist jetzt Objekt",
            "'Mieter' war Objekt, ist jetzt Subjekt"
        ],
        voice_change="aktiv_zu_passiv",
    )
    print(_verbalize_grammar(findings5))

    # Scenario 6: Keine Änderungen
    print("\n--- Szenario 6: Keine Änderungen ---")
    findings6 = GrammarFindings()
    result = _verbalize_grammar(findings6)
    print(result if result else "(Kein Output - keine Änderungen)")

    # Scenario 7: Negation entfernt
    print("\n--- Szenario 7: Negation entfernt ---")
    findings7 = GrammarFindings(
        negation_added=False,
        negation_words=["nicht"],
    )
    print(_verbalize_grammar(findings7))


def test_full_prompt():
    """Test complete prompt generation."""

    print("=" * 60)
    print("TEST: Kompletter Prompt")
    print("=" * 60)

    # Realistisches Szenario: Vertragsänderung
    print("\n--- Szenario: Vertragsänderung mit mehreren Signalen ---")

    text_old = "Der Mieter muss die Kaution von 500 Euro innerhalb von 30 Tagen zahlen."
    text_new = "Der Mieter kann die Kaution von 750 Euro innerhalb von 14 Tagen zahlen."

    grammar = GrammarFindings(
        negation_added=None,
        modal_old=["müssen"],
        modal_new=["können"],
    )

    entities = EntityFindings(
        entities_old=[("Mieter", "person")],
        entities_new=[("Mieter", "person")],
        common=[("Mieter", "person")],
    )

    quantities = QuantityFindings(
        quantities_old=[("500 Euro", 500, "euro"), ("30 Tagen", 30, "day")],
        quantities_new=[("750 Euro", 750, "euro"), ("14 Tagen", 14, "day")],
        changed=[("500 Euro", "750 Euro", 0.5), ("30 Tagen", "14 Tagen", -0.533)],
    )

    dense = DenseFindings(
        cosine_similarity=0.85,
        euclidean_distance=0.62,
    )

    sparse = SparseFindings(
        keywords_old={"mieter": 0.9, "kaution": 0.8, "zahlen": 0.7, "euro": 0.6},
        keywords_new={"mieter": 0.9, "kaution": 0.8, "zahlen": 0.7, "euro": 0.6},
        common=["mieter", "kaution", "zahlen", "euro"],
        jaccard=1.0,
        manhattan=0.0,
    )

    prompt = build_full_prompt(
        text_old=text_old,
        text_new=text_new,
        nli_signal="neutral",
        nli_score=0.78,
        grammar=grammar,
        entities=entities,
        quantities=quantities,
        dense=dense,
        sparse=sparse,
    )

    print(prompt)

    # Minimales Szenario
    print("\n" + "=" * 60)
    print("\n--- Szenario: Minimal (nur NLI) ---")

    prompt_minimal = build_full_prompt(
        text_old="Der Vertrag ist gültig.",
        text_new="Der Vertrag ist ungültig.",
        nli_signal="contradiction",
        nli_score=0.95,
    )

    print(prompt_minimal)


if __name__ == "__main__":
    test_entity_verbalization()
    print("\n")
    test_quantity_verbalization()
    print("\n")
    test_dense_verbalization()
    print("\n")
    test_sparse_verbalization()
    print("\n")
    test_grammar_verbalization()
    print("\n")
    test_full_prompt()
