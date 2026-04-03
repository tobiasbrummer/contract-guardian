#!/usr/bin/env python3
"""
Test script for ModernGBERT + GLiNER pipeline.

Pipeline:
1. ModernGBERT Zero-Shot Classification → detect text domain
2. Domain → Label mapping → select appropriate entity labels
3. GLiNER NER → extract entities with domain-specific labels

Usage:
    python cg/scripts/test_domain_ner.py
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================================
# CONFIGURATION
# ============================================================

# ModernGBERT model for zero-shot classification
# Using German BERT for German text, or multilingual model
CLASSIFIER_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

# GLiNER model - multilingual
GLINER_MODEL = "knowledgator/gliner-x-large"  # or "urchade/gliner_multi-v2.1"

# Domain -> Entity Labels mapping
DOMAIN_LABELS = {
    "legal": {
        "labels": ["party", "law_firm", "court", "contract_term", "penalty", "duration", "date"],
        "descriptions": {
            "party": "Vertragspartei, Kläger, Beklagter",
            "law_firm": "Rechtsanwaltskanzlei",
            "court": "Gericht, Behörde",
            "contract_term": "Vertragsbedingung, Klausel",
            "penalty": "Strafe, Vertragsstrafe",
            "duration": "Laufzeit, Frist",
            "date": "Datum, Zeitpunkt",
        }
    },
    "financial": {
        "labels": ["company", "amount", "currency", "percentage", "institution", "date"],
        "descriptions": {
            "company": "Firma, Unternehmen, AG, GmbH",
            "amount": "Geldbetrag, Summe",
            "currency": "Währung (EUR, USD, etc.)",
            "percentage": "Prozentangabe",
            "institution": "Bank, Finanzinstitut",
            "date": "Datum",
        }
    },
    "general": {
        "labels": ["person", "organization", "location", "date", "money"],
        "descriptions": {
            "person": "Person, Name",
            "organization": "Organisation, Firma, Verein",
            "location": "Ort, Stadt, Land",
            "date": "Datum",
            "money": "Geldbetrag",
        }
    },
    "music": {
        "labels": ["artist", "song", "album", "instrument", "genre"],
        "descriptions": {
            "artist": "Künstler, Musiker, Band",
            "song": "Lied, Song, Track",
            "album": "Album, Platte",
            "instrument": "Musikinstrument",
            "genre": "Musikgenre, Stilrichtung",
        }
    }
}

# Candidate domains for zero-shot classification
DOMAINS = list(DOMAIN_LABELS.keys())


# ============================================================
# ZERO-SHOT CLASSIFICATION (Domain Detection)
# ============================================================

def load_classifier():
    """Load the zero-shot classification pipeline."""
    from transformers import pipeline
    
    print(f"Loading zero-shot classifier: {CLASSIFIER_MODEL}...")
    
    device = 0 if torch.cuda.is_available() else -1
    classifier = pipeline(
        "zero-shot-classification",
        model=CLASSIFIER_MODEL,
        device=device,
    )
    
    return classifier


# More descriptive domain labels for better classification
DOMAIN_CANDIDATES = {
    "legal": "Rechtsthemen, Verträge, Gesetze, Anwälte, Gerichte",
    "financial": "Finanzen, Banken, Zinsen, Geld, Aktien, Investments",
    "music": "Musik, Konzerte, Instrumente, Künstler, Songs, Orchester",
    "general": "Allgemeine Nachrichten, Personen, Unternehmen, Technologie",
}


def classify_domain(text: str, classifier) -> tuple[str, float]:
    """
    Classify text into one of the predefined domains using zero-shot.
    
    Returns:
        (domain, confidence) tuple
    """
    # Use descriptive candidates for better classification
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
    
    # Find the domain key for this label
    domain = "general"
    for key, desc in DOMAIN_CANDIDATES.items():
        if desc == best_label:
            domain = key
            break
    
    return domain, confidence


# ============================================================
# GLINER NER
# ============================================================

def load_gliner():
    """Load GLiNER model."""
    print(f"Loading GLiNER: {GLINER_MODEL}...")
    from gliner import GLiNER
    model = GLiNER.from_pretrained(GLINER_MODEL)
    return model


def extract_entities(text: str, gliner_model, labels: list[str], threshold: float = 0.5):
    """Extract entities using GLiNER with the given labels."""
    entities = gliner_model.predict_entities(text, labels, threshold=threshold)
    return entities


# ============================================================
# COMBINED PIPELINE
# ============================================================

def domain_aware_ner(text: str, classifier, gliner_model) -> dict:
    """
    Full pipeline: classify domain, then extract entities with domain-specific labels.
    """
    # Step 1: Classify domain
    domain, confidence = classify_domain(text, classifier)
    print(f"  Domain: {domain} (confidence: {confidence:.2f})")
    
    # Step 2: Get domain-specific labels
    domain_config = DOMAIN_LABELS.get(domain, DOMAIN_LABELS["general"])
    labels = domain_config["labels"]
    print(f"  Labels: {labels}")
    
    # Step 3: Extract entities with GLiNER
    entities = extract_entities(text, gliner_model, labels, threshold=0.4)
    
    return {
        "domain": domain,
        "domain_confidence": confidence,
        "labels_used": labels,
        "entities": entities,
    }


# ============================================================
# TEST CASES
# ============================================================

TEST_TEXTS = [
    # Legal text
    "Der Vertrag zwischen der Acme GmbH und Herrn Max Müller wurde am 1. Januar 2024 beim Amtsgericht Berlin hinterlegt.",
    
    # Music text (should NOT find "organization" for Orchesterklängen)
    "Sie überlappen sich mit spärlicher Live-Orchestermusik und bestehen aus farbenfrohen Orchesterklängen.",
    
    # Financial text
    "Die Deutsche Bank AG erhöhte den Zinssatz auf 3,5% ab dem 15. März 2024.",
    
    # General text
    "Tim Cook, CEO von Apple, kündigte das iPhone 15 in Cupertino, Kalifornien an.",
]


def main():
    print("=" * 60)
    print("Domain-Aware NER Pipeline Test")
    print("=" * 60)
    print()
    
    # Load models
    classifier = load_classifier()
    gliner = load_gliner()
    
    print()
    print("=" * 60)
    print("Running Tests")
    print("=" * 60)
    
    for i, text in enumerate(TEST_TEXTS):
        print()
        print(f"[Test {i+1}]")
        print(f"  Text: {text[:80]}...")
        
        result = domain_aware_ner(text, classifier, gliner)
        
        print(f"  Entities found:")
        if result["entities"]:
            for ent in result["entities"]:
                print(f"    - {ent['text']} ({ent['label']}) score={ent['score']:.2f}")
        else:
            print("    (none)")
        print()


if __name__ == "__main__":
    main()
