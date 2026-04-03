import stanza
import torch
import pandas as pd
import json
import gc
import re
from gliner import GLiNER
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from germansentiment import SentimentModel
# FastCoref ist optional, falls Installation schwierig ist, fangen wir das ab
try:
    from fastcoref import FCoref
    HAS_COREF = True
except ImportError:
    HAS_COREF = False
    print("Info: 'fastcoref' nicht installiert. Pronomen-Auflösung wird übersprungen.")

# ==============================================================================
# KONFIGURATION & RAM-MANAGEMENT
# ==============================================================================

DEVICE = 0 if torch.cuda.is_available() else -1
DEVICE_STR = "cuda" if torch.cuda.is_available() else "cpu"

def clean_memory():
    """Hilft, den VRAM zwischen den Modellen freizuräumen."""
    gc.collect()
    torch.cuda.empty_cache()

print(f">>> Starte Ultimate Pipeline auf: {DEVICE_STR.upper()}")

# ==============================================================================
# SCHRITT 1: NLI (Natural Language Inference) - Der Logik-Check
# ==============================================================================

def run_nli_check(satz_a, satz_b):
    print("   [1/7] Lade NLI Modell (Widerspruchs-Prüfung)...")
    # Wir nutzen DeBERTa für NLI (Entailment/Contradiction)
    model_name = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    nli_pipe = pipeline("zero-shot-classification", model=model_name, device=DEVICE)
    
    # Trick: Wir fragen das Modell, ob Satz B eine "Folgerung" oder ein "Widerspruch" zu A ist
    # Wir nutzen hier die Hypothesen-Konstruktion
    input_text = f"{satz_a} [SEP] {satz_b}"
    labels = ["Widerspruch", "Übereinstimmung", "Neutral"]
    
    result = nli_pipe(input_text, labels, multi_label=False)
    
    clean_memory()
    return f"{result['labels'][0]} ({result['scores'][0]:.2f})"

# ==============================================================================
# SCHRITT 2: COREF (Pronomen Auflösung)
# ==============================================================================

def resolve_coreference(text_block):
    if not HAS_COREF: return text_block
    print("   [2/7] Lade Coref Modell (Pronomen-Auflösung)...")
    
    model = FCoref(device=DEVICE_STR)
    preds = model.predict(texts=[text_block])
    resolved_text = preds[0].get_resolved_text()
    
    clean_memory()
    return resolved_text

# ==============================================================================
# SCHRITT 3: REBEL (Relation Extraction) - Wissensgraph
# ==============================================================================

def extract_triplets(text):
    print("   [3/7] Lade REBEL (Beziehungs-Extraktion)...")
    # Babelscape/rebel-large ist mächtig, extrahiert Tripel
    try:
        triplet_extractor = pipeline('text2text-generation', model='Babelscape/rebel-large', tokenizer='Babelscape/rebel-large', device=DEVICE)
        
        # Parameter für REBEL
        gen_kwargs = {
            "max_length": 256,
            "length_penalty": 0,
            "num_beams": 3,
            "num_return_sequences": 1,
        }
        
        model_inputs = triplet_extractor(text, **gen_kwargs)
        extracted_text = model_inputs[0]["generated_text"]
        
        # REBEL Output parsen (Triplets sind kodiert)
        triplets = []
        relation, subject, relation, object_ = '', '', '', ''
        text_clean = extracted_text.strip()
        current = 'x'
        subject = ''
        
        # Einfacher Parser für REBEL Syntax (<triplet>, <subj>, <obj>)
        # Dies ist eine vereinfachte Implementierung, da REBEL komplexe Tokens nutzt
        # Wir nehmen hier den Raw-Output, da Parsing komplex ist, oder einen Platzhalter
        # Für Demo-Zwecke geben wir den generierten String zurück, der oft lesbar ist
        
        clean_memory()
        return extracted_text # Enthält Tripel wie "Bank <subject> Zinsen <object> erhöhen"
    except Exception as e:
        print(f"Rebel Error: {e}")
        clean_memory()
        return "Keine Relationen gefunden"

# ==============================================================================
# SCHRITT 4: DYNAMISCHE LABELS (ModernGBERT)
# ==============================================================================

def get_topic_labels(text):
    print("   [4/7] Lade ModernGBERT (Themen-Erkennung)...")
    model_name = "LSX-UniWue/ModernGBERT_1B"
    try:
        fill_mask = pipeline("fill-mask", model=model_name, device=DEVICE)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        mask_token = tokenizer.mask_token
        
        short_text = text[:300]
        prompt = f"{short_text}\n\nDieser Text handelt thematisch von: {mask_token}."
        
        preds = fill_mask(prompt)
        labels = [p['token_str'].strip().capitalize() for p in preds if len(p['token_str']) > 2 and p['token_str'].isalpha()]
        
        clean_memory()
        defaults = ["Person", "Organisation", "Ort", "Datum", "Betrag", "Gesetz", "Emotion", "Gefühl", "Handlung"]
        return list(set(labels + defaults))
    except Exception as e:
        print(f"GBERT Error: {e}")
        clean_memory()
        return ["Person", "Organisation", "Inhalt"]

# ==============================================================================
# SCHRITT 5: GLiNER & SENTIMENT
# ==============================================================================

def analyze_entities_sentiment(text, labels):
    print("   [5/7] Lade GLiNER & GermanSentiment...")
    
    # 1. GLiNER
    gliner = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")
    if torch.cuda.is_available(): gliner = gliner.to("cuda")
    
    entities = gliner.predict_entities(text, labels)
    ner_str = ", ".join([f"{e['text']} ({e['label']})" for e in entities])
    
    # 2. Sentiment
    sent_model = SentimentModel()
    classes, probs = sent_model.predict_sentiment([text], output_probabilities=True)
    sentiment_res = f"{classes[0]} ({probs[0][0][1]:.2f})"
    
    del gliner
    del sent_model
    clean_memory()
    
    return ner_str, sentiment_res

# ==============================================================================
# SCHRITT 6 & 7: STANZA & REGEX (Syntax & Logik)
# ==============================================================================

def analyze_syntax_logic(text):
    print("   [6/7] Lade Stanza (Syntax)...")
    nlp = stanza.Pipeline(lang='de', processors='tokenize,mwt,pos,lemma,depparse', verbose=False, use_gpu=(DEVICE==0))
    doc = nlp(text)
    sent = doc.sentences[0]
    
    # --- Interne Hilfsfunktionen für Stanza ---
    def parse_feats(feats_str):
        if not feats_str: return {}
        return {item.split('=')[0]: item.split('=')[1] for item in feats_str.split('|')}

    root_word = [w for w in sent.words if w.head == 0][0]
    copula_word = None
    for w in sent.words:
        if w.head == root_word.id and w.deprel == "cop": copula_word = w; break
        
    # Tempus/Modus
    target = copula_word if copula_word else root_word
    if not copula_word:
        aux = None
        for w in sent.words:
            if w.head == root_word.id and w.deprel in ["aux", "aux:pass"]: aux = w
        if aux: target = aux
    
    feats = parse_feats(target.feats)
    tense = feats.get("Tense", "N/A")
    mood = feats.get("Mood", "Ind")
    if not copula_word and tense == "Pres" and parse_feats(root_word.feats).get("VerbForm") == "Part": tense = "Perfekt"
    
    is_passive = False
    if not copula_word:
        for w in sent.words:
            if w.deprel == "aux:pass" and w.head == root_word.id: is_passive = True

    # Rollen
    actor, recipient, theme = [], [], []
    if copula_word:
        theme.append(root_word.text)
        for w in sent.words:
            if w.head == root_word.id:
                if w.deprel == "nsubj": actor.append(w.text)
                elif w.deprel in ["nmod", "obl"]: theme.append(w.text)
    else:
        for w in sent.words:
            if w.head != root_word.id: continue
            f = parse_feats(w.feats); c = f.get("Case", "N/A")
            if is_passive and w.deprel.startswith("obl"):
                 children = [x for x in sent.words if x.head == w.id]
                 if any(ch.lemma == "von" for ch in children): actor.append(w.text); continue
            if w.deprel.startswith("nsubj"): recipient.append(w.text) if is_passive else actor.append(w.text)
            elif c == "Dat": recipient.append(w.text)
            elif c == "Acc": theme.append(w.text)
            elif w.deprel.startswith("obl") and w.text not in actor: theme.append(w.text)
            elif w.deprel == "obj" and c == "N/A": theme.append(w.text)
            
    # Attribute & Diskurs
    adj, mod, diskurs = [], [], []
    signals = {"aber": "Gegensatz", "weil": "Kausal", "jedoch": "Gegensatz", "und": "Verbindung"}
    for w in sent.words:
        if w.upos == "AUX" and w.lemma in ["müssen", "können", "dürfen", "sollen"]: mod.append(w.lemma)
        if w.upos in ["ADJ", "ADV"] and w.lemma != "nicht": adj.append(w.text)
        if w.lemma.lower() in signals: diskurs.append(f"{w.text} ({signals[w.lemma.lower()]})")
        
    neg = "JA" if [w for w in sent.words if w.lemma in ["nicht", "kein", "nie"]] else "NEIN"
    
    # [7/7] REGEX: Zahlen
    nums = re.findall(r'\d+([.,]\d+)?', text)
    
    # Cleanup Stanza
    del nlp
    clean_memory()

    return {
        "Hauptverb": copula_word.lemma if copula_word else root_word.lemma,
        "Tempus": tense,
        "Modus": "Konjunktiv" if mood == "Sub" else "Indikativ",
        "Genus Verbi": "Zustand (Copula)" if copula_word else ("Passiv" if is_passive else "Aktiv"),
        "Akteur": ", ".join(actor),
        "Empfänger": ", ".join(recipient),
        "Inhalt/Rolle": ", ".join(theme),
        "Attribute": ", ".join(adj),
        "Diskurs": ", ".join(diskurs),
        "Negation": neg,
        "Gefundene Zahlen": ", ".join([str(n) for n in nums]) if nums else "Keine"
    }

# ==============================================================================
# HAUPT-ORCHESTRIERUNG
# ==============================================================================

def analyze_pair(satz_a, satz_b):
    print(f"\n{'#'*60}\nSTARTE ANALYSE FÜR SATZPAAR\n{'#'*60}")
    
    # 1. Beziehungsebene (A vs B)
    nli_result = run_nli_check(satz_a, satz_b)
    
    # 2. Coref (Kontext verbessern)
    # Wir lösen Pronomen auf, um dem LLM Kontext zu geben, analysieren aber die Originalsätze
    # um die Grammatik nicht zu zerstören.
    context_resolved = resolve_coreference(f"{satz_a} {satz_b}")
    
    # 3. Einzelanalyse der Sätze
    analyzed_sentences = {}
    
    for label, text in [("Satz A", satz_a), ("Satz B", satz_b)]:
        print(f"\n--- Analysiere {label} ---")
        
        # A. Relationen (Knowledge Graph)
        rebel_data = extract_triplets(text)
        
        # B. Themen & Labels
        dynamic_labels = get_topic_labels(text)
        
        # C. Entities & Sentiment
        ner_data, sentiment_data = analyze_entities_sentiment(text, dynamic_labels)
        
        # D. Syntax & Logik
        syntax_data = analyze_syntax_logic(text)
        
        # Merge
        analyzed_sentences[label] = {
            "Original Text": text,
            "Wissens-Relationen (REBEL)": rebel_data,
            "Sentiment": sentiment_data,
            "Entitäten (GLiNER)": ner_data,
            **syntax_data # Syntax Dictionary entpacken
        }

    # 4. Finales JSON bauen
    final_output = {
        "Globaler Kontext (Coref Resolved)": context_resolved,
        "Logischer Vergleich (NLI)": nli_result,
        "Analysen": analyzed_sentences
    }
    
    return final_output

# ==============================================================================
# RUN
# ==============================================================================

if __name__ == "__main__":
    # Test-Daten
    s1 = "Die Bank teilt dem Kunden Zinsänderungen mit."
    s2 = "Der Kunde wird von der Bank nicht über Zinsänderungen in Kenntnis gesetzt."
    
    # Pipeline ausführen
    result = analyze_pair(s1, s2)
    
    print("\n" + "="*60)
    print("FERTIGES JSON FÜR DAS 8B LLM")
    print("="*60)
    print(json.dumps(result, ensure_ascii=False, indent=4))
    
    # Speichern
    with open("full_analysis.json", "w", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False, indent=4))
