#!/usr/bin/env python
import csv
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
import logging

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
from cg.models.evidence import SentenceEvidence

logging.basicConfig(level=logging.INFO)

@dataclass
class SampleResult:
    idx: int; sent1: str; sent2: str; gold_label: str; dataset_type: str; is_correct: bool; evidence: SentenceEvidence
    pipeline_correct: bool = False; llm_change_type: str | None = None; llm_explanation: str | None = None
    sent1_info: "SentenceInfo | None" = None; sent2_info: "SentenceInfo | None" = None  # For entity analysis

def is_pipeline_correct(gold, ct, ds):
    if not ct: return False
    ct = ct.lower()
    if ds == "xnli":
        if gold == "entailment": return ct in ("trivial", "paraphrase")
        if gold == "contradiction": return ct in ("modification", "contradiction")
        return ct in ("paraphrase", "modification")
    else:
        if gold in ("1", 1): return ct in ("trivial", "paraphrase")
        return ct in ("modification", "contradiction")

def analyze_sample(idx, s1_t, s2_t, gold, ds, collector, gram, entity_checker=None, deterministic=False):
    from cg.models import SentenceInfo, TokenInfo
    s1 = SentenceInfo(idx=0, text=s1_t, char_offset=(0, len(s1_t)))
    s2 = SentenceInfo(idx=0, text=s2_t, char_offset=(0, len(s2_t)))
    try:
        def to_tok(d): return TokenInfo(text=d["text"], original_text=d["text"], char_offset=(d["char_start"], d["char_end"]), global_idx=d["idx"], sentence_idx=0, in_sentence_idx=d["idx"], pos=d["pos"], dep=d["dep"], lemma=d["lemma"], head_idx=d["head_idx"])
        s1.tokens = [to_tok(t) for t in gram.annotate_tokens(s1_t)]
        s2.tokens = [to_tok(t) for t in gram.annotate_tokens(s2_t)]
    except: pass

    # Extract entities for position analysis
    if entity_checker:
        try:
            s1.entities = entity_checker.extract_entities(s1_t)
            s2.entities = entity_checker.extract_entities(s2_t)
        except Exception as e:
            logging.debug("Entity extraction failed: %s", e)

    evidence = collector.collect_evidence(s1, s2, 0.9)

    # Evaluation logic depends on mode
    if deterministic:
        # Deterministic mode: predict based on signals
        # Check for entity position signals (swap/replacement from EntityPositionChecker)
        has_entity_pos_signal = any(
            item.signal in ("entity_replacement", "entity_swap")
            for item in evidence.items
        )
        has_critical_signal = (
            evidence.has_entity_change or
            has_entity_pos_signal or
            evidence.has_quantity_change or
            (evidence.grammar and evidence.grammar.has_changes)
        )
        # PAWS-X: Gold=0 means different (should have signals), Gold=1 means paraphrase (no signals)
        # XNLI: contradiction/neutral should have signals, entailment should not
        if ds == "xnli":
            if gold == "entailment":
                is_c = not has_critical_signal
            else:  # contradiction or neutral
                is_c = has_critical_signal
        else:
            # PAWS-X
            if gold in ("1", 1):  # Paraphrase - should have NO signals
                is_c = not has_critical_signal
            else:  # Different - should have signals
                is_c = has_critical_signal
    else:
        # NLI mode
        nli_pred = evidence.nli_signal or "neutral"
        if ds == "xnli":
            is_c = (nli_pred == gold)
        else:
            # PAWS-X: 1 = Paraphrase, 0 = Different
            if gold in ("1", 1):
                is_c = (nli_pred == "entailment")
            else:
                is_c = (nli_pred in ("neutral", "contradiction"))

    return SampleResult(idx=idx, sent1=s1_t, sent2=s2_t, gold_label=str(gold), dataset_type=ds, is_correct=is_c, evidence=evidence, sent1_info=s1, sent2_info=s2)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["paws_x", "xnli", "both"], default="both")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument("--use-transformers", action="store_true", help="Use TransformersCritic instead of llama.cpp")
    parser.add_argument("--use-gliclass", action="store_true", help="Use GLiClass instead of mDeBERTa for NLI")
    parser.add_argument("--gliclass-mode", choices=["label_classification", "hypothesis_scoring"],
                        default="label_classification", help="GLiClass NLI interpretation mode")
    parser.add_argument("--deterministic", action="store_true", help="Only use deterministic checkers (Entity, Grammar, Quantity) - no NLI/embeddings")
    parser.add_argument("--llm-samples", type=int, default=None)
    parser.add_argument("--analyze-errors", action="store_true", help="Detailed error pattern analysis")
    parser.add_argument("--export-csv", type=str, default=None, help="Export results to CSV file")
    args = parser.parse_args()
    if args.llm_samples is None: args.llm_samples = args.limit


    from cg.analysis import (
        EntityChecker,
        EvidenceCollector,
        GrammarChecker,
        NLIChecker,
        QuantityChecker,
        SparseChecker,
    )
    from cg.analysis.entity_position_checker import EntityPositionChecker
    from cg.embeddings import DenseEncoder, ModelManager
    from cg.models import Settings
    #logging.basicConfig(level=logging.DEBUG)

    settings = Settings()
    m = ModelManager(settings)
    print(f"Phase 1: Loading NLP models on {m.device}...")
    gram = GrammarChecker(m)
    entity_checker = EntityChecker(m)
    entity_position_checker = EntityPositionChecker()
    quantity_checker = QuantityChecker()

    # Deterministic mode: only Entity, Grammar, Quantity - no NLI or embeddings
    if args.deterministic:
        print("DETERMINISTIC MODE: Only Entity, Grammar, Quantity checkers (no NLI/embeddings)")
        nli_checker = None
        sparse_checker = None
        dense_encoder = None
    else:
        # Choose NLI checker
        if args.use_gliclass:
            from cg.analysis.gliclass_checker import GLiClassChecker
            print(f"Using GLiClass (mode: {args.gliclass_mode})")
            nli_checker = GLiClassChecker(
                model_name="knowledgator/gliclass-modern-large-v2.0-init",
                mode=args.gliclass_mode,
                device=str(m.device),
            )
        else:
            print("Using mDeBERTa NLI")
            nli_checker = NLIChecker(m)
        sparse_checker = SparseChecker(m)
        dense_encoder = DenseEncoder(m)

    coll = EvidenceCollector(
        nli_checker=nli_checker,
        quantity_checker=quantity_checker,
        entity_checker=entity_checker,
        entity_position_checker=entity_position_checker,
        grammar_checker=gram,
        sparse_checker=sparse_checker,
        dense_encoder=dense_encoder,
    )

    data_raw = []
    if args.dataset in ("paws_x", "both"):
        with open(PROJECT_ROOT / "tests/fixtures/paws_x/de/test_2k.tsv", encoding="utf-8") as f:
            for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
                if i >= args.limit: break
                data_raw.append((r["sentence1"], r["sentence2"], r["label"], "paws_x"))
    if args.dataset in ("xnli", "both"):
        with open(PROJECT_ROOT / "tests/fixtures/xnli/xnli.test.tsv", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["language"] == "de":
                    data_raw.append((r["sentence1"], r["sentence2"], r["gold_label"], "xnli"))
                    if len([x for x in data_raw if x[3]=="xnli"]) >= args.limit: break

    results = []
    for i, (s1, s2, l, ds) in enumerate(data_raw):
        print(f"\rAnalyzing {i+1}/{len(data_raw)}...", end="", flush=True)
        results.append(analyze_sample(i, s1, s2, l, ds, coll, gram, entity_checker, deterministic=args.deterministic))

    if args.with_llm:
        print("\nPhase 2: Freeing VRAM for LLM...")
        
        # Delete all references to models
        del coll
        del gram
        del entity_checker
        del entity_position_checker
        del quantity_checker
        if nli_checker:
            del nli_checker
        if sparse_checker:
            del sparse_checker
        if dense_encoder:
            del dense_encoder
        
        # Unload from model manager
        m.unload_all()
        del m
        
        # Force garbage collection and VRAM release
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        print("VRAM freed.")

        # Choose critic implementation
        if args.use_transformers:
            from cg.verdict import TransformersCritic
            if TransformersCritic is None:
                print("ERROR: TransformersCritic not available. Install with: pip install -e '.[llm]'")
                return
            settings.llm.use_transformers = True
            print(f"Using TransformersCritic with model: {settings.llm.model_id}")
            critic_class = TransformersCritic
        else:
            from cg.verdict import LLMCritic
            print(f"Using LLMCritic (llama.cpp) with model: {settings.llm.model}")
            critic_class = LLMCritic

        with critic_class(settings) as critic:
            count = min(len(results), args.llm_samples)
            for i in range(count):
                r = results[i]
                print(f"\rLLM Verdict {i+1}/{count}...", end="", flush=True)
                try:
                    v = critic.evaluate(r.evidence)
                    r.llm_change_type, r.llm_explanation = v.change_type.value, v.explanation
                    r.pipeline_correct = is_pipeline_correct(r.gold_label, r.llm_change_type, r.dataset_type)
                except Exception as e:
                    r.llm_explanation = f"Error: {e}"
                    import traceback
                    traceback.print_exc()
        print("\nLLM Phase complete.")

    # Output depends on mode
    if args.deterministic:
        print("\n" + "="*80)
        print("DETERMINISTIC SIGNAL ANALYSIS")
        print("="*80)
        for r in results:
            status = "OK" if r.is_correct else "WRONG"

            # Collect signals
            signals = []
            if r.evidence.has_entity_change:
                signals.append("ENTITY")
            # Check for entity position signals (swap/replacement)
            entity_pos_signals = [item for item in r.evidence.items if item.signal in ("entity_replacement", "entity_swap")]
            if entity_pos_signals:
                signals.append("ENTITY_POS")
            if r.evidence.has_quantity_change:
                signals.append("QUANTITY")
            if r.evidence.grammar and r.evidence.grammar.has_changes:
                signals.append("GRAMMAR")

            signal_str = ", ".join(signals) if signals else "none"
            has_signal = bool(signals)

            # Expected: Gold=0/contradiction/neutral -> should have signals, Gold=1/entailment -> no signals
            if r.dataset_type == "paws_x":
                expected = "signals" if r.gold_label == "0" else "no signals"
            else:
                expected = "no signals" if r.gold_label == "entailment" else "signals"

            print(f"\n[{r.idx}] {r.dataset_type.upper()} | Gold={r.gold_label} | Signals: {signal_str} | {status}")

            # Show details
            if not r.is_correct or signals:
                print(f"  A: {r.sent1[:70]}...")
                print(f"  B: {r.sent2[:70]}...")

                # Show specific findings
                for item in r.evidence.items:
                    if item.source in ("entity", "quantity", "grammar"):
                        print(f"    -> [{item.source}] {item.signal}: {item.details}")

                if not r.is_correct:
                    print(f"  Expected: {expected}, Got: {'signals' if has_signal else 'no signals'}")
    else:
        for r in results:
            status = "OK" if r.pipeline_correct else "X"
            print(f"\n[{r.idx}] {r.dataset_type.upper()} | Gold: {r.gold_label} | LLM: {r.llm_change_type or 'N/A'} | {status}")

            # Show details for INCORRECT predictions
            if r.llm_change_type and not r.pipeline_correct:
                print("  WRONG! Expected: ", end="")
                if r.dataset_type == "paws_x":
                    if r.gold_label == "1":
                        print("trivial/paraphrase (Gold=1=Paraphrase)")
                    else:
                        print("modification/contradiction (Gold=0=Different)")
                else:  # xnli
                    print(f"{r.gold_label} mapping")
                print(f"  OLD: {r.sent1[:80]}...")
                print(f"  NEW: {r.sent2[:80]}...")
                print(f"  NLI: {r.evidence.nli_signal} ({r.evidence.nli_score:.2f})" if r.evidence.nli_score else "  NLI: N/A")
                print(f"  Reasoning: {r.llm_explanation[:150]}...")

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    for ds in ["paws_x", "xnli"]:
        subset = [r for r in results if r.dataset_type == ds]
        if subset:
            n = len(subset)
            n_c = sum(1 for r in subset if r.is_correct)

            if args.deterministic:
                # Breakdown by signal type
                with_entity = sum(1 for r in subset if r.evidence.has_entity_change)
                with_entity_pos = sum(1 for r in subset if any(
                    item.signal in ("entity_replacement", "entity_swap") for item in r.evidence.items
                ))
                with_quantity = sum(1 for r in subset if r.evidence.has_quantity_change)
                with_grammar = sum(1 for r in subset if r.evidence.grammar and r.evidence.grammar.has_changes)

                print(f"\n{ds.upper()}: Accuracy {n_c/n:.1%} ({n_c}/{n})")
                print(f"  Signals found: Entity={with_entity}, EntityPos={with_entity_pos}, Quantity={with_quantity}, Grammar={with_grammar}")

                # Breakdown by gold label
                for gold_val in (["0", "1"] if ds == "paws_x" else ["entailment", "neutral", "contradiction"]):
                    gold_subset = [r for r in subset if r.gold_label == gold_val]
                    if gold_subset:
                        gold_correct = sum(1 for r in gold_subset if r.is_correct)
                        print(f"    Gold={gold_val}: {gold_correct}/{len(gold_subset)} correct ({gold_correct/len(gold_subset):.1%})")
            else:
                l_subset = [r for r in subset if r.llm_change_type]
                p_c = sum(1 for r in l_subset if r.pipeline_correct)
                print(f"\n{ds.upper()}: NLI {n_c/n:.1%}" + (f" | Pipeline {p_c/len(l_subset):.1%}" if l_subset else ""))

    # Detailed error analysis
    if args.analyze_errors:
        print("\n" + "="*80)
        print("FEHLERANALYSE")
        print("="*80)

        total_errors = sum(1 for r in results if not r.is_correct)

        # Get dense scores from evidence
        def get_dense_score(r: SampleResult) -> float:
            if r.evidence.dense:
                return r.evidence.dense.cosine_similarity
            return 0.0

        # Categorize errors by pattern
        errors_high_dense_wrong_nli = []  # Dense > 0.9, NLI wrong
        errors_low_conf_nli = []          # NLI confidence < 0.8
        errors_conflicting = []           # High dense + contradiction

        for r in results:
            if r.is_correct:
                continue

            dense = get_dense_score(r)
            nli_conf = r.evidence.nli_score or 0.0
            nli_label = r.evidence.nli_signal or "unknown"

            # Check for grammar signals (subj/obj swap)
            grammar_swap = []
            if r.evidence.grammar and r.evidence.grammar.subj_obj_swaps:
                grammar_swap = r.evidence.grammar.subj_obj_swaps

            error_info = {
                "idx": r.idx,
                "ds": r.dataset_type,
                "gold": r.gold_label,
                "nli": nli_label,
                "nli_conf": nli_conf,
                "dense": dense,
                "grammar_swap": grammar_swap,
                "sent1": r.sent1[:60],
                "sent2": r.sent2[:60],
            }

            if dense > 0.90:
                errors_high_dense_wrong_nli.append(error_info)
            if nli_conf < 0.80:
                errors_low_conf_nli.append(error_info)
            if dense > 0.85 and nli_label == "contradiction":
                errors_conflicting.append(error_info)

        print(f"\n--- Muster 1: Hoher Dense Score (>0.90) aber NLI falsch ({len(errors_high_dense_wrong_nli)} Fälle) ---")
        print("Diese könnten mit Dense-Override gelöst werden:")
        for e in errors_high_dense_wrong_nli[:10]:
            swap_info = f" SWAP:{e['grammar_swap']}" if e['grammar_swap'] else ""
            print(f"  [{e['idx']}] Dense={e['dense']:.2f} NLI={e['nli']}({e['nli_conf']:.2f}) Gold={e['gold']}{swap_info}")
            print(f"       A: {e['sent1']}...")
            print(f"       B: {e['sent2']}...")

        print(f"\n--- Muster 2: Niedrige NLI-Konfidenz (<0.80) ({len(errors_low_conf_nli)} Fälle) ---")
        print("Diese könnten mit Konfidenz-Threshold gefiltert werden:")
        for e in errors_low_conf_nli[:10]:
            print(f"  [{e['idx']}] Dense={e['dense']:.2f} NLI={e['nli']}({e['nli_conf']:.2f}) Gold={e['gold']}")

        print(f"\n--- Muster 3: Konflikt Dense>0.85 + NLI=contradiction ({len(errors_conflicting)} Fälle) ---")
        print("Klassischer Signal-Konflikt:")
        for e in errors_conflicting[:10]:
            swap_info = f" SWAP:{e['grammar_swap']}" if e['grammar_swap'] else ""
            print(f"  [{e['idx']}] Dense={e['dense']:.2f} NLI={e['nli']}({e['nli_conf']:.2f}) Gold={e['gold']}{swap_info}")
            print(f"       A: {e['sent1']}...")
            print(f"       B: {e['sent2']}...")

        # Count errors with grammar swap detected
        errors_with_swap = [e for e in errors_high_dense_wrong_nli if e['grammar_swap']]
        print(f"\n--- Muster 4: Grammar Swap erkannt bei High-Dense-Fehlern ---")
        print(f"Fälle mit erkanntem Swap: {len(errors_with_swap)} von {len(errors_high_dense_wrong_nli)}")
        for e in errors_with_swap[:10]:
            print(f"  [{e['idx']}] {e['grammar_swap']}")
            print(f"       A: {e['sent1']}...")
            print(f"       B: {e['sent2']}...")

        # NEW: Entity Position Analysis
        print(f"\n--- Muster 5: Entity-Position-Analyse (Swaps & Replacements) ---")
        from cg.analysis.entity_position_checker import EntityPositionChecker
        pos_checker = EntityPositionChecker()

        errors_with_entity_pos = []
        for r in results:
            if r.is_correct:
                continue
            if not r.sent1_info or not r.sent2_info:
                continue
            if not r.sent1_info.entities or not r.sent2_info.entities:
                continue

            pos_findings = pos_checker.check(r.sent1_info, r.sent2_info)
            if pos_findings:
                errors_with_entity_pos.append({
                    "idx": r.idx,
                    "gold": r.gold_label,
                    "findings": [f.details for f in pos_findings],
                    "sent1": r.sent1[:60],
                    "sent2": r.sent2[:60],
                    "ents_old": [(e.text, e.ent_type) for e in r.sent1_info.entities],
                    "ents_new": [(e.text, e.ent_type) for e in r.sent2_info.entities],
                })

        print(f"Fälle mit Entity-Position-Signal: {len(errors_with_entity_pos)} von {total_errors} Fehlern")
        for e in errors_with_entity_pos[:15]:
            print(f"  [{e['idx']}] Gold={e['gold']}")
            print(f"       Entities ALT: {e['ents_old']}")
            print(f"       Entities NEU: {e['ents_new']}")
            for finding in e['findings']:
                print(f"       -> {finding}")
            print(f"       A: {e['sent1']}...")
            print(f"       B: {e['sent2']}...")

        # Overlap analysis
        overlap_1_2 = set(e['idx'] for e in errors_high_dense_wrong_nli) & set(e['idx'] for e in errors_low_conf_nli)
        overlap_1_3 = set(e['idx'] for e in errors_high_dense_wrong_nli) & set(e['idx'] for e in errors_conflicting)

        print(f"\n--- Überlappungen ---")
        print(f"Muster 1 ∩ Muster 2 (High Dense + Low Conf): {len(overlap_1_2)} Fälle")
        print(f"Muster 1 ∩ Muster 3 (High Dense + Contradiction): {len(overlap_1_3)} Fälle")

        # Potential fix estimation
        fixable_by_dense = len(errors_high_dense_wrong_nli)
        print(f"\n--- Potenzielle Verbesserung ---")
        print(f"Fehler gesamt: {total_errors}")
        print(f"Fixierbar durch Dense-Override (>0.90): {fixable_by_dense} ({fixable_by_dense/total_errors*100:.1f}% der Fehler)")

    # Export to CSV
    if args.export_csv:
        with open(args.export_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["idx", "dataset", "gold", "nli_signal", "nli_conf", "dense_score", "is_correct", "sent1", "sent2"])
            for r in results:
                dense = r.evidence.dense.cosine_similarity if r.evidence.dense else 0.0
                writer.writerow([
                    r.idx, r.dataset_type, r.gold_label,
                    r.evidence.nli_signal or "", r.evidence.nli_score or 0.0, dense,
                    r.is_correct, r.sent1, r.sent2
                ])
        print(f"\nExported to {args.export_csv}")

if __name__ == "__main__":
    main()
