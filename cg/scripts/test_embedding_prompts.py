#!/usr/bin/env python
"""
Test different Jina v3 tasks and custom prompts for better vector separation.

Goal: Find a configuration where Gold=0 (non-paraphrase) pairs have lower
dense scores than Gold=1 (paraphrase) pairs.

Current problem: text-matching gives everything >0.90, no discrimination.
"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))


def load_paws_x(limit: int = 50) -> list[tuple[str, str, str]]:
    """Load PAWS-X test samples."""
    data = []
    with open(PROJECT_ROOT / "tests/fixtures/paws_x/de/test_2k.tsv", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
            if i >= limit:
                break
            data.append((r["sentence1"], r["sentence2"], r["label"]))
    return data


def encode_pair_with_task(
    model, tokenizer, device, sent1: str, sent2: str, task: str
) -> float:
    """Encode a sentence pair with a specific task and return cosine similarity."""
    # Jina v3 style task prefix
    text1 = f"<|{task}|>{sent1}"
    text2 = f"<|{task}|>{sent2}"

    inputs1 = tokenizer(text1, return_tensors="pt", truncation=True, max_length=512)
    inputs2 = tokenizer(text2, return_tensors="pt", truncation=True, max_length=512)

    inputs1 = {k: v.to(device) for k, v in inputs1.items()}
    inputs2 = {k: v.to(device) for k, v in inputs2.items()}

    with torch.no_grad():
        out1 = model(**inputs1)
        out2 = model(**inputs2)

        # Mean pooling
        vec1 = out1.last_hidden_state.mean(dim=1)[0].float().cpu().numpy()
        vec2 = out2.last_hidden_state.mean(dim=1)[0].float().cpu().numpy()

    # L2 normalize
    vec1 = vec1 / np.linalg.norm(vec1)
    vec2 = vec2 / np.linalg.norm(vec2)

    return float(np.dot(vec1, vec2))


def encode_pair_with_prompt(
    model, tokenizer, device, sent1: str, sent2: str, prompt: str, task: str = "text-matching"
) -> float:
    """Encode a sentence pair with a custom prompt prefix."""
    # Custom prompt before the sentence, then Jina task
    text1 = f"<|{task}|>{prompt}{sent1}"
    text2 = f"<|{task}|>{prompt}{sent2}"

    inputs1 = tokenizer(text1, return_tensors="pt", truncation=True, max_length=512)
    inputs2 = tokenizer(text2, return_tensors="pt", truncation=True, max_length=512)

    inputs1 = {k: v.to(device) for k, v in inputs1.items()}
    inputs2 = {k: v.to(device) for k, v in inputs2.items()}

    with torch.no_grad():
        out1 = model(**inputs1)
        out2 = model(**inputs2)

        vec1 = out1.last_hidden_state.mean(dim=1)[0].float().cpu().numpy()
        vec2 = out2.last_hidden_state.mean(dim=1)[0].float().cpu().numpy()

    vec1 = vec1 / np.linalg.norm(vec1)
    vec2 = vec2 / np.linalg.norm(vec2)

    return float(np.dot(vec1, vec2))


def evaluate_config(
    scores_by_label: dict[str, list[float]], config_name: str
) -> dict:
    """Evaluate how well a config separates Gold=0 from Gold=1."""
    scores_0 = scores_by_label.get("0", [])
    scores_1 = scores_by_label.get("1", [])

    if not scores_0 or not scores_1:
        return {"config": config_name, "error": "Missing labels"}

    mean_0 = np.mean(scores_0)
    mean_1 = np.mean(scores_1)
    std_0 = np.std(scores_0)
    std_1 = np.std(scores_1)

    # Separation: How much lower is Gold=0 than Gold=1?
    separation = mean_1 - mean_0

    # Overlap: How many Gold=0 have score > min(Gold=1)?
    min_1 = np.min(scores_1)
    overlap_count = sum(1 for s in scores_0 if s > min_1)
    overlap_pct = overlap_count / len(scores_0) * 100

    # Threshold accuracy: If we use mean as threshold, how accurate?
    threshold = (mean_0 + mean_1) / 2
    correct_0 = sum(1 for s in scores_0 if s < threshold)
    correct_1 = sum(1 for s in scores_1 if s >= threshold)
    accuracy = (correct_0 + correct_1) / (len(scores_0) + len(scores_1)) * 100

    return {
        "config": config_name,
        "mean_gold0": mean_0,
        "mean_gold1": mean_1,
        "std_gold0": std_0,
        "std_gold1": std_1,
        "separation": separation,
        "overlap_pct": overlap_pct,
        "threshold_acc": accuracy,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50, help="Number of PAWS-X samples")
    parser.add_argument("--tasks-only", action="store_true", help="Only test Jina tasks, no prompts")
    parser.add_argument("--prompts-only", action="store_true", help="Only test prompts, no tasks")
    args = parser.parse_args()

    print("Loading Jina v3 model...")
    from transformers import AutoModel, AutoTokenizer

    model_name = "jinaai/jina-embeddings-v3"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    print(f"Device: {device}")
    print(f"Loading PAWS-X samples (limit={args.limit})...")
    data = load_paws_x(args.limit)
    print(f"Loaded {len(data)} samples")

    # Configurations to test
    configs = []

    if not args.prompts_only:
        # Jina v3 built-in tasks
        configs.extend([
            ("task", "text-matching", ""),
            ("task", "retrieval.passage", ""),
            ("task", "retrieval.query", ""),
            ("task", "separation", ""),
            ("task", "classification", ""),
        ])

    if not args.tasks_only:
        # Custom prompts (with text-matching task)
        configs.extend([
            ("prompt", "text-matching", ""),  # Baseline
            ("prompt", "text-matching", "Vergleiche die Bedeutung: "),
            ("prompt", "text-matching", "Achte auf Named Entities und Fakten: "),
            ("prompt", "text-matching", "Prüfe ob die Aussagen identisch sind: "),
            ("prompt", "text-matching", "Fokus auf Personen, Orte und Zahlen: "),
            ("prompt", "text-matching", "Semantic similarity check: "),
            ("prompt", "text-matching", "Detect entity swaps: "),
        ])

    results = []

    for config_type, task, prompt in configs:
        config_name = f"{task}" if not prompt else f"{task} + '{prompt[:30]}...'"
        print(f"\nTesting: {config_name}")

        scores_by_label: dict[str, list[float]] = {"0": [], "1": []}

        for i, (sent1, sent2, label) in enumerate(data):
            print(f"\r  Processing {i+1}/{len(data)}...", end="", flush=True)

            if config_type == "task":
                score = encode_pair_with_task(model, tokenizer, device, sent1, sent2, task)
            else:
                score = encode_pair_with_prompt(model, tokenizer, device, sent1, sent2, prompt, task)

            scores_by_label[label].append(score)

        print()  # Newline

        result = evaluate_config(scores_by_label, config_name)
        results.append(result)

        if "error" not in result:
            print(f"  Gold=0 (non-para): {result['mean_gold0']:.3f} ± {result['std_gold0']:.3f}")
            print(f"  Gold=1 (para):     {result['mean_gold1']:.3f} ± {result['std_gold1']:.3f}")
            print(f"  Separation:        {result['separation']:.3f}")
            print(f"  Overlap:           {result['overlap_pct']:.1f}%")
            print(f"  Threshold Acc:     {result['threshold_acc']:.1f}%")

    # Summary
    print("\n" + "=" * 80)
    print("ZUSAMMENFASSUNG - Sortiert nach Separation (höher = besser)")
    print("=" * 80)
    print(f"{'Config':<50} {'Sep':>8} {'Overlap':>8} {'Acc':>8}")
    print("-" * 80)

    results_sorted = sorted(results, key=lambda x: x.get("separation", -999), reverse=True)
    for r in results_sorted:
        if "error" in r:
            print(f"{r['config']:<50} ERROR")
        else:
            print(f"{r['config']:<50} {r['separation']:>8.3f} {r['overlap_pct']:>7.1f}% {r['threshold_acc']:>7.1f}%")

    print("\n" + "=" * 80)
    print("INTERPRETATION:")
    print("  - Separation: Differenz mean(Gold=1) - mean(Gold=0), höher = besser")
    print("  - Overlap: % der Gold=0 mit Score > min(Gold=1), niedriger = besser")
    print("  - Acc: Klassifikationsgenauigkeit mit optimalem Threshold")
    print("=" * 80)


if __name__ == "__main__":
    main()
