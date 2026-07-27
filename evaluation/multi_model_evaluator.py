import json
from pathlib import Path
from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter

from ner_predictor import load_json, save_json, load_gliner_model, predict_ner_on_tokens

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def normalize_ner_entities(entities: Any) -> List[Tuple[int, int, str]]:
    if not isinstance(entities, list):
        return []

    normalized = []
    for entity in entities:
        if isinstance(entity, (list, tuple)) and len(entity) >= 3:
            start, end, label = entity[0], entity[1], entity[2]
            if isinstance(start, int) and isinstance(end, int) and isinstance(label, str):
                normalized.append((start, end, label))

    return normalized


def count_ground_truth_entities(ground_truth: List[Dict]) -> int:
    total = 0
    for entry in ground_truth:
        total += len(normalize_ner_entities(entry.get("ner", [])))
    return total


def count_ground_truth_entities_by_label(ground_truth: List[Dict]) -> Dict[str, int]:
    counter = Counter()
    for entry in ground_truth:
        for _, _, label in normalize_ner_entities(entry.get("ner", [])):
            counter[label.upper()] += 1

    return dict(counter)


def evaluate_predictions(predictions: List[Dict], ground_truth: List[Dict]) -> Dict[str, float]:
    tp, fp, fn = 0, 0, 0

    for pred_entry, gt_entry in zip(predictions, ground_truth):
        pred_entities = set(normalize_ner_entities(pred_entry.get("ner", [])))
        gt_entities = set(normalize_ner_entities(gt_entry.get("ner", [])))

        tp += len(pred_entities & gt_entities)
        fp += len(pred_entities - gt_entities)
        fn += len(gt_entities - pred_entities)

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if precision + recall > 0 else 0

    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_predictions_per_label(predictions: List[Dict], ground_truth: List[Dict]) -> Dict[str, Dict[str, float]]:
    counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for pred_entry, gt_entry in zip(predictions, ground_truth):
        pred_entities = normalize_ner_entities(pred_entry.get("ner", []))
        gt_entities = normalize_ner_entities(gt_entry.get("ner", []))

        pred_by_label = defaultdict(set)
        gt_by_label = defaultdict(set)

        for e in pred_entities:
            pred_by_label[e[2].upper()].add((e[0], e[1]))
        for e in gt_entities:
            gt_by_label[e[2].upper()].add((e[0], e[1]))

        all_labels = set(pred_by_label.keys()) | set(gt_by_label.keys())

        for label in all_labels:
            pred_set = pred_by_label.get(label, set())
            gt_set = gt_by_label.get(label, set())

            counts[label]["tp"] += len(pred_set & gt_set)
            counts[label]["fp"] += len(pred_set - gt_set)
            counts[label]["fn"] += len(gt_set - pred_set)

    metrics_per_label = {}
    for label, c in counts.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0
        f1 = (2 * precision * recall) / (precision + recall) if precision + recall > 0 else 0
        metrics_per_label[label] = {"precision": precision, "recall": recall, "f1": f1}

    return metrics_per_label


def collect_ner_errors(predictions: List[Dict], ground_truth: List[Dict]) -> List[Dict]:
    errors = []

    for idx, (pred_entry, gt_entry) in enumerate(zip(predictions, ground_truth)):
        tokens = pred_entry.get("tokenized_text", [])

        pred_set = set((e[0], e[1], e[2].upper()) for e in normalize_ner_entities(pred_entry.get("ner", [])))
        gt_set = set((e[0], e[1], e[2].upper()) for e in normalize_ner_entities(gt_entry.get("ner", [])))

        fp = list(pred_set - gt_set)
        fn = list(gt_set - pred_set)

        if fp or fn:
            errors.append({
                "index": idx,
                "text": " ".join(tokens),
                "false_positives": fp,
                "false_negatives": fn,
                "predicted": list(pred_set),
                "ground_truth": list(gt_set)
            })

    return errors


def run_model_predictions(input_path: str, output_path: str, model_path: str, device_id: int = 0, threshold: float = 0.7):
    tokens_list = load_json(input_path)
    model = load_gliner_model(model_path, device_id)
    results = predict_ner_on_tokens(tokens_list, model, threshold=threshold)
    save_json(results, output_path)
    return results


def main():
    gt_file = Path("/media/ugiat/dd2/projects/guillecade/NER/train/GLiNER/eval_4.json")
    output_dir = Path("predictions")
    output_dir.mkdir(exist_ok=True)

    model_paths = [
        "/media/ugiat/dd2/projects/guillecade/NER/train/GLiNER/models_5/checkpoint-1123",
        "/media/ugiat/dd2/projects/guillecade/NER/models/trained_model_v3",
    ]

    ground_truth = load_json(gt_file)
    total_gt_entities = count_ground_truth_entities(ground_truth)
    gt_entities_by_label = count_ground_truth_entities_by_label(ground_truth)
    print(f"Loaded ground truth: {len(ground_truth)} samples, {total_gt_entities} total entities")
    print("Ground truth entities by label:", dict(sorted(gt_entities_by_label.items(), key=lambda x: x[1], reverse=True)))
    metrics_rows = []

    for model_path in model_paths:
        model_name = Path(model_path).name
        output_file = output_dir / f"{model_name}_predictions.json"

        print(f"\nRunning predictions for model: {model_name} (threshold=0.7)")
        predictions = run_model_predictions(str(gt_file), str(output_file), model_path)

        metrics = evaluate_predictions_per_label(predictions, ground_truth)

        for label, m in metrics.items():
            metrics_rows.append({
                "model": model_name,
                "label": label,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"]
            })

        errors = collect_ner_errors(predictions, ground_truth)
        error_file = output_dir / f"{model_name}_errors.json"
        with open(error_file, "w", encoding="utf-8") as f:
            json.dump(errors, f, ensure_ascii=False, indent=2)

        fp_counter = Counter()
        fn_counter = Counter()
        for e in errors:
            for fp in e["false_positives"]:
                fp_counter[fp[2]] += 1
            for fn in e["false_negatives"]:
                fn_counter[fn[2]] += 1

        print(f"Saved {len(errors)} error cases to {error_file}")
        print("False Positives by label:", dict(fp_counter))
        print("False Negatives by label:", dict(fn_counter))

    df_metrics = pd.DataFrame(metrics_rows)

    heatmap_precision = df_metrics.pivot(index="label", columns="model", values="precision")
    heatmap_recall = df_metrics.pivot(index="label", columns="model", values="recall")
    heatmap_f1 = df_metrics.pivot(index="label", columns="model", values="f1")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    sns.heatmap(heatmap_precision, annot=True, fmt=".3f", cmap="Blues", ax=axes[0])
    axes[0].set_title("Precision")

    sns.heatmap(heatmap_recall, annot=True, fmt=".3f", cmap="Oranges", ax=axes[1])
    axes[1].set_title("Recall")

    sns.heatmap(heatmap_f1, annot=True, fmt=".3f", cmap="Greens", ax=axes[2])
    axes[2].set_title("F1 Score")

    plt.tight_layout()
    plt.savefig("metrics_comparison_sintetic.png")


if __name__ == "__main__":
    main()
