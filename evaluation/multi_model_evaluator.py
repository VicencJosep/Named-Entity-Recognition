#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MPLCONFIGDIR = PROJECT_ROOT / ".cache" / "matplotlib"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

try:
    from evaluation.ner_predictor import load_gliner_model, load_json, predict_ner_on_tokens, save_json
except ImportError:
    from ner_predictor import load_gliner_model, load_json, predict_ner_on_tokens, save_json


DEFAULT_LABELS = ["Person", "Facility", "Organization", "Location", "Product", "Event", "Date"]
DEFAULT_MODELS = [
    "models/train_after_eval_3",
    "models/trained_model_v3",
    "models/rtve_sauerkraut_gliner",
    "models/rtve_urchade_multi_v21",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GLiNER checkpoints on token-level NER.")
    parser.add_argument(
        "--ground-truth",
        default="evaluation/ground_truths/eval_4.json",
        help="Ground-truth JSON in GLiNER token format.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Model paths or Hugging Face model ids to evaluate.",
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8],
        help="Prediction thresholds to sweep.",
    )
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--output-dir", default="predictions")
    return parser.parse_args()


def resolve_path_or_id(path_or_id: str) -> str:
    path = Path(path_or_id).expanduser()
    if path.is_absolute():
        return str(path)
    candidate = PROJECT_ROOT / path
    if candidate.exists():
        return str(candidate)
    if path.exists():
        return str(path)
    return path_or_id


def resolve_output_path(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def normalize_ner_entities(entities: Any) -> list[tuple[int, int, str]]:
    if not isinstance(entities, list):
        return []

    normalized = []
    for entity in entities:
        if isinstance(entity, (list, tuple)) and len(entity) >= 3:
            start, end, label = entity[0], entity[1], entity[2]
            if isinstance(start, int) and isinstance(end, int) and isinstance(label, str):
                normalized.append((start, end, label.upper()))

    return normalized


def count_ground_truth_entities_by_label(ground_truth: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter()
    for entry in ground_truth:
        for _, _, label in normalize_ner_entities(entry.get("ner", [])):
            counter[label] += 1
    return dict(counter)


def evaluate_predictions(predictions: list[dict[str, Any]], ground_truth: list[dict[str, Any]]) -> dict[str, float]:
    tp, fp, fn = 0, 0, 0

    for pred_entry, gt_entry in zip(predictions, ground_truth):
        pred_entities = set(normalize_ner_entities(pred_entry.get("ner", [])))
        gt_entities = set(normalize_ner_entities(gt_entry.get("ner", [])))

        tp += len(pred_entities & gt_entities)
        fp += len(pred_entities - gt_entities)
        fn += len(gt_entities - pred_entities)

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def evaluate_predictions_per_label(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for pred_entry, gt_entry in zip(predictions, ground_truth):
        pred_entities = normalize_ner_entities(pred_entry.get("ner", []))
        gt_entities = normalize_ner_entities(gt_entry.get("ner", []))

        pred_by_label = defaultdict(set)
        gt_by_label = defaultdict(set)

        for start, end, label in pred_entities:
            pred_by_label[label].add((start, end))
        for start, end, label in gt_entities:
            gt_by_label[label].add((start, end))

        for label in set(pred_by_label) | set(gt_by_label):
            pred_set = pred_by_label.get(label, set())
            gt_set = gt_by_label.get(label, set())
            counts[label]["tp"] += len(pred_set & gt_set)
            counts[label]["fp"] += len(pred_set - gt_set)
            counts[label]["fn"] += len(gt_set - pred_set)

    metrics_per_label = {}
    for label, c in counts.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if precision + recall > 0 else 0.0
        metrics_per_label[label] = {"precision": precision, "recall": recall, "f1": f1}

    return metrics_per_label


def collect_ner_errors(predictions: list[dict[str, Any]], ground_truth: list[dict[str, Any]]) -> list[dict[str, Any]]:
    errors = []

    for idx, (pred_entry, gt_entry) in enumerate(zip(predictions, ground_truth)):
        tokens = pred_entry.get("tokenized_text", [])
        pred_set = set(normalize_ner_entities(pred_entry.get("ner", [])))
        gt_set = set(normalize_ner_entities(gt_entry.get("ner", [])))

        fp = sorted(pred_set - gt_set)
        fn = sorted(gt_set - pred_set)
        if fp or fn:
            errors.append(
                {
                    "index": idx,
                    "text": " ".join(tokens),
                    "false_positives": fp,
                    "false_negatives": fn,
                    "predicted": sorted(pred_set),
                    "ground_truth": sorted(gt_set),
                }
            )

    return errors


def safe_model_name(model_path: str) -> str:
    return model_path.rstrip("/").replace("/", "__")


def save_rows_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    if not rows:
        return
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_best_f1(per_label_rows: list[dict[str, Any]], output_path: Path) -> None:
    if not per_label_rows:
        return

    df = pd.DataFrame(per_label_rows)
    heatmap_f1 = df.pivot(index="label", columns="model", values="f1")
    plt.figure(figsize=(12, 6))
    sns.heatmap(heatmap_f1, annot=True, fmt=".3f", cmap="Greens")
    plt.title("Best-threshold F1 by label")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    args = parse_args()
    output_dir = resolve_output_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ground_truth_path = Path(resolve_path_or_id(args.ground_truth))
    ground_truth = load_json(ground_truth_path)
    print(f"Loaded ground truth: {ground_truth_path} samples={len(ground_truth)}")
    print("Ground truth labels:", count_ground_truth_entities_by_label(ground_truth))

    summary_rows: list[dict[str, Any]] = []
    best_per_label_rows: list[dict[str, Any]] = []

    for raw_model_path in args.models:
        model_path = resolve_path_or_id(raw_model_path)
        if not (Path(model_path).exists() or "/" in raw_model_path):
            print(f"Skipping missing model: {raw_model_path}")
            continue

        model_name = safe_model_name(raw_model_path)
        print(f"\n==> Evaluating {raw_model_path}")
        model = load_gliner_model(model_path, args.device_id)

        best = None
        best_predictions = None
        for threshold in args.thresholds:
            predictions = predict_ner_on_tokens(
                ground_truth,
                model,
                labels=DEFAULT_LABELS,
                threshold=threshold,
            )
            metrics = evaluate_predictions(predictions, ground_truth)
            row = {"model": model_name, "threshold": threshold, **metrics}
            summary_rows.append(row)
            print(
                f"threshold={threshold:.2f} "
                f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f}"
            )

            if best is None or metrics["f1"] > best["f1"]:
                best = row
                best_predictions = predictions

        if best is None or best_predictions is None:
            continue

        prediction_file = output_dir / f"{model_name}_best_predictions.json"
        error_file = output_dir / f"{model_name}_best_errors.json"
        save_json(best_predictions, prediction_file)
        save_json(collect_ner_errors(best_predictions, ground_truth), error_file)

        for label, metrics in evaluate_predictions_per_label(best_predictions, ground_truth).items():
            best_per_label_rows.append({"model": model_name, "label": label, **metrics})

        print(
            f"Best {model_name}: threshold={best['threshold']:.2f} "
            f"F1={best['f1']:.4f}. Saved {prediction_file.name} and {error_file.name}"
        )

    save_rows_csv(summary_rows, output_dir / "threshold_summary.csv")
    save_rows_csv(best_per_label_rows, output_dir / "best_per_label_metrics.csv")
    plot_best_f1(best_per_label_rows, output_dir / "best_f1_by_label.png")
    print(f"\nSaved metrics to {output_dir}")


if __name__ == "__main__":
    main()
