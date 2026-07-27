#!/usr/bin/env python3
"""Train GLiNER for RTVE-style multilingual NER."""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import logging
import os
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from packaging.version import Version
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger("rtve_gliner_train")


@dataclass(frozen=True)
class DatasetStats:
    samples: int
    entities: int
    empty_samples: int
    max_tokens: int
    labels: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune GLiNER for RTVE NER.")
    parser.add_argument(
        "--config",
        default="configs/gliner_rtve_sauerkraut.yaml",
        help="Path to a YAML config file.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Optional checkpoint directory to resume optimizer/scheduler state.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and data without starting training.",
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = resolve_path(path)
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    config["_config_path"] = str(config_path)
    return config


def resolve_path(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved


def setup_logging(cfg: dict[str, Any]) -> None:
    log_cfg = cfg.get("logging", {})
    log_dir = resolve_path(log_cfg.get("dir", "logs")) or PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    run_name = cfg.get("run_name") or datetime.now().strftime("rtve_gliner_%Y%m%d_%H%M%S")
    log_file = log_dir / f"{run_name}.log"

    logging.basicConfig(
        level=getattr(logging, str(log_cfg.get("level", "INFO")).upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    LOGGER.info("Logging to %s", log_file)


def configure_runtime(cfg: dict[str, Any]) -> torch.device:
    runtime_cfg = cfg.get("runtime", {})
    os.environ["TOKENIZERS_PARALLELISM"] = str(
        runtime_cfg.get("tokenizers_parallelism", False)
    ).lower()

    cuda_visible_devices = runtime_cfg.get("cuda_visible_devices")
    if cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if runtime_cfg.get("deterministic", False):
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False

    if runtime_cfg.get("allow_tf32", True) and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    LOGGER.info("Using device: %s", device)
    return device


def load_json_dataset(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list.")
    return data


def canonical_label_map(labels: list[str]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for label in labels:
        aliases[label] = label
        aliases[label.lower()] = label
        aliases[label.upper()] = label
        aliases[label.replace(" ", "_").lower()] = label
        aliases[label.replace("_", " ").lower()] = label
    return aliases


def normalize_and_validate_dataset(
    data: list[dict[str, Any]],
    labels: list[str],
    source: str,
    add_label_metadata: bool = True,
) -> tuple[list[dict[str, Any]], DatasetStats]:
    aliases = canonical_label_map(labels)
    label_counts = {label: 0 for label in labels}
    normalized: list[dict[str, Any]] = []
    total_entities = 0
    empty_samples = 0
    max_tokens = 0

    for sample_idx, raw_example in enumerate(data):
        if not isinstance(raw_example, dict):
            raise ValueError(f"{source}[{sample_idx}] is not an object.")

        tokens = raw_example.get("tokenized_text")
        if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
            raise ValueError(f"{source}[{sample_idx}].tokenized_text must be a list[str].")

        entities = raw_example.get("ner", [])
        if not isinstance(entities, list):
            raise ValueError(f"{source}[{sample_idx}].ner must be a list.")

        example = copy.deepcopy(raw_example)
        example["tokenized_text"] = tokens
        clean_entities: list[list[Any]] = []

        for entity_idx, entity in enumerate(entities):
            if not isinstance(entity, (list, tuple)) or len(entity) < 3:
                raise ValueError(f"{source}[{sample_idx}].ner[{entity_idx}] is malformed.")

            start, end, label = entity[0], entity[1], str(entity[2])
            if not isinstance(start, int) or not isinstance(end, int):
                raise ValueError(f"{source}[{sample_idx}].ner[{entity_idx}] indexes must be ints.")
            if start < 0 or end < start or end >= len(tokens):
                raise ValueError(
                    f"{source}[{sample_idx}].ner[{entity_idx}] span [{start}, {end}] "
                    f"is outside tokenized_text length {len(tokens)}."
                )

            canonical = aliases.get(label) or aliases.get(label.lower())
            if canonical is None:
                raise ValueError(
                    f"{source}[{sample_idx}].ner[{entity_idx}] unknown label {label!r}. "
                    f"Allowed labels: {labels}"
                )

            clean_entities.append([start, end, canonical])
            label_counts[canonical] += 1

        positives = sorted({entity[2] for entity in clean_entities})
        negatives = [label for label in labels if label not in positives]
        if add_label_metadata:
            example["ner_labels"] = positives
            example["ner_negatives"] = negatives
        example["ner"] = clean_entities

        normalized.append(example)
        total_entities += len(clean_entities)
        empty_samples += int(len(clean_entities) == 0)
        max_tokens = max(max_tokens, len(tokens))

    stats = DatasetStats(
        samples=len(normalized),
        entities=total_entities,
        empty_samples=empty_samples,
        max_tokens=max_tokens,
        labels=label_counts,
    )
    return normalized, stats


def log_dataset_stats(name: str, stats: DatasetStats) -> None:
    LOGGER.info(
        "%s: samples=%s entities=%s empty=%s max_tokens=%s labels=%s",
        name,
        stats.samples,
        stats.entities,
        stats.empty_samples,
        stats.max_tokens,
        stats.labels,
    )


def split_train_eval(
    data: list[dict[str, Any]],
    validation_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1.")

    train_data, eval_data = train_test_split(
        data,
        test_size=validation_ratio,
        random_state=seed,
        shuffle=True,
    )
    return list(train_data), list(eval_data)


def load_train_eval_data(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data_cfg = cfg["data"]
    labels = cfg["labels"]
    add_label_metadata = bool(data_cfg.get("add_label_metadata", True))

    train_path = resolve_path(data_cfg["train_path"])
    if train_path is None:
        raise ValueError("data.train_path is required.")
    all_train = load_json_dataset(train_path)
    all_train, train_stats = normalize_and_validate_dataset(
        all_train,
        labels,
        str(train_path),
        add_label_metadata=add_label_metadata,
    )
    log_dataset_stats("train_source", train_stats)

    validation_path = resolve_path(data_cfg.get("validation_path"))
    if validation_path:
        eval_data = load_json_dataset(validation_path)
        eval_data, eval_stats = normalize_and_validate_dataset(
            eval_data,
            labels,
            str(validation_path),
            add_label_metadata=add_label_metadata,
        )
        train_data = all_train
        log_dataset_stats("validation", eval_stats)
    else:
        train_data, eval_data = split_train_eval(
            all_train,
            validation_ratio=float(data_cfg.get("validation_ratio", 0.08)),
            seed=int(cfg.get("seed", 42)),
        )
        LOGGER.info(
            "Created deterministic split: train=%s validation=%s",
            len(train_data),
            len(eval_data),
        )

    return train_data, eval_data


def detect_precision_flags(cfg: dict[str, Any]) -> tuple[bool, bool]:
    precision = str(cfg.get("training", {}).get("mixed_precision", "auto")).lower()
    if precision == "bf16":
        return True, False
    if precision == "fp16":
        return False, True
    if precision in {"none", "fp32", "false"}:
        return False, False
    if precision != "auto":
        raise ValueError("training.mixed_precision must be auto, bf16, fp16, or none.")

    if not torch.cuda.is_available():
        return False, False
    if torch.cuda.is_bf16_supported():
        return True, False
    return False, True


def accelerate_supports_data_seed() -> bool:
    try:
        accelerate_version = Version(importlib.metadata.version("accelerate"))
    except importlib.metadata.PackageNotFoundError:
        return False
    return accelerate_version >= Version("1.1.0")


def build_training_args(cfg: dict[str, Any]) -> Any:
    try:
        from gliner.training import TrainingArguments
    except ImportError as exc:
        raise ImportError(
            "GLiNER is not installed. Install training dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        ) from exc

    train_cfg = cfg["training"]
    output_dir = resolve_path(cfg.get("output_dir", "models/rtve_gliner"))
    logging_dir = resolve_path(cfg.get("logging", {}).get("tensorboard_dir", "logs/tensorboard"))
    if output_dir is None or logging_dir is None:
        raise ValueError("output_dir and logging.tensorboard_dir are required.")

    bf16, fp16 = detect_precision_flags(cfg)
    LOGGER.info("Mixed precision flags: bf16=%s fp16=%s", bf16, fp16)

    training_kwargs = {
        "output_dir": str(output_dir),
        "overwrite_output_dir": bool(train_cfg.get("overwrite_output_dir", False)),
        "max_steps": int(train_cfg.get("max_steps", -1)),
        "num_train_epochs": float(train_cfg.get("num_train_epochs", 6)),
        "learning_rate": float(train_cfg.get("learning_rate", 8e-6)),
        "others_lr": float(train_cfg.get("others_lr", 5e-5)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
        "others_weight_decay": float(train_cfg.get("others_weight_decay", 0.01)),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.08)),
        "per_device_train_batch_size": int(train_cfg.get("per_device_train_batch_size", 8)),
        "per_device_eval_batch_size": int(train_cfg.get("per_device_eval_batch_size", 8)),
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 4)),
        "max_grad_norm": float(train_cfg.get("max_grad_norm", 1.0)),
        "optim": str(train_cfg.get("optim", "adamw_torch")),
        "bf16": bf16,
        "fp16": fp16,
        "tf32": bool(train_cfg.get("tf32", True)),
        "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", False)),
        "focal_loss_alpha": float(train_cfg.get("focal_loss_alpha", 0.75)),
        "focal_loss_gamma": float(train_cfg.get("focal_loss_gamma", 2.0)),
        "focal_loss_prob_margin": float(train_cfg.get("focal_loss_prob_margin", 0.0)),
        "label_smoothing": float(train_cfg.get("label_smoothing", 0.02)),
        "loss_reduction": str(train_cfg.get("loss_reduction", "sum")),
        "negatives": float(train_cfg.get("negatives", 1.0)),
        "masking": str(train_cfg.get("masking", "global")),
        "eval_strategy": str(train_cfg.get("eval_strategy", "steps")),
        "eval_steps": int(train_cfg.get("eval_steps", 250)),
        "save_strategy": str(train_cfg.get("save_strategy", "steps")),
        "save_steps": int(train_cfg.get("save_steps", 250)),
        "save_total_limit": int(train_cfg.get("save_total_limit", 5)),
        "load_best_model_at_end": bool(train_cfg.get("load_best_model_at_end", True)),
        "metric_for_best_model": str(train_cfg.get("metric_for_best_model", "eval_loss")),
        "greater_is_better": bool(train_cfg.get("greater_is_better", False)),
        "logging_strategy": str(train_cfg.get("logging_strategy", "steps")),
        "logging_steps": int(train_cfg.get("logging_steps", 25)),
        "logging_first_step": True,
        "logging_dir": str(logging_dir),
        "report_to": train_cfg.get("report_to", ["tensorboard"]),
        "dataloader_num_workers": int(train_cfg.get("dataloader_num_workers", 2)),
        "dataloader_pin_memory": bool(train_cfg.get("dataloader_pin_memory", True)),
        "seed": int(cfg.get("seed", 42)),
        "use_cpu": bool(train_cfg.get("use_cpu", False)),
        "run_name": str(cfg.get("run_name", output_dir.name)),
        "remove_unused_columns": False,
    }

    if accelerate_supports_data_seed():
        training_kwargs["data_seed"] = int(cfg.get("data_seed", cfg.get("seed", 42)))
    else:
        LOGGER.warning(
            "Installed accelerate is < 1.1.0; omitting data_seed. "
            "Upgrade with `python -m pip install -U 'accelerate>=1.1.0'` for full reproducibility."
        )

    return TrainingArguments(**training_kwargs)


def load_model(cfg: dict[str, Any], device: torch.device) -> Any:
    try:
        from gliner import GLiNER
    except ImportError as exc:
        raise ImportError(
            "GLiNER is not installed. Install training dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        ) from exc

    model_cfg = cfg["model"]
    model_name_or_path = model_cfg["name_or_path"]
    cache_dir = resolve_path(model_cfg.get("cache_dir"))

    LOGGER.info("Loading GLiNER model from %s", model_name_or_path)
    kwargs: dict[str, Any] = {}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        kwargs["cache_dir"] = str(cache_dir)

    model = GLiNER.from_pretrained(model_name_or_path, **kwargs)
    model.to(device)
    return model


def build_trainer(
    model: Any,
    args: Any,
    train_dataset: list[dict[str, Any]],
    eval_dataset: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> Any:
    from gliner.data_processing.collator import DataCollator
    from gliner.training import Trainer

    if getattr(args, "gradient_checkpointing", False) and not hasattr(
        model,
        "gradient_checkpointing_enable",
    ):
        raise ValueError(
            "gradient_checkpointing is enabled, but this GLiNER wrapper does not expose "
            "gradient_checkpointing_enable(). Set training.gradient_checkpointing=false "
            "or use a GLiNER version/model wrapper that supports it."
        )

    data_collator = DataCollator(
        model.config,
        data_processor=model.data_processor,
        prepare_labels=True,
    )

    callbacks = []
    early_cfg = cfg.get("early_stopping", {})
    if early_cfg.get("enabled", True):
        from transformers import EarlyStoppingCallback

        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=int(early_cfg.get("patience", 6)),
                early_stopping_threshold=float(early_cfg.get("threshold", 0.0005)),
            )
        )

    return Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=model.data_processor.transformer_tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
    )


def save_effective_config(cfg: dict[str, Any], training_args: Any) -> None:
    output_dir = Path(training_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_out = output_dir / "effective_config.yaml"
    with config_out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    LOGGER.info("Saved effective config to %s", config_out)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg)
    device = configure_runtime(cfg)

    LOGGER.info("Loaded config from %s", cfg["_config_path"])
    LOGGER.info("Labels: %s", cfg["labels"])

    train_dataset, eval_dataset = load_train_eval_data(cfg)
    if args.dry_run:
        LOGGER.info("Dry run complete. Training was not started.")
        return

    training_args = build_training_args(cfg)
    save_effective_config(cfg, training_args)

    model = load_model(cfg, device)
    trainer = build_trainer(model, training_args, train_dataset, eval_dataset, cfg)

    LOGGER.info(
        "Starting training: train=%s eval=%s output=%s",
        len(train_dataset),
        len(eval_dataset),
        training_args.output_dir,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)
    LOGGER.info("Training complete. Best model saved under %s", training_args.output_dir)


if __name__ == "__main__":
    main()
