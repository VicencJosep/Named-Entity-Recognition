from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_LABELS = ["Person", "Facility", "Organization", "Location", "Product", "Event", "Date"]


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_gliner_model(model_path: str | Path, device_id: int = 0) -> Any:
    import torch
    from gliner import GLiNER

    device = torch.device(f"cuda:{device_id}") if torch.cuda.is_available() else torch.device("cpu")
    model = GLiNER.from_pretrained(str(model_path))
    model.to(device)
    model.eval()
    return model


def token_offsets(tokens: list[str]) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for token in tokens:
        start = cursor
        end = start + len(token)
        offsets.append((start, end))
        cursor = end + 1
    return offsets


def char_to_token_span(
    char_start: int | None,
    char_end: int | None,
    offsets: list[tuple[int, int]],
) -> tuple[int, int] | None:
    if char_start is None or char_end is None:
        return None

    covered = [
        idx
        for idx, (token_start, token_end) in enumerate(offsets)
        if token_end > char_start and token_start < char_end
    ]
    if not covered:
        return None
    return covered[0], covered[-1]


def find_entity_text_span(text: str, entity_text: str, offsets: list[tuple[int, int]]) -> tuple[int, int] | None:
    if not entity_text:
        return None
    char_start = text.find(entity_text)
    if char_start < 0:
        return None
    return char_to_token_span(char_start, char_start + len(entity_text), offsets)


def normalize_label(label: str, labels: list[str]) -> str:
    aliases = {candidate.lower(): candidate for candidate in labels}
    aliases.update({candidate.upper(): candidate for candidate in labels})
    return aliases.get(label, aliases.get(label.lower(), label))


def predict_ner_on_tokens(
    samples: list[dict[str, Any]],
    model: Any,
    labels: list[str] | None = None,
    threshold: float = 0.7,
) -> list[dict[str, Any]]:
    labels = labels or DEFAULT_LABELS
    results: list[dict[str, Any]] = []

    for sample in samples:
        tokens = sample.get("tokenized_text", [])
        text = " ".join(tokens)
        offsets = token_offsets(tokens)
        predictions = model.predict_entities(text, labels, threshold=threshold)

        entities: list[list[Any]] = []
        seen: set[tuple[int, int, str]] = set()
        for pred in predictions:
            label = normalize_label(str(pred.get("label", "")), labels)
            if label not in labels:
                continue

            span = char_to_token_span(pred.get("start"), pred.get("end"), offsets)
            if span is None:
                span = find_entity_text_span(text, str(pred.get("text", "")), offsets)
            if span is None:
                continue

            key = (span[0], span[1], label)
            if key in seen:
                continue
            seen.add(key)
            entities.append([span[0], span[1], label])

        output = dict(sample)
        output["ner"] = sorted(entities, key=lambda item: (item[0], item[1], item[2]))
        results.append(output)

    return results
