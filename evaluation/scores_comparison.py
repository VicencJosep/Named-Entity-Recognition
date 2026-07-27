#!/usr/bin/env python3
import json
from pathlib import Path

try:
    from evaluation.ner_predictor import load_gliner_model
except ImportError:
    from ner_predictor import load_gliner_model

PHRASE = (
    "Me llamo Guillem. Hola, ¿qué tal? Muy buenos días. Bienvenidos al canal 24 horas. Les vamos a acompañar en directo si no podía ser de otra manera. Vamos a estar pendientes del temporal de lluvia en Andalucía. Se sigue buscando a la mujer que desaparecía ayer mientras la crecida de los ríos ha obligado a desalojar a miles de personas. La alerta se mantiene en Andalucía y se activa en el norte de Extremadura. Y esta que ven es una de las imágenes del día a consecuencia de este temporal, un desprendimiento en la Giralda de Sevilla."

)

MODEL_PATHS = [
    "models/train_after_eval_3",
    "models/trained_model_v3",
    "models/rtve_sauerkraut_gliner",
    "models/rtve_urchade_multi_v21",
]

LABELS = ['Person', 'Facility', 'Organization', 'Location', 'Product', 'Event', 'Date']
THRESHOLD = 0.5

OUTPUT_DIR = Path("predictions")
OUTPUT_DIR.mkdir(exist_ok=True)

def safe_load_model(path):
    try:
        model = load_gliner_model(resolve_model_path(path), device_id=0)
        return model, None
    except Exception as e:
        return None, str(e)

def resolve_model_path(path):
    candidate = Path(__file__).resolve().parents[1] / path
    return str(candidate if candidate.exists() else path)

def predict_entities_for_model(model, phrase, labels, threshold=0.3):
    try:
        preds = model.predict_entities(phrase, labels, threshold=threshold)
        normalized = []
        for p in preds:
            text = p.get("text") or p.get("entity") or ""
            label = p.get("label") or p.get("entity_group") or ""
            score = p.get("score", p.get("confidence", None))
            normalized.append({"text": text, "label": label, "score": score})
        return normalized, None
    except Exception as e:
        return None, str(e)

def main():
    results = {}
    for mp in MODEL_PATHS:
        name = Path(mp).name
        print(f"==> Modelo: {name}")
        model, load_err = safe_load_model(mp)
        if load_err:
            print(f"  Error cargando modelo: {load_err}")
            results[name] = {"error": load_err}
            continue

        preds, pred_err = predict_entities_for_model(model, PHRASE, LABELS, threshold=THRESHOLD)
        if pred_err:
            print(f"  Error prediciendo: {pred_err}")
            results[name] = {"error_pred": pred_err}
            continue

        results[name] = {"entities": preds}
        if preds:
            for e in preds:
                score_str = f"{e['score']:.4f}" if isinstance(e['score'], (float, int)) else str(e['score'])
                print(f"  - {e['text']} [{e['label']}] score={score_str}")
        else:
            print("  - No entities detected")

    # Comparación por (text,label) con scores por modelo
    comparison = {}
    for model_name, info in results.items():
        for e in info.get("entities", []):
            key = f"{e['text']} [{e['label']}]"
            if key not in comparison:
                comparison[key] = {}
            comparison[key][model_name] = e.get("score")

    # Mostrar tabla resumida
    model_names = [Path(p).name for p in MODEL_PATHS]
    print("\nResumen comparativo (text | label | score per model):")
    for key, scores in comparison.items():
        scores_line = " | ".join(
            f"{mn}: {scores.get(mn, '—'):.4f}" if isinstance(scores.get(mn), (float, int)) else f"{mn}: {scores.get(mn, '—')}"
            for mn in model_names
        )
        print(f"- {key} -> {scores_line}")

    # Guardar JSON de salida
    out_file = OUTPUT_DIR / "phrase_models_comparison.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"phrase": PHRASE, "results": results, "comparison": comparison}, f, ensure_ascii=False, indent=2)
    print(f"\nGuardado: {out_file}")

if __name__ == "__main__":
    main()
