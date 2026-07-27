# RTVE NER con GLiNER

Sistema de extracción de entidades para noticias de RTVE, optimizado para textos en español con cambios frecuentes a catalán e inglés.

## Objetivo actual

Superar los modelos actualmente usados como referencia:

- `models/train_after_eval_3`: modelo en producción.
- `models/trained_model_v3`: modelo Bruno más reciente.

Primer entrenamiento recomendado: `urchade/gliner_multi-v2.1`, por ser el baseline multilingüe oficial más estable de GLiNER para ES/CA/EN.

## Entorno virtual

Trabajar siempre dentro del entorno virtual del proyecto:

```bash
conda activate test-Bruno
```

Si `test-Bruno` es un `venv` local en vez de un entorno conda, activar con:

```bash
source test-Bruno/bin/activate
```

Comprobar que se está usando el Python correcto:

```bash
which python
python --version
```

## Instalación de dependencias

Con el entorno `test-Bruno` activado:

```bash
python -m pip install -U pip
python -m pip install -r requirements.txt
```

Dependencia importante añadida:

- `gliner[training,tokenizers]>=0.2.24`
- `accelerate>=1.1.0`

Esto es necesario porque el script nuevo usa la API oficial de GLiNER para entrenamiento, `TrainingArguments`, `Trainer`, `DataCollator` y los tokenizers multilingües.

Si el entrenamiento falla con `data_seed requires Accelerate version accelerate >= 1.1.0`, actualizar dentro de `test-Bruno`:

```bash
python -m pip install -U "accelerate>=1.1.0"
```

## Datos

Ground truths:

- `evaluation/ground_truths/eval_4.json`: dataset evaluado a mano.
- `evaluation/ground_truths/dataset_diluns.json`: dataset sintético grande.
- `evaluation/ground_truths/gt_sintetic_cleaned_v3.json`: dataset sintético pequeño y más preciso.

Train dataset:

- `datasets/train_database_fixed.json`: dataset sintético de entrenamiento.

El formato actual ya es compatible con GLiNER:

```json
{
  "tokenized_text": ["Pedro", "Sánchez", "viajó", "a", "Barcelona"],
  "ner": [[0, 1, "Person"], [4, 4, "Location"]]
}
```

Los spans son índices de token inclusivos.

## Descubrimientos actuales

- El script anterior `ugiat_train.py` cargaba un checkpoint local antiguo y tenía rutas absolutas de otro workspace.
- El dataset de entrenamiento tiene 35.216 muestras y 46.534 entidades.
- La distribución del train sintético está desbalanceada respecto a `eval_4`: hay mucho peso en `EVENT`, `FACILITY` y `LOCATION`, mientras que `PERSON` y `ORGANIZATION` son muy relevantes en la evaluación real.
- El nuevo entrenamiento normaliza labels a la taxonomía cerrada:
  - `Person`
  - `Facility`
  - `Organization`
  - `Location`
  - `Product`
  - `Event`
  - `Date`
- El script añade `ner_labels` y `ner_negatives` por ejemplo, una práctica recomendada por GLiNER para taxonomías cerradas porque ayuda a aprender negativos explícitos.
- La selección final del modelo no debe hacerse solo por `eval_loss`; hay que evaluar F1 exact-match en `eval_4` y barrer thresholds.
- En el Python global del workspace no aparece `gliner` instalado y la instalación global de `transformers` parece incompleta. Conclusión: no entrenar desde el intérprete global; usar siempre `test-Bruno`.
- El entorno `test-Bruno` lanzó `NotImplementedError: data_seed requires Accelerate version accelerate >= 1.1.0`. Conclusión: actualizar `accelerate` y mantener el script compatible omitiendo `data_seed` si detecta una versión antigua.
- `urchade/gliner_multi-v2.1` carga correctamente desde Hugging Face en GPU, pero el wrapper `GLiNER` no expone `gradient_checkpointing_enable()`. Conclusión: mantener `training.gradient_checkpointing: false` y controlar memoria con `per_device_train_batch_size` y `gradient_accumulation_steps`.

## Entrenamiento recomendado: urchade/gliner_multi-v2.1

Primero validar configuración y datos:

```bash
python ugiat_train.py --config configs/gliner_rtve_urchade.yaml --dry-run
```

Entrenar:

```bash
python ugiat_train.py --config configs/gliner_rtve_urchade.yaml
```

El modelo se guardará en:

```text
models/rtve_urchade_multi_v21
```

Logs:

```text
logs/rtve_urchade_multi_v21.log
logs/tensorboard
```

TensorBoard:

```bash
tensorboard --logdir logs/tensorboard
```

## Configuración de entrenamiento

Archivo principal:

- `configs/gliner_rtve_urchade.yaml`

Parámetros clave actuales:

- Modelo base: `urchade/gliner_multi-v2.1`
- Batch por GPU: `8`
- Gradient accumulation: `4`
- Batch efectivo: `32`
- Backbone LR: `1e-5`
- Heads LR: `5e-5`
- Weight decay: `0.01`
- Warmup ratio: `0.1`
- Scheduler: `cosine`
- Focal loss: `alpha=0.75`, `gamma=2.0`
- Label smoothing: `0.02`
- Mixed precision: `auto`
- Gradient checkpointing: `false`
- Early stopping: activado

Conclusión actual: esta receta favorece estabilidad y generalización. Para maximizar F1, el siguiente ajuste suele ser probar `learning_rate` del backbone en `[6e-6, 8e-6, 1e-5, 1.2e-5]` manteniendo `others_lr=5e-5`.

## Evaluación contra producción

Después de entrenar:

```bash
python evaluation/multi_model_evaluator.py \
  --models models/train_after_eval_3 models/trained_model_v3 models/rtve_urchade_multi_v21 \
  --ground-truth evaluation/ground_truths/eval_4.json
```

El evaluador barre thresholds:

```text
0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80
```

Salidas:

- `predictions/threshold_summary.csv`
- `predictions/best_per_label_metrics.csv`
- `predictions/best_f1_by_label.png`
- `predictions/*_best_errors.json`

Conclusión operativa: solo consideramos que el modelo supera producción si gana en F1 global sobre `eval_4` contra `models/train_after_eval_3` y `models/trained_model_v3`. Si hay empate, priorizar mayor recall en `Person`, `Organization` y `Location`, porque son críticas en noticias.

## Siguiente ablation

Cuando `urchade/gliner_multi-v2.1` tenga una métrica clara, entrenar la alternativa:

```bash
python ugiat_train.py --config configs/gliner_rtve_sauerkraut.yaml
```

Y comparar:

```bash
python evaluation/multi_model_evaluator.py \
  --models models/train_after_eval_3 models/trained_model_v3 models/rtve_urchade_multi_v21 models/rtve_sauerkraut_gliner \
  --ground-truth evaluation/ground_truths/eval_4.json
```

## Buenas prácticas pendientes

- Crear un split de validación real estratificado por documento/programa si se dispone de metadatos.
- Añadir evaluación K-fold si el ground truth manual sigue siendo pequeño.
- Revisar errores por label en `predictions/*_best_errors.json` antes de generar más datos sintéticos.
- Rebalancear o enriquecer datos para `Person`, `Organization`, `Date` y entidades catalanas institucionales como `Generalitat`, `Mossos`, `Parlament`, `Conselleria`.
- Guardar cada experimento con config efectiva, hash de dataset y métricas finales.
