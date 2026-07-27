Ground truths:

/media/ugiat/dd2/projects/Vicenç/NER/evaluation/eval_4.json (etiquetat pel serrano, guillem i cia a mà)
/media/ugiat/dd2/projects/Vicenç/NER/evaluation/dataset_diluns.json (dades sintètiques i força gran)
/media/ugiat/dd2/projects/Vicenç/NER/evaluation/gt_sintetic_cleaned_v3.json (dades sintètiques, petitet però també precís)


Train Datasets:
datasets/train_database_fixed.json (Sintentico)


Models:

models/train_after_eval_3 (producción)
models/trained_model_v3 (modelo Bruno más reciente)



Modelos a probar:
. El mejor modelo base para fine-tunear en GLiNERSi vas a seguir utilizando la librería GLiNER, descarta los modelos solo en inglés (gliner_large-v2 o gliner-bi-large). Las dos mejores opciones para tu caso son:

🏆 Opción 1 (La más sólida y probada): urchade/gliner_multi-v2.1Por qué: Está construido sobre mDeBERTa-v3, lo que le da una representación léxica muy potente para lenguas romances (español y catalán) e inglés.  Ventaja para RTVE: Entiende contextos cruzados de entidades políticas, nombres catalanes (ej: Generalitat, Conselleria, Mossos) y nombres internacionales sin confundir mayúsculas ni falsos cognados.

🚀 Opción 2 (SOTA más reciente): VAGOsolutions/SauerkrautLM-GLiNERPor qué: Utiliza una arquitectura basada en mmBERT (ModernBERT multilingüe) y ha sido preentrenado con más de 21,000 tipos de entidades en varios idiomas europeos.  Ventaja para RTVE: Maneja contextos de noticias muy largos (long-context) con mayor eficiencia de memoria GPU y reconoce formatos periodísticos complejos.