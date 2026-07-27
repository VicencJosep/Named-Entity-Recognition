"""Generate synthetic NER datasets using Gemini/OpenAI.

The model generates texts with named entities and labels them automatically.
This creates training data from scratch without needing existing texts.
"""

import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any
import configparser
import re
import time

from pydantic import BaseModel, Field

from openai import OpenAI

logging.basicConfig(level=logging.INFO, format='%(message)s')

# Pydantic models for structured output
class Entity(BaseModel):
    """Named entity in text"""
    entity_text: str = Field(description="Complete entity text (full names, complete dates)")
    entity_type: str = Field(description="Entity type: PERSON, LOCATION, ORGANIZATION, FACILITY, DATE, EVENT, PRODUCT")

class Example(BaseModel):
    """Text example with labeled entities"""
    text: str = Field(description="Spanish sentence about varied topics")
    entities: List[Entity] = Field(description="List of named entities found")

class DatasetBatch(BaseModel):
    """Batch of generated examples"""
    examples: List[Example] = Field(description="List of examples with their entities")

# Load configuration
config = configparser.ConfigParser()
dir_path = Path(__file__).resolve().parent
config.read(f"{dir_path}/config.ini")

# Set up OpenAI API
openai_client = None

if config.has_section("OPENAI"):
    try:
        openai_api_key = config["OPENAI"]["KEY"].strip()
        if openai_api_key:
            openai_client = OpenAI(api_key=openai_api_key)
            logging.info("✓ Using OpenAI API")
    except Exception as e:
        logging.error(f"Could not initialize OpenAI: {e}")


def tokenize_text(text: str) -> tuple[List[str], List[int]]:
    """
    Tokenize text and return tokens with their start positions.
    
    Returns:
        Tuple of (tokens, start_positions)
    """
    tokens = []
    token_positions = []
    
    # Split by whitespace and keep punctuation separate
    for match in re.finditer(r'\S+', text):
        word = match.group()
        start_pos = match.start()
        
        # Split punctuation at the end
        if word[-1] in '.,;:!?¿¡':
            if len(word) > 1:
                tokens.append(word[:-1])
                token_positions.append(start_pos)
            tokens.append(word[-1])
            token_positions.append(start_pos + len(word) - 1)
        else:
            tokens.append(word)
            token_positions.append(start_pos)
    
    return tokens, token_positions


def generate_examples_openai(
    num_examples: int,
    entity_types: List[str],
    topics: List[str],
    model_name: str = "gpt-4o-mini",
) -> List[Dict]:
    """Generate synthetic NER examples using OpenAI."""
    
    prompt = f"""Genera {num_examples} frases en español con entidades nombradas.

Tipos de entidades: {', '.join(entity_types)}
Temas: {', '.join(topics)}

Devuelve JSON:
{{
  "examples": [
    {{
      "text": "texto aquí",
      "entities": [{{"entity_text": "entidad completa", "type": "TIPO"}}]
    }}
  ]
}}

REGLAS:
- Solo entidades ESPECÍFICAS y COMPLETAS (Pedro Sánchez, no "presidente")
- Fechas COMPLETAS (14 de julio de 2001, no solo "14")
- Eventos COMPLETOS (Tour de Francia 2024, no solo "Tour")
- entity_text debe coincidir EXACTAMENTE con el texto de la frase
- Incluye múltiples entidades por frase
"""

    temperature = 1 if model_name == "gpt-5-nano" else 0.7

    response = openai_client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "Eres un generador de datos de entrenamiento para NER."},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"},
        temperature=temperature,
    )
    
    try:
        result = json.loads(response.choices[0].message.content)
        return result.get("examples", [])
    except json.JSONDecodeError as e:
        logging.error(f"Error parsing JSON: {e}")
        return []


def generate_batch_jsonl(
    num_examples: int,
    entity_types: List[str],
    topics: List[str],
    model_name: str = "gpt-5-nano",
    output_file: str = "batch_requests.jsonl",
    examples_per_request: int = 20
) -> int:
    """Generate JSONL file for OpenAI Batch API with all requests."""
    
    # Calculate number of requests needed
    num_requests = (num_examples + examples_per_request - 1) // examples_per_request
    
    prompt_template = """Genera {num_examples} frases VARIADAS y de longitud MEDIA en español con entidades nombradas.

Tipos de entidades: {entity_types}
Tema principal para este batch: {topic}

Devuelve JSON:
{{
  "examples": [
    {{
      "text": "texto aquí",
      "entities": [{{"entity_text": "entidad completa", "entity_type": "TIPO"}}]
    }}
  ]
}}

REGLAS:
- Cada frase debe tener 15-25 palabras (longitud media)
- Prioriza entidades REALES el 99,9% de veces(ciudades, eventos históricos, museos, festivales verdaderos)
- Si no puedes usar reales, inventa nombres plausibles y específicos (nunca genéricos)
- Fechas COMPLETAS o solo años
- Incluye negativos: frases sin entidades
- PERSON, ORGANIZATION, FACILITY, DATE, EVENT, PRODUCT y LOCATION de manera proporcional
- No repitas entity_text dentro de este batch; evita nombres muy comunes
- Que no se solapen entidades (mismo texto con diferentes tipos)
- No te dejes ninguna entidad, todas las que salgan en la frase etiquetalas
- Solo entidades ESPECÍFICAS y COMPLETAS
- entity_text debe coincidir EXACTAMENTE con el texto de la frase
- VARÍA los contextos: geografía, viajes, política internacional, deportes mundiales, historia, turismo, comercio internacional, etc.
"""
    
    with open(output_file, "w") as f:
        for i in range(num_requests):
            # Rotate topic for variety
            topic = topics[i % len(topics)]
            examples_in_this_request = min(examples_per_request, num_examples - i * examples_per_request)
            
            prompt = prompt_template.format(
                num_examples=examples_in_this_request,
                entity_types=', '.join(entity_types),
                topic=topic
            )
            
            temperature = 1 if model_name == "gpt-5-nano" else 0.3
            
            request = {
                "custom_id": f"request-{i}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model_name,
                    "temperature": temperature,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": "Eres un generador de datos de entrenamiento para NER."},
                        {"role": "user", "content": prompt}
                    ]
                }
            }
            f.write(json.dumps(request) + "\n")
    
    logging.info(f"✓ Generated JSONL with {num_requests} requests ({examples_per_request} examples/request): {output_file}")
    return num_examples


def submit_batch(
    jsonl_file: str,
    model_name: str = "gpt-5-nano"
) -> str:
    """Submit batch to OpenAI API and return batch ID."""
    
    logging.info(f"Submitting batch from {jsonl_file}...")
    
    with open(jsonl_file, "rb") as f:
        file_response = openai_client.files.create(
            file=f,
            purpose="batch"
        )
    
    logging.info(f"✓ File uploaded: {file_response.id}")
    
    batch_response = openai_client.batches.create(
        input_file_id=file_response.id,
        endpoint="/v1/chat/completions",
        completion_window="24h"
    )
    
    logging.info(f"✓ Batch submitted: {batch_response.id}")
    logging.info(f"  Status: {batch_response.status}")
    
    return batch_response.id


def wait_for_batch(batch_id: str, max_wait_seconds: int = 86400) -> bool:
    """Wait for batch to complete. Default: 24 hours."""
    
    logging.info(f"Waiting for batch {batch_id} to complete (max {max_wait_seconds//3600}h)...")
    
    start_time = time.time()
    check_interval = 10  # Start at 10 seconds
    
    while time.time() - start_time < max_wait_seconds:
        batch = openai_client.batches.retrieve(batch_id)
        
        elapsed = int(time.time() - start_time)
        elapsed_str = f"{elapsed//3600}h {(elapsed%3600)//60}m"
        
        logging.info(f"[{elapsed_str}] Batch status: {batch.status} "
                    f"({batch.request_counts.completed}/{batch.request_counts.total})")
        
        if batch.status == "completed":
            logging.info(f"✓ Batch completed!")
            logging.info(f"  Total: {batch.request_counts.total}")
            logging.info(f"  Completed: {batch.request_counts.completed}")
            logging.info(f"  Failed: {batch.request_counts.failed}")
            return True
        
        elif batch.status == "failed":
            logging.error(f"❌ Batch failed!")
            return False
        
        time.sleep(min(check_interval, 30))  # Max 30 seconds between checks
        check_interval = min(check_interval * 1.5, 60)  # Exponential backoff up to 60s
    
    logging.error(f"❌ Batch timeout after {max_wait_seconds//3600}h")
    return False


def retrieve_batch_results(batch_id: str, output_file: str = "batch_results.jsonl") -> List[Dict]:
    """Retrieve results from completed batch."""
    
    logging.info(f"Retrieving results for batch {batch_id}...")
    
    batch = openai_client.batches.retrieve(batch_id)
    
    if batch.status != "completed":
        logging.error(f"Batch {batch_id} not completed (status: {batch.status})")
        return []
    
    # Get the output file
    output_file_response = openai_client.files.content(batch.output_file_id)
    
    # Parse results
    examples = []
    with open(output_file, "w") as f:
        for line in output_file_response.text.splitlines():
            f.write(line + "\n")
            try:
                result = json.loads(line)
                if result.get("error"):
                    logging.warning(f"Error in {result['custom_id']}: {result['error']}")
                    continue
                
                response_data = result["response"]["body"]["choices"][0]["message"]["content"]
                response_obj = json.loads(response_data)
                examples.extend(response_obj.get("examples", []))
            except Exception as e:
                logging.warning(f"Error parsing result: {e}")
    
    logging.info(f"✓ Retrieved {len(examples)} examples from batch")
    return examples


def convert_to_tokenized_format(examples: List[Dict]) -> List[Dict]:
    """Convert examples to tokenized format with token-based NER annotations."""
    
    tokenized_examples = []
    skipped_entities = 0
    
    for example in examples:
        text = example["text"]
        entities = example.get("entities", [])
        
        # Tokenize text
        tokens, token_positions = tokenize_text(text)
        
        # Map entities to token indices by finding the entity text in tokens
        ner_annotations = []
        
        for entity in entities:
            entity_text = entity.get("entity_text", entity.get("text", ""))
            entity_type = entity.get("entity_type", entity.get("type", ""))
            
            if not entity_text:
                continue
            
            # Tokenize entity text to get target tokens
            entity_tokens = entity_text.split()
            
            # Find sequence of tokens in the token list
            start_token_idx = None
            end_token_idx = None
            
            for i in range(len(tokens) - len(entity_tokens) + 1):
                # Check if tokens match (case insensitive)
                match = True
                for j, entity_token in enumerate(entity_tokens):
                    if tokens[i + j].lower() != entity_token.lower():
                        match = False
                        break
                
                if match:
                    start_token_idx = i
                    end_token_idx = i + len(entity_tokens) - 1
                    break
            
            # If exact match not found, try finding by character position in text
            if start_token_idx is None:
                entity_start = text.lower().find(entity_text.lower())
                if entity_start >= 0:
                    entity_end = entity_start + len(entity_text)
                    
                    # Find tokens that overlap with entity
                    for idx, token_pos in enumerate(token_positions):
                        token_end_pos = token_pos + len(tokens[idx])
                        
                        if start_token_idx is None and token_pos <= entity_start < token_end_pos:
                            start_token_idx = idx
                        
                        if token_pos < entity_end <= token_end_pos:
                            end_token_idx = idx
                            break
                        elif end_token_idx is None and token_pos >= entity_end:
                            end_token_idx = idx - 1
                            break
            
            if start_token_idx is not None and end_token_idx is not None and entity_type:
                ner_annotations.append([start_token_idx, end_token_idx, entity_type])
            else:
                skipped_entities += 1
                logging.debug(f"No se pudo mapear entidad: '{entity_text}' en texto: {text[:50]}...")
        
        # Sort by start index
        ner_annotations = sorted(ner_annotations, key=lambda x: x[0])
        
        tokenized_examples.append({
            "tokenized_text": tokens,
            "ner": ner_annotations,
        })
    
    if skipped_entities > 0:
        logging.warning(f"⚠️  {skipped_entities} entidades no pudieron ser mapeadas")
    
    return tokenized_examples


def filter_examples_unique_entities(examples: List[Dict], max_repeats: int = 5) -> List[Dict]:
    """Filter out examples that exceed max_repeats per entity_text within this batch."""

    entity_counts: Dict[str, int] = {}
    filtered = []
    skipped = 0

    for example in examples:
        entities = example.get("entities", [])
        entity_texts = []

        for entity in entities:
            entity_text = entity.get("entity_text", entity.get("text", "")).strip().lower()
            if entity_text:
                entity_texts.append(entity_text)

        if not entity_texts:
            filtered.append(example)
            continue

        if any(entity_counts.get(entity_text, 0) >= max_repeats for entity_text in entity_texts):
            skipped += 1
            continue

        for entity_text in entity_texts:
            entity_counts[entity_text] = entity_counts.get(entity_text, 0) + 1

        filtered.append(example)

    if skipped > 0:
        logging.info(f"✓ Examples skipped for repeated entities: {skipped}")

    return filtered


def generate_dataset(
    num_examples: int,
    entity_types: List[str],
    topics: List[str],
    output_file: str,
    model_name: str = "gpt-5-nano",
    batch_size: int = 10,
    use_batch: bool = False,
) -> int:
    """
    Generate synthetic NER dataset using OpenAI.
    
    Args:
        num_examples: Total number of examples to generate
        entity_types: List of entity types to include
        topics: List of topics for variety
        output_file: Output JSON file
        model_name: OpenAI model to use
        batch_size: Examples per API call (ignored if use_batch=True)
        use_batch: Use Batch API (cheaper, slower) instead of standard API
        
    Returns:
        Number of examples generated
    """
    
    if not openai_client:
        logging.error("OpenAI client not initialized. Check config.ini")
        return 0
    
    # Use Batch API
    if use_batch:
        logging.info("=" * 60)
        logging.info("Using OpenAI Batch API (cheaper, slower)")
        logging.info("=" * 60)
        
        # Generate JSONL
        jsonl_file = "batch_requests.jsonl"
        generate_batch_jsonl(num_examples, entity_types, topics, model_name, jsonl_file)
        
        # Submit batch
        batch_id = submit_batch(jsonl_file, model_name)
        
        # Wait for completion
        if not wait_for_batch(batch_id):
            logging.error("Batch failed or timed out")
            return 0
        
        # Retrieve results
        all_examples = retrieve_batch_results(batch_id)
    
    # Use standard API
    else:
        logging.info("=" * 60)
        logging.info("Using OpenAI Standard API (faster, more expensive)")
        logging.info("=" * 60)
        
        all_examples = []
        num_batches = (num_examples + batch_size - 1) // batch_size
        
        logging.info(f"Generando {num_examples} ejemplos en {num_batches} batches...")
        
        for batch_idx in range(num_batches):
            examples_in_batch = min(batch_size, num_examples - len(all_examples))
            
            logging.info(f"Batch {batch_idx + 1}/{num_batches}: generando {examples_in_batch} ejemplos...")
            
            examples = generate_examples_openai(
                examples_in_batch,
                entity_types,
                topics,
                model_name,
            )
            
            if examples:
                all_examples.extend(examples)
                logging.info(f"  ✓ Generados {len(examples)} ejemplos")
    
    # Remove repeated entities within this batch
    all_examples = filter_examples_unique_entities(all_examples)

    # Convert to tokenized format
    logging.info("Convirtiendo a formato tokenizado...")
    tokenized_examples = convert_to_tokenized_format(all_examples)
    
    # Load existing data if file exists
    existing_examples = []
    if Path(output_file).exists():
        try:
            with open(output_file, "r", encoding="utf8") as f:
                existing_examples = json.load(f)
            logging.info(f"✓ Archivo existente cargado: {len(existing_examples)} ejemplos")
        except Exception as e:
            logging.warning(f"No se pudo cargar archivo existente: {e}")
    
    # Append new examples to existing ones
    combined_examples = existing_examples + tokenized_examples
    
    # Write combined data to file as JSON array
    with open(output_file, "w", encoding="utf8") as f:
        json.dump(combined_examples, f, ensure_ascii=False, indent=2)
    
    logging.info(f"✓ Dataset actualizado: {output_file}")
    logging.info(f"✓ Ejemplos anteriores: {len(existing_examples)}")
    logging.info(f"✓ Ejemplos nuevos: {len(tokenized_examples)}")
    logging.info(f"✓ Total ejemplos: {len(combined_examples)}")
    
    # Show statistics
    entity_counts = {}
    for example in tokenized_examples:
        for ner in example["ner"]:
            entity_type = ner[2]
            entity_counts[entity_type] = entity_counts.get(entity_type, 0) + 1
    
    logging.info("\nDistribución de entidades:")
    for entity_type, count in sorted(entity_counts.items()):
        logging.info(f"  {entity_type}: {count}")
    
    return len(tokenized_examples)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate synthetic NER dataset using AI"
    )
    parser.add_argument(
        "--num_examples",
        type=int,
        default=100,
        help="Number of examples to generate (default: 100)",
    )
    parser.add_argument(
        "--entity_types",
        type=str,
        default="PERSON,LOCATION,ORGANIZATION,FACILITY,DATE,EVENT,PRODUCT",
        help="Comma-separated entity types to include",
    )
    parser.add_argument(
        "--topics",
        type=str,
        default="política,tecnología,deporte,cultura,ciencia",
        help="Comma-separated topics for variety",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="synthetic_dataset.json",
        help="Output JSON file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-5-nano",
        help="OpenAI model to use",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=10,
        help="Examples per API call (default: 10)",
    )
    parser.add_argument(
        "--use-batch",
        action="store_true",
        help="Use OpenAI Batch API (cheaper, slower) instead of standard API",
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Parse entity types and topics
    entity_types = [t.strip() for t in args.entity_types.split(",")]
    topics = [t.strip() for t in args.topics.split(",")]
    
    logging.info("=" * 60)
    logging.info("🤖 Generador de Datasets Sintéticos de NER")
    logging.info("=" * 60)
    logging.info(f"Ejemplos a generar: {args.num_examples}")
    logging.info(f"Tipos de entidades: {', '.join(entity_types)}")
    logging.info(f"Temas: {', '.join(topics)}")
    logging.info(f"Archivo de salida: {args.output_file}")
    logging.info(f"API Mode: {'🚀 Batch API (50% cheaper, slower)' if args.use_batch else '⚡ Standard API (faster, more expensive)'}")
    logging.info("=" * 60)
    
    # Generate dataset
    num_generated = generate_dataset(
        num_examples=args.num_examples,
        entity_types=entity_types,
        topics=topics,
        output_file=args.output_file,
        model_name=args.model,
        batch_size=args.batch_size,
        use_batch=args.use_batch,
    )
    
    if num_generated > 0:
        logging.info("\n" + "=" * 60)
        logging.info(f"✅ Dataset generado exitosamente!")
        logging.info(f"📊 Total de ejemplos: {num_generated}")
        logging.info(f"📁 Archivo: {args.output_file}")
        logging.info("=" * 60)
    else:
        logging.error("❌ Error generando dataset")


if __name__ == "__main__":
    main()
