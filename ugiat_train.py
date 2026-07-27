import json
import random
import os
import torch

train_path = "/media/ugiat/dd2/projects/guillecade/NER/evaluation/synthetic_dataset_fixed.json"

with open(train_path, "r") as f:
    data = json.load(f)

print("Dataset size:", len(data))

random.shuffle(data)
print("Dataset is shuffled...")

train_dataset = data[: int(len(data) * 0.9)]
test_dataset = data[int(len(data) * 0.9) :]

print("Dataset is splitted...")

os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from gliner import GLiNER
from gliner.training import Trainer, TrainingArguments
from gliner.data_processing.collator import DataCollator

device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

# model
model = GLiNER.from_pretrained("/media/ugiat/dd2/projects/guillecade/NER/models/trained_model_v3")
model.to(device)

data_collator = DataCollator(
    model.config,
    data_processor=model.data_processor,
    prepare_labels=True,
)

# training setup
num_steps = 500
batch_size = 8
data_size = len(train_dataset)
num_batches = data_size // batch_size
num_epochs = max(1, num_steps // num_batches)

training_args = TrainingArguments(
    output_dir="models_5",
    learning_rate=2e-6,
    weight_decay=0.01,
    others_lr=5e-6,
    others_weight_decay=0.01,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    max_grad_norm=1.0,
    focal_loss_alpha=0.75,
    focal_loss_gamma=2,
    num_train_epochs=num_epochs,
    eval_strategy="steps",
    eval_steps=300,
    save_steps=300,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    logging_steps=5,
    save_total_limit=15,
    report_to="tensorboard",
    logging_dir="./logs",
    dataloader_num_workers=0,
    use_cpu=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=model.data_processor.transformer_tokenizer,
    data_collator=data_collator,
)

trainer.train()
