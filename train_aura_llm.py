#!/usr/bin/env python3
import os
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer

BASE_DIR = "/home/omkar/datasets"
DATA_PATH = os.path.join(BASE_DIR, "aura_cleaned_dataset.jsonl")
OUTPUT_DIR = os.path.join(BASE_DIR, "aura_gemma2b_lora")

def format_entry(example):
    return {
        "text":
        "You are AURA, a calm, empathetic mental health support assistant. "
        "Respond to the user in a supportive, empathetic, non-judgemental way.\n\n"
        f"User: {example['context']}\n\nAssistant: {example['response']}"
    }

dataset = load_dataset("json", data_files=DATA_PATH, split="train")
dataset = dataset.shuffle(seed=42).map(format_entry, remove_columns=dataset.column_names)
dataset = dataset.select(range(min(20000, len(dataset))))  # safe subset for training

model_name = "google/gemma-2b-it"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,
    device_map="auto",
)

lora_cfg = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "v_proj"],
)

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=2,
    learning_rate=1e-4,
    save_strategy="epoch",
    logging_steps=50,
    fp16=True,
    optim="paged_adamw_8bit",
    report_to=[],
    warmup_ratio=0.03,
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    peft_config=lora_cfg,
    formatting_func=lambda e: e["text"],
    max_seq_length=512,
    args=args,
)

trainer.train()
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Training complete. Model saved to:", OUTPUT_DIR)
