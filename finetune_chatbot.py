from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
import torch

# Load SQuAD 2.0 dataset
try:
    dataset = load_dataset("rajpurkar/squad_v2")
    print("Loaded SQuAD 2.0 dataset successfully")
except Exception as e:
    print(f"Failed to load SQuAD 2.0: {e}")
    exit(1)

# Initialize tokenizer and model
model_name = "microsoft/DialoGPT-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_name)

# Apply LoRA
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["transformer.h.0.attn.c_attn"],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# Preprocess function for SQuAD 2.0
def preprocess_function(examples):
    questions = examples["question"]
    contexts = examples["context"]
    answers = examples["answers"]
    inputs = []
    for q, c, a in zip(questions, contexts, answers):
        answer_text = a["text"][0] if a["text"] else "No answer available"
        input_text = f"Context: {c} Question: {q} {tokenizer.eos_token} Answer: {answer_text} {tokenizer.eos_token}"
        inputs.append(input_text)
    tokenized = tokenizer(inputs, max_length=512, truncation=True, padding="max_length", return_tensors="pt")
    tokenized["labels"] = tokenized["input_ids"].clone()
    return tokenized

# Tokenize dataset (use subset for testing)
tokenized_dataset = dataset["train"].select(range(1000)).map(preprocess_function, batched=True)
tokenized_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# Training arguments
training_args = TrainingArguments(
    output_dir="./finetuned_dialogpt",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    warmup_steps=100,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=10,
    save_steps=500,
    eval_strategy="steps",  # Updated from evaluation_strategy
    eval_steps=500,
    save_total_limit=2,
    load_best_model_at_end=True,
)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    eval_dataset=dataset["validation"].select(range(100)).map(preprocess_function, batched=True)
)

# Train
trainer.train()

# Save fine-tuned model
model.save_pretrained("./finetuned_dialogpt")
tokenizer.save_pretrained("./finetuned_dialogpt")