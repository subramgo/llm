import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer,
)

# === Load LEDGAR dataset ===
dataset = load_dataset("lex_glue", "ledgar")


# Convert label index to special token like <Confidentiality>
def label_to_token(label_id):
    return f"<{label_encoder.classes_[label_id]}>"

label_tokens = [label_to_token(i) for i in range(len(label_encoder.classes_))]

# === Tokenizer and Model ===
model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token  # important for padding
tokenizer.add_tokens(label_tokens)

model = AutoModelForCausalLM.from_pretrained(model_name)
model.resize_token_embeddings(len(tokenizer))

# === Preprocessing function ===
def preprocess(example):
    clause = example["text"]
    label_token = label_to_token(example["label"])

    # Format: clause followed by label token
    full_input = clause.strip() + " " + label_token

    tokenized = tokenizer(
        full_input,
        truncation=True,
        padding="max_length",
        max_length=256,
    )
    return tokenized

# Apply preprocessing
tokenized_dataset = dataset.map(preprocess, batched=False)
tokenized_dataset.set_format(type="torch", columns=["input_ids", "attention_mask"])

# === Data Collator for causal LM (shifts labels internally) ===
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,  # for GPT-style training
)

# === Training Arguments ===
training_args = TrainingArguments(
    output_dir="./lexgpt",
    overwrite_output_dir=True,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=100,
    save_total_limit=2,
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=500,
    weight_decay=0.01,
    learning_rate=5e-5,
    fp16=torch.cuda.is_available(),
    report_to="none",  # set to "wandb" or "tensorboard" if you want tracking
)

# === Trainer Setup ===
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# === Train the Model ===
trainer.train()

# === Save Final Model ===
trainer.save_model("./lexgpt-final")
tokenizer.save_pretrained("./lexgpt-final")
