To generate the full scaffold and code using ChatGPT canvas, you'll need to be logged in to ChatGPT. Once you're logged in, I can help you build everything directly in an interactive workspace.

In the meantime, I’ll start by giving you the folder structure, a small preference dataset sample, and the LoRA fine-tuning training script here:

---

## 📁 Folder Structure

```
legalgpt-align/
├── data/
│   └── preference_pairs.jsonl
│
├── scripts/
│   ├── generate_pairs.py
│   └── evaluate_preferences.py
│
├── model/
│   ├── preference_model.py
│   └── lora_tuning.py
│
├── train_lora.py
├── README.md
└── requirements.txt
```

---

## 📄 `data/preference_pairs.jsonl`

Here’s a **sample preference dataset** with three entries:

```json
{"prompt": "The agreement terminates if", "chosen": "either party breaches the contract.", "rejected": "it rains on a weekend."}
{"prompt": "This contract shall be governed by", "chosen": "the laws of the State of California.", "rejected": "whatever laws feel right."}
{"prompt": "The party shall indemnify", "chosen": "the other party against all claims arising from negligence.", "rejected": "only their own expenses sometimes."}
```

Save this in `data/preference_pairs.jsonl`.

---

## 🧠 `model/lora_tuning.py`

LoRA model wrapper setup:

```python
from transformers import AutoModelForCausalLM
from peft import get_peft_model, LoraConfig, TaskType

def get_lora_model(base_model_path):
    model = AutoModelForCausalLM.from_pretrained(base_model_path)
    config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["c_attn"],  # adjust based on model (GPT-2 here)
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    return get_peft_model(model, config)
```

---

## 🧪 `train_lora.py`

Script to load preference pairs and fine-tune with LoRA:

```python
import torch
from transformers import AutoTokenizer
from model.lora_tuning import get_lora_model
from torch.utils.data import DataLoader
import json

class PreferenceDataset(torch.utils.data.Dataset):
    def __init__(self, path, tokenizer):
        self.data = [json.loads(l) for l in open(path)]
        self.tokenizer = tokenizer

    def __getitem__(self, idx):
        item = self.data[idx]
        chosen = self.tokenizer(item["prompt"] + " " + item["chosen"], return_tensors="pt", padding="max_length", truncation=True, max_length=256)
        rejected = self.tokenizer(item["prompt"] + " " + item["rejected"], return_tensors="pt", padding="max_length", truncation=True, max_length=256)
        return chosen["input_ids"].squeeze(0), rejected["input_ids"].squeeze(0)

    def __len__(self):
        return len(self.data)

def compute_loss(model, chosen, rejected):
    chosen_out = model(chosen).logits
    rejected_out = model(rejected).logits
    chosen_log_prob = chosen_out.log_softmax(dim=-1).gather(2, chosen.unsqueeze(-1)).squeeze(-1).sum(dim=1)
    rejected_log_prob = rejected_out.log_softmax(dim=-1).gather(2, rejected.unsqueeze(-1)).squeeze(-1).sum(dim=1)
    return -torch.mean(torch.log(torch.sigmoid(chosen_log_prob - rejected_log_prob)))

def train():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    model = get_lora_model("gpt2").to("cuda")

    dataset = PreferenceDataset("data/preference_pairs.jsonl", tokenizer)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

    model.train()
    for epoch in range(3):
        for chosen, rejected in dataloader:
            chosen = chosen.to("cuda")
            rejected = rejected.to("cuda")
            loss = compute_loss(model, chosen, rejected)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            print(f"Epoch {epoch} Loss: {loss.item():.4f}")

    model.save_pretrained("legalgpt-align-lora")

if __name__ == "__main__":
    train()
```

---

## 🧾 `requirements.txt`

```txt
torch>=2.0.0
transformers>=4.30.0
datasets
peft>=0.4.0
```

---

## 📌 Next Steps

Would you like me to also generate:

* `evaluate_preferences.py` to test how aligned the model is?
* `generate_pairs.py` to simulate preference data from LegalGPT completions?
* An interactive Gradio UI for demo?

Let me know what to build next!

