Great! Here’s a script to **evaluate your LoRA-tuned LegalGPT model** on how well it aligns with the preference data. It measures how often the model prefers the `chosen` completion over the `rejected` one.

---

## 🧪 `scripts/evaluate_preferences.py`

```python
import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

def compute_log_probs(model, tokenizer, prompt, completion):
    input_text = prompt + " " + completion
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, padding=True).to("cuda")
    with torch.no_grad():
        output = model(**inputs).logits
    input_ids = inputs["input_ids"]
    log_probs = torch.nn.functional.log_softmax(output, dim=-1)
    selected = log_probs.gather(2, input_ids.unsqueeze(-1)).squeeze(-1)
    return selected.sum().item()

def evaluate(model_path="legalgpt-align-lora", data_path="data/preference_pairs.jsonl"):
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained("gpt2").to("cuda")
    model = PeftModel.from_pretrained(base_model, model_path).to("cuda")
    model.eval()

    data = [json.loads(l) for l in open(data_path)]
    correct = 0

    for example in tqdm(data):
        prompt = example["prompt"]
        chosen = example["chosen"]
        rejected = example["rejected"]

        chosen_score = compute_log_probs(model, tokenizer, prompt, chosen)
        rejected_score = compute_log_probs(model, tokenizer, prompt, rejected)

        if chosen_score > rejected_score:
            correct += 1

    accuracy = correct / len(data)
    print(f"\n🧠 Preference Accuracy: {accuracy * 100:.2f}% on {len(data)} examples")

if __name__ == "__main__":
    evaluate()
```

---

### ✅ What This Script Does:

* Loads the **LoRA-adapted LegalGPT model**
* Computes log-probability scores for `chosen` and `rejected` completions
* Counts how often the model scores `chosen` higher than `rejected`
* Reports **preference alignment accuracy**

---

### 🏁 Run It

After training with `train_lora.py`, evaluate like this:

```bash
python scripts/evaluate_preferences.py
```

---

Would you also like:

* A visual demo (e.g., Gradio UI)?
* More advanced metrics like perplexity or BLEU?
* Support for multiple checkpoints to compare versions?

Let me know how far you want to go with this!

