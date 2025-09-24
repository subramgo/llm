Great! Let's go ahead and build a **LegalGPT** mini-repo for training with **multi-GPU support**. We’ll use **PyTorch** for the model, **Hugging Face Transformers** for tokenization and pre-trained models, and **`torch.nn.DataParallel`** or **`torch.distributed`** for multi-GPU training.

I'll guide you through the structure and the necessary code. Here's what we'll cover:

1. **Repo Structure**
2. **Model Definition**
3. **Dataset Preparation**
4. **Multi-GPU Training Setup**
5. **Inference Example**

Let's break it down.

---

### 1. Repo Structure

```
legalGPT-mini-repo/
│
├── data/
│   └── README.md                   # Data details (can mention CUAD or EURLEX)
│
├── legalgpt/
│   ├── __init__.py
│   ├── model.py                    # LegalGPT model definition
│   ├── trainer.py                  # Training loop
│   └── utils.py                    # Utility functions (e.g., data loading, evaluation)
│
├── run_training.py                 # Main entry point for training
├── requirements.txt                # Python dependencies
└── README.md                       # Repo description and usage instructions
```

---

### 2. **Model Definition (`legalgpt/model.py`)**

Here, we’ll define the **LegalGPT** architecture, a small transformer model fine-tuned for legal document analysis.

```python
import torch
import torch.nn as nn
from transformers import AutoTokenizer

class LegalGPT(nn.Module):
    def __init__(self, vocab_size, d_model=384, nhead=6, num_layers=6):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead), num_layers
        )
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(1, 0, 2)  # Transformer expects (T, B, D)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # (B, T, D)
        return self.linear(x)

# Create an instance of the model
def create_model(vocab_size):
    return LegalGPT(vocab_size)
```

---

### 3. **Dataset Preparation (`legalgpt/utils.py`)**

This script will load and preprocess the dataset. Here, we assume you're using a legal dataset like **CUAD**.

```python
from datasets import load_dataset
from transformers import AutoTokenizer
import torch

def load_and_tokenize_data():
    # Load dataset (use CUAD as an example)
    dataset = load_dataset("lex_glue", "cuad")
    
    # Initialize tokenizer (use GPT-2 tokenizer for simplicity)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token  # GPT2 has no pad token
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512)
    
    # Tokenize the dataset
    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    
    # Set format for PyTorch
    tokenized_dataset.set_format("torch", columns=["input_ids"])
    
    return tokenized_dataset, tokenizer

def get_dataloaders(tokenized_dataset, batch_size=16):
    from torch.utils.data import DataLoader
    train_loader = DataLoader(tokenized_dataset["train"], batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(tokenized_dataset["validation"], batch_size=batch_size)
    return train_loader, eval_loader
```

---

### 4. **Multi-GPU Training Setup (`legalgpt/trainer.py`)**

To enable **multi-GPU training**, we'll use **`DataParallel`** or **`torch.distributed`**. For simplicity, I'll show `DataParallel` first. If you want to scale to a more advanced setup, you can switch to `torch.distributed`.

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm
import os

def train(model, train_loader, eval_loader, tokenizer, device, num_epochs=3, lr=5e-5):
    model = nn.DataParallel(model)  # Use multi-GPU (DataParallel)
    model.to(device)

    optimizer = Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    for epoch in range(num_epochs):
        model.train()
        loop = tqdm(train_loader, leave=True)
        
        total_loss = 0
        for batch in loop:
            inputs = batch["input_ids"].to(device)
            targets = inputs.clone()
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.view(-1, tokenizer.vocab_size), targets.view(-1))
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            loop.set_description(f"Epoch {epoch+1}")
            loop.set_postfix(loss=total_loss / len(train_loader))

        # Evaluate the model after each epoch
        evaluate(model, eval_loader, criterion, device, tokenizer)

def evaluate(model, eval_loader, criterion, device, tokenizer):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in eval_loader:
            inputs = batch["input_ids"].to(device)
            targets = inputs.clone()
            
            outputs = model(inputs)
            loss = criterion(outputs.view(-1, tokenizer.vocab_size), targets.view(-1))
            total_loss += loss.item()

    print(f"Validation Loss: {total_loss / len(eval_loader)}")
```

---

### 5. **Training Script (`run_training.py`)**

This script will serve as the entry point for training. It will load the data, initialize the model, and call the training functions.

```python
import torch
from legalgpt.utils import load_and_tokenize_data, get_dataloaders
from legalgpt.model import create_model
from legalgpt.trainer import train

def main():
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load data
    tokenized_dataset, tokenizer = load_and_tokenize_data()
    train_loader, eval_loader = get_dataloaders(tokenized_dataset)
    
    # Create model
    model = create_model(vocab_size=tokenizer.vocab_size)
    
    # Train the model
    train(model, train_loader, eval_loader, tokenizer, device)

if __name__ == "__main__":
    main()
```

---

### 6. **Requirements (`requirements.txt`)**

Ensure to include all dependencies:

```
torch>=2.0.0
transformers>=4.0.0
datasets>=2.0.0
tqdm
```

---

### 7. **Optional: Inference Code**

You can include inference code in `legalgpt/inference.py`.

```python
from transformers import AutoTokenizer
import torch
from legalgpt.model import create_model

def generate_text(prompt, model, tokenizer, device, max_length=50):
    model.eval()
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    
    generated = input_ids
    for _ in range(max_length):
        outputs = model(generated)
        next_token_logits = outputs[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)
        generated = torch.cat((generated, next_token), dim=1)
    
    return tokenizer.decode(generated[0])

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = create_model(vocab_size=tokenizer.vocab_size)
    model.load_state_dict(torch.load("model.pt"))
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    
    prompt = "This agreement made on"
    print(generate_text(prompt, model, tokenizer, device="cuda"))
```

---

### 8. **README.md**

Include a **README** for instructions, e.g.:

````markdown
# LegalGPT Mini Repo

This is a small, domain-specific transformer model trained on legal data for tasks like contract analysis, clause extraction, and legal Q&A.

## Setup

1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
````

3. **Training**: To start training on multiple GPUs:

   ```bash
   python run_training.py
   ```

4. **Inference**: To generate text from the trained model:

   ```bash
   python legalgpt/inference.py
   ```

## Dataset

This repo uses the CUAD dataset for contract understanding tasks.

## License

MIT License

````

---

### 9. **Running on Multiple GPUs**

To use **multi-GPU** (using `DataParallel`), simply ensure that you have multiple GPUs available and PyTorch will handle distributing the workload. You can use **NVIDIA's `nvidia-smi`** to verify GPU usage.

```bash
nvidia-smi
````

Then run:

```bash
python run_training.py
```

---

## Summary of the Repo:

* **Model**: LegalGPT, a transformer-based model for legal domain tasks.
* **Data**: CUAD or other legal corpora.
* **Training**: Multi-GPU training using `torch.nn.DataParallel`.
* **Inference**: Text generation based on trained model.
* **Structure**: Modular code (model, training, data handling, and inference).

Let me know if you'd like further details or help with deploying it!

