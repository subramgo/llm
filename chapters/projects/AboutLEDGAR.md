Certainly! Here's a concise summary of the **LEDGAR dataset**, which is part of the [LexGLUE benchmark](https://huggingface.co/datasets/lex_glue):

---

## 📄 **LEDGAR Dataset Summary**

### 🏷️ Full Name:

**LEDGAR** – *LEgal clause Dataset for Generalizable clause ARgument classification*

---

### 🧾 Description:

LEDGAR is a **large-scale legal clause classification dataset** extracted from real-world **commercial contracts**. Each clause is a short snippet of legal text, and the task is to classify it into a predefined category such as *Confidentiality*, *Governing Law*, or *Limitation of Liability*.

---

### 🎯 Task Type:

* **Multi-class classification** of legal contract clauses
* Used for **legal NLP**, clause extraction, contract analysis, and fine-tuning LLMs for domain-specific legal understanding

---

### 📦 Dataset Size:

| Split      | # Examples |
| ---------- | ---------- |
| Train      | \~60,000   |
| Validation | \~7,000    |
| Test       | \~7,000    |

---

### 🧠 Labels:

* **100 most frequent clause types** in contracts (original dataset has more than 12,000 clause types, but LEDGAR is filtered to 100 for practicality and balance).
* Example labels:

  * `Confidentiality`
  * `Governing_Law`
  * `Indemnity`
  * `Term_and_Termination`
  * `Limitation_of_Liability`
  * `Assignment`
  * `Dispute_Resolution`

These labels are available directly from the dataset using:

```python
dataset["train"].features["label"].names
```

---

### 🔤 Input Format:

* `text`: A clause from a legal contract (string)
* `label`: An integer (0–99), corresponding to one of 100 clause categories

Example:

```json
{
  "text": "This agreement shall be governed by the laws of the State of New York.",
  "label": 12  # corresponds to "Governing_Law"
}
```

---

### 📚 Source:

* Clauses are scraped and processed from **publicly available contracts** in the **EDGAR** database (hence the name "LEDGAR").

---

### 🛠️ Common Use Cases:

* Fine-tuning LLMs (e.g., GPT-2, BERT, RoBERTa) for:

  * Clause classification
  * Contract analysis tools
  * Legal document search
  * Clause-type tagging or extraction

---

### 🔗 Hugging Face Access:

```python
from datasets import load_dataset
dataset = load_dataset("lex_glue", "ledgar")
```

---

Would you like:

* A sample visualization (e.g., label distribution)?
* Evaluation code for clause classification?
* Training setup for multi-label extension (if needed)?
