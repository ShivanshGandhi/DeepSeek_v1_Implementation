# DeepSeek Mini

A lightweight transformer language model built from scratch in PyTorch, inspired by the DeepSeek V1 architecture. Designed to train on consumer hardware (Apple M4 16GB).

---

## Architecture

The model follows the DeepSeek V1 architecture with the following components:

- **Embedding** — token ID lookup table mapping vocab to hidden dim
- **RMSNorm** — pre-normalization before attention and FFN in each block
- **Causal Self Attention** — multi-head attention with RoPE positional encoding and causal masking
- **SwiGLU FFN** — gated feedforward network with SiLU activation
- **Transformer Blocks** — stacked N times with residual connections
- **LM Head** — final linear projection to vocab size (weight tied to embedding)

### Model Config

| Hyperparameter | Value |
|---|---|
| Hidden Dim | 384 |
| Max Sequence Length | 1024 |
| Attention Heads | 12 |
| Head Dim | 32 |
| Transformer Layers | 10 |
| FFN Dim | 1024 (8/3 × hidden_dim) |
| Vocab Size | 100277 |
| Positional Encoding | RoPE (base 10000) |
| Normalization | RMSNorm (ε = 1e-8) |
| Activation | SwiGLU |

### Parameter Count

Approximately **40M parameters**.

---

## Training

### Dataset

Trained on a subset of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) — a high quality English web dataset filtered for educational content.

- Total tokens: ~800M (Chinchilla optimal for 40M param model)
- Train split: 95% (~760M tokens)
- Val split: 5% (~40M tokens)
- Tokenizer: tiktoken `cl100k_base` (vocab size 100277)
- Documents separated by `<|endoftext|>` token

### Training Config

| Hyperparameter | Value |
|---|---|
| Batch Size | 4 |
| Gradient Accumulation Steps | 4 |
| Effective Batch Size | 16 sequences |
| Tokens per Step | 16 × 1024 = 16,384 |
| Learning Rate | 3e-4 |
| LR Schedule | Linear warmup + Cosine decay |
| Warmup Steps | 200 |
| Max Steps | 3000 |
| Weight Decay | 0.1 |
| Gradient Clip | 1.0 |
| Optimizer | AdamW (β1=0.9, β2=0.95) |
| Validate Every | 500 steps |
| Save Every | 500 steps |

### LR Schedule

Linear warmup from 0 to `lr` over 200 steps, followed by cosine decay to `0.1 × lr` by the end of training.

### Hardware

Trained on Apple M4 16GB unified memory using PyTorch MPS backend.

---

## Project Structure

```
.
├── model.py            # RMSNorm, RoPE, Attention, SwiGLU, TransformerBlock, DeepSeek
├── main.py             # training loop, scheduler, checkpointing
├── dataset_creation.py # tokenize_and_save, DeepSeekDataset, DataLoader
├── config.py           # DeepSeekConfig dataclass
├── train.bin           # tokenized training data
├── val.bin             # tokenized validation data
└── checkpoints/        # saved model checkpoints
```

---

## Setup

```bash
pip install torch tiktoken datasets numpy
```

---

## Usage

### Tokenize and prepare data

```python
from data import tokenize_and_save
import tiktoken
from datasets import load_dataset

enc = tiktoken.get_encoding("cl100k_base")
dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
tokenize_and_save(dataset, enc, total_tokens=800_000_000)
```

### Train

```python
from config import DeepSeekConfig
from model import DeepSeek
from train import train
from data import DeepSeekDataset
from torch.utils.data import DataLoader
import torch

config = DeepSeekConfig()
device = "mps" if torch.backends.mps.is_available() else "cpu"

model = DeepSeek(config).to(device)

train_loader = DataLoader(DeepSeekDataset("train.bin", config.max_seq_len), batch_size=config.batch_size, shuffle=True, num_workers=0)
val_loader   = DataLoader(DeepSeekDataset("val.bin",   config.max_seq_len), batch_size=config.batch_size, shuffle=False, num_workers=0)

train(model, train_loader, val_loader, config, device)
```

### Load checkpoint and generate

```python
checkpoint = torch.load("checkpoint_3000.pt", map_location=device)
model.load_state_dict(checkpoint["model"])
model.eval()

import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
tokens = enc.encode("Once upon a time")
x = torch.tensor(tokens).unsqueeze(0).to(device)

with torch.no_grad():
    for _ in range(100):
        logits = model(x)
        next_token = logits[0, -1, :].argmax()
        x = torch.cat([x, next_token.unsqueeze(0).unsqueeze(0)], dim=1)

print(enc.decode(x[0].tolist()))
```

---

## References

- [DeepSeek V1 Paper](https://arxiv.org/abs/2401.02954)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [Chinchilla Scaling Laws](https://arxiv.org/abs/2203.15556)
- [SwiGLU Activation](https://arxiv.org/abs/2002.05202)
- [FineWeb-Edu Dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)