## Description

Tugas 2 Pemrosesan Bahasa Alami 2025

| Nama | NIM |
|--|--|
| Mahsa Quereda Bahjah | 22/503299/TK/54984 |

## Dependensi

NumPy saja:

```bash
pip install numpy
```

## Cara Menjalankan

### 1. Test Transformer

```bash
python transformer.py
```

Output: forward pass test, causal masking verification, dan parameter count.

### 2. Demo Lengkap

```bash
python demo.py
```

Output:
- Forward pass dengan top-5 predictions
- Weight-tying comparison (parameter reduction)

## File

- `transformer.py` - Implementasi GPT model lengkap
- `demo.py` - Demo script dengan 2 bagian (quick test + weight-tying)

## Komponen

- Token embeddings & positional encoding
- Multi-head self-attention dengan causal masking
- Feed-forward networks (GELU/ReLU)
- Layer normalization & residual connections
- Weight tying

## Contoh Penggunaan

```python
from transformer import GPTModel
import numpy as np

model = GPTModel(
    vocab_size=100,
    d_model=256,
    num_layers=2,
    num_heads=8,
    d_ff=1024
)

token_ids = np.array([[1, 2, 3, 4, 5]])
outputs = model.forward(token_ids)

logits = outputs['logits']  # [1, 5, 100]
probs = outputs['next_token_probs']  # [1, 100]
```
