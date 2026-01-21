# TRecViT: A Recurrent Video Transformer (JAX/Flax Implementation)

[![Paper](https://img.shields.io/badge/Paper-TMLR%202025-blue)](https://openreview.net/forum?id=Mmi46Ytb1H)
[![Official Code](https://img.shields.io/badge/Official-Code-green)](https://github.com/google-deepmind/trecvit)

A JAX/Flax implementation of **TRecViT (Temporal Recurrent Video Transformer)** from the paper:

> **TRecViT: A Recurrent Video Transformer**
> Viorica Pătrăucean, Xu Owen He, Joseph Heyward, Chuhan Zhang, Mehdi S. M. Sajjadi, George-Cristian Muraru, Artem Zholus, Mahdi Karami, Ross Goroshin, Yutian Chen, Simon Osindero, João Carreira, Razvan Pascanu
> *Transactions on Machine Learning Research (TMLR), December 2025*
> Google DeepMind

## Architecture Overview

TRecViT is a **causal video model** that combines:
- **Gated Linear Recurrent Units (LRUs)** for temporal processing
- **Vision Transformer (ViT) blocks** for spatial processing

```
┌─────────────────────────────────────────────────────────────┐
│                    TRecViT Architecture                      │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Input Video [B, T, H, W, 3]                                │
│         │                                                    │
│         ▼                                                    │
│  ┌─────────────────┐                                        │
│  │ Patch Embedding │  16×16 patches → [B, T, N, D]         │
│  └────────┬────────┘                                        │
│           │                                                  │
│           ▼                                                  │
│  ┌─────────────────┐                                        │
│  │ + Spatial Pos   │  Learnable [1, 1, N, D]               │
│  └────────┬────────┘                                        │
│           │                                                  │
│           ▼                                                  │
│  ┌─────────────────────────────────────────┐                │
│  │         × L TRecViT Blocks              │                │
│  │  ┌─────────────────────────────────┐   │                │
│  │  │ Gated LRU (Temporal Mixing)     │   │                │
│  │  │ - Process each spatial position │   │                │
│  │  │ - Along temporal dimension      │   │                │
│  │  └───────────────┬─────────────────┘   │                │
│  │                  │                      │                │
│  │  ┌───────────────▼─────────────────┐   │                │
│  │  │ ViT Block (Spatial + Channel)   │   │                │
│  │  │ - Self-attention over space     │   │                │
│  │  │ - MLP for channel mixing        │   │                │
│  │  └─────────────────────────────────┘   │                │
│  └─────────────────────────────────────────┘                │
│           │                                                  │
│           ▼                                                  │
│  Output [B, T, N, D]                                        │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### Key Components

**Gated LRU Block:**
```
Input x [B*N, T, D]
    │
    ├─→ RMSNorm → Linear → GeLU ─────────────────┐
    │                                             │ (element-wise multiply)
    └─→ RMSNorm → Linear → Conv1D(k=4) → LRU ───┘
                                                  │
                                           Linear → Output
                                                  │
                                        + Skip connection
```

**Gated LRU Equations:**
```python
i_t = σ(W_x @ x_t + b_x)           # Input gate
r_t = σ(W_r @ x_t + b_r)           # Recurrence gate
λ_t = σ(λ)^(C·r_t)                 # Gated eigenvalues
h_t = λ_t ⊙ h_{t-1} + √(1-λ_t²) ⊙ (i_t ⊙ x_t)  # State update
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/trecvit-jax.git
cd trecvit-jax

# Install dependencies
pip install -r requirements.txt
```

### Requirements
- JAX >= 0.4.20
- Flax >= 0.8.0
- Optax >= 0.1.7
- NumPy >= 1.24.0
- einops >= 0.7.0
- ml-collections >= 0.1.1

## Usage

### Basic Usage

```python
import jax
import jax.numpy as jnp
from src.trecvit import TRecViT

# Create model
model = TRecViT(
    num_layers=12,
    dim=768,
    num_heads=12,
    patch_size=16
)

# Create dummy video input [B, T, H, W, C]
video = jnp.zeros((2, 16, 224, 224, 3))

# Initialize parameters
key = jax.random.PRNGKey(0)
params = model.init(key, video, train=True)

# Forward pass
output = model.apply(params, video, train=True)
print(f"Output shape: {output.shape}")  # (2, 16, 196, 768)
```

### Video Classification

```python
from src.trecvit import TRecViTForClassification

# Create classification model
model = TRecViTForClassification(
    num_classes=400,  # e.g., Kinetics-400
    num_layers=12,
    dim=768,
    num_heads=12,
    patch_size=16
)

# Initialize and run
params = model.init(key, video, train=True)
logits = model.apply(params, video, train=True)
print(f"Logits shape: {logits.shape}")  # (2, 400)
```

### Running Tests

```bash
python test_model.py
```

### Training (with dummy data)

```bash
python train.py --dry-run
```

## Model Configurations

| Model | Layers | Dim | Heads | Parameters |
|-------|--------|-----|-------|------------|
| TRecViT-S | 12 | 384 | 6 | ~28M |
| TRecViT-B | 12 | 768 | 12 | ~111M |
| TRecViT-L | 24 | 1024 | 16 | ~304M |

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `lambda_min` | 0.6 | Minimum eigenvalue for LRU |
| `lambda_max` | 0.999 | Maximum eigenvalue for LRU |
| `C` | 8 | Gating coefficient |
| `conv_kernel_size` | 4 | Temporal conv kernel size |
| `patch_size` | 16 | Spatial patch size |
| `mlp_ratio` | 4 | MLP expansion ratio |

## Key Features

- **Causal Processing**: Processes videos in a causal manner, suitable for real-time applications
- **Efficient**: O(T) complexity in time (vs O(T²) for full attention)
- **Parallel Training**: Uses associative scan for efficient parallel training
- **Memory Efficient**: ~12× smaller memory footprint than ViViT-L at 32 frames

## Project Structure

```
trecvit-jax/
├── src/
│   ├── __init__.py
│   ├── lru.py           # Gated LRU implementation
│   ├── vit_block.py     # ViT block (attention + MLP)
│   ├── trecvit.py       # Main TRecViT model
│   ├── scan_utils.py    # Parallel scan utilities
│   └── utils.py         # RMSNorm, initializers
├── configs/
│   └── trecvit_b.py     # Model configurations
├── train.py             # Training script
├── test_model.py        # Unit tests
├── requirements.txt
└── README.md
```

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{patraucean2025trecvit,
  title={TRecViT: A Recurrent Video Transformer},
  author={P{\u{a}}tr{\u{a}}ucean, Viorica and He, Xu Owen and Heyward, Joseph and Zhang, Chuhan and Sajjadi, Mehdi S. M. and Muraru, George-Cristian and Zholus, Artem and Karami, Mahdi and Goroshin, Ross and Chen, Yutian and Osindero, Simon and Carreira, Jo{\~a}o and Pascanu, Razvan},
  journal={Transactions on Machine Learning Research},
  year={2025},
  url={https://openreview.net/forum?id=Mmi46Ytb1H}
}
```

## Acknowledgments

This implementation is based on the paper by Google DeepMind. For the official implementation, see [google-deepmind/trecvit](https://github.com/google-deepmind/trecvit).

## License

This project is released under the MIT License.
