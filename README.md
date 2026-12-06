# Neural Networks From Scratch

A collection of deep learning implementations built from first principles using PyTorch. This repository documents my journey from understanding basic automatic differentiation to implementing a full GPT-style transformer architecture.

## 🎯 Overview

This project contains educational implementations of neural networks and language models, progressively building up from foundational concepts to modern architectures:

1. **Micrograd** - Minimal autograd engine
2. **Makemore** - Character-level language models
3. **MinGPT** - Transformer-based text generation

All implementations are created from scratch to deeply understand the underlying mechanics of neural networks and language models.

## 📚 Project Structure

```
├── Micrograd/                          # Autograd engine & backpropagation
│   ├── Micrograd_from_scratch.ipynb   # Building automatic differentiation
│   ├── Demo.ipynb                     # Demo examples
│   └── Practice_micrograd.ipynb       # Practice exercises
│
├── Intro to Language model - Building makemore/
│   ├── Building_makemore.ipynb        # Bigram character-level models
│   └── names.txt                      # Training data (names dataset)
│
├── Makemore MLP/                      # Multi-layer Perceptron approach
│   ├── makemore MLP.ipynb            # MLP for name generation
│   └── names.txt                      # Training data
│
└── Min GPT dev/                       # GPT implementation
    ├── gpt.py                         # Full GPT model with attention
    ├── biagram.py                     # Simple bigram baseline
    ├── v2.py                          # Alternative implementation
    ├── Min GPT dev.ipynb              # Development notebook
    └── input.txt                      # Shakespeare text dataset
```

## 🧠 Implementations

### 1. Micrograd
A minimal automatic differentiation engine that powers neural networks. Implements:
- Value objects with gradient tracking
- Backward propagation through computational graphs
- Basic neural network building blocks

**Key Concepts**: Autograd, backpropagation, computational graphs

### 2. Makemore - Bigram Models
Character-level language model for generating names:
- Learns statistical patterns in name datasets
- Implements bigram (two-character) language modeling
- Simple probabilistic approach to text generation

**Key Concepts**: Language modeling, bigrams, probability distributions

### 3. Makemore - MLP
Multi-layer perceptron approach to character prediction:
- Uses embeddings and context windows (block_size=3)
- Feedforward neural network architecture
- Character-level prediction with learned representations

**Key Concepts**: Embeddings, context windows, feedforward networks

### 4. MinGPT
Full transformer implementation for text generation:
- Multi-head self-attention mechanism
- Positional embeddings
- Layer normalization and residual connections
- Trained on Shakespeare text
- **Architecture**: 6 layers, 6 heads, 384 embedding dimensions

**Key Concepts**: Transformers, attention, positional encoding, residual connections

## 🚀 Getting Started

### Prerequisites
- Python 3.12+
- PyTorch 2.13+
- Jupyter Notebook/Lab

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/neural-networks-from-scratch.git
cd neural-networks-from-scratch
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
# Or using uv:
uv sync
```

### Running the Code

**Jupyter Notebooks:**
```bash
jupyter lab
```
Then navigate to any `.ipynb` file to explore the implementations.

**Python Scripts:**
```bash
# Run the bigram model
python "Min GPT dev/biagram.py"

# Run the full GPT model
python "Min GPT dev/gpt.py"
```

## 📊 Model Details

### MinGPT Hyperparameters
```python
batch_size = 64
block_size = 256        # Context length
n_embd = 384           # Embedding dimensions
n_head = 6             # Number of attention heads
n_layer = 6            # Number of transformer blocks
dropout = 0.2
learning_rate = 3e-4
max_iters = 5000
```

## 🎓 Learning Path

The projects are structured to build upon each other:

1. **Start with Micrograd** - Understand how gradients flow through networks
2. **Move to Bigram Models** - Learn basic language modeling concepts
3. **Explore MLP** - Add neural network complexity
4. **Study MinGPT** - Master transformer architecture

## 📖 Key Learnings

- **Autograd Engine**: How automatic differentiation enables neural network training
- **Language Modeling**: Predicting next characters/tokens based on context
- **Attention Mechanism**: How transformers attend to different parts of input
- **Training Dynamics**: Loss curves, overfitting, train/val splits
- **Text Generation**: Sampling strategies and temperature control

## 🛠️ Technologies Used

- **PyTorch** - Deep learning framework
- **NumPy** - Numerical computations
- **Matplotlib** - Visualization
- **Jupyter** - Interactive development
- **UV** - Fast Python package manager

## 📝 Sample Outputs

The MinGPT model generates Shakespeare-style text after training:
```
DUKE OF YORK:
Thou shalt not be so stern and terrible
To those that do offend in my thoughts...
```

The Makemore models generate plausible names:
```
emma, olivia, charlotte, amelia, isabella...
```

## 🤝 Acknowledgments

These implementations are inspired by educational content from:
- Andrej Karpathy's "Neural Networks: Zero to Hero" series
- The original GPT paper architecture
- PyTorch official tutorials

## 📄 License

This project is open source and available for educational purposes.

## 🔗 Resources

- [Micrograd by Andrej Karpathy](https://github.com/karpathy/micrograd)
- [MinGPT by Andrej Karpathy](https://github.com/karpathy/minGPT)
- [Attention Is All You Need (Original Transformer Paper)](https://arxiv.org/abs/1706.03762)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

## 🚧 Future Improvements

- [ ] Add proper model checkpointing
- [ ] Implement better text generation sampling strategies
- [ ] Add visualization of attention weights
- [ ] Experiment with different architectures
- [ ] Add pre-trained model weights
- [ ] Implement evaluation metrics (perplexity, etc.)

---

**Note**: This is an educational project focused on understanding deep learning fundamentals. The implementations prioritize clarity over production-level optimizations.
