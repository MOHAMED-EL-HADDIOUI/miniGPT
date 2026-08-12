<p align="center">
  <img src="assets/logo.svg" alt="MiniGPT Logo" width="120">
</p>

<h1 align="center">MiniGPT - Professional GPT Implementation</h1>

<p align="center">
  <a href="https://github.com/MOHAMED-EL-HADDIOUI/miniGPT">
    <img src="https://img.shields.io/badge/GitHub-MOHAMED--EL--HADDIOUI/miniGPT-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub">
  </a>
  <a href="https://www.linkedin.com/in/mohamed-el-haddioui-ba8ba8170/">
    <img src="https://img.shields.io/badge/LinkedIn-Mohamed_El_Haddioui-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn">
  </a>
</p>

A professionally organized and engineered implementation of GPT-style transformer language models built for research, experimentation, and production deployment.

## 🏗️ Project Structure

```
miniGPT/
├── configs/                    # Configuration files
│   ├── base.yaml              # Base configuration
│   ├── development.yaml       # Development overrides
│   ├── production.yaml        # Production overrides
│   └── experiments/           # Experiment-specific configs
│
├── notebooks/                 # Jupyter notebooks for exploration
│
├── src/                       # Source code (main package)
│   ├── config/                # Configuration management
│   ├── data/                  # Data processing pipeline
│   ├── model/                 # Model architecture
│   ├── training/              # Training pipeline
│   ├── evaluation/            # Model evaluation
│   ├── inference/             # Model inference
│   ├── utils/                 # Utility functions
│   └── cli/                   # Command line interfaces
│
├── scripts/                   # Utility scripts
│   ├── train.py              # Training script
│   ├── evaluate.py           # Evaluation script
│   ├── serve.py              # Serving script
│   └── analyze.py            # Analysis tools
│
├── tests/                     # Test suite
│   ├── unit/                 # Unit tests
│   ├── integration/          # Integration tests
│   └── benchmarks/           # Performance benchmarks
│
├── experiments/               # Experiment tracking
├── artifacts/                 # Model artifacts and outputs
├── data/                      # Raw and processed data
├── docs/                      # Documentation
├── docker/                    # Docker configurations
├── ci/                        # CI/CD configurations
└── ui/                        # User interfaces
```

## ✨ Key Features

### 🧱 Modular Architecture
- **Component-based design**: Attention, feedforward, normalization, and embedding components
- **Flexible configurations**: Dataclass-based configuration with validation
- **Model factory**: Easy instantiation of different model variants

### 🎛️ Professional Configuration Management
- **Hierarchical configs**: Base → Environment → Override
- **Environment variable support**: Override settings via environment
- **Validation**: Runtime validation of configuration parameters
- **Serialization**: Save/load configurations in YAML/JSON

### 📊 Advanced Logging & Experiment Tracking
- **Structured logging**: JSON-formatted logs for better analysis
- **Multiple backends**: Weights & Biases and TensorBoard support
- **Metrics tracking**: Comprehensive training and validation metrics
- **Experiment management**: Automated experiment tracking and artifact management

### 🔄 Robust Data Pipeline
- **Text preprocessing**: Cleaning, validation, and formatting
- **Tokenizer support**: BPE with customizable vocabularies
- **Sliding window**: Efficient sequence handling
- **Quality control**: Data validation and filtering

### 🚀 Production Ready
- **Mixed precision training**: Automatic mixed precision for faster training
- **Gradient clipping**: Stability during training
- **Checkpoint management**: Automatic saving and resumption
- **Early stopping**: Prevent overfitting

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/MOHAMED-EL-HADDIOUI/miniGPT.git
cd minigpt

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements/dev.txt
```

### Training a Model

```bash
# Train with default configuration
python scripts/train.py --experiment-name my_experiment

# Train with custom configuration
python scripts/train.py --config configs/base.yaml --experiment-name custom_run

# Train with predefined configuration
python scripts/train.py --config-name medium --experiment-name medium_model

# Train with command-line overrides
python scripts/train.py \
    --batch-size 32 \
    --epochs 100 \
    --learning-rate 1e-4 \
    --experiment-name tuned_model
```

### Configuration Options

The model supports multiple configuration options:

**Model Variants:**
- `small`: 128 embed, 4 heads, 4 layers
- `medium`: 256 embed, 8 heads, 6 layers (default)
- `large`: 512 embed, 8 heads, 8 layers
- `research`: Advanced features (RoPE, RMSNorm, SwiGLU)

**Advanced Features:**
- Rotary Positional Embeddings (RoPE)
- RMS Normalization
- SwiGLU feedforward
- Flash Attention (if available)

## 🛠️ Advanced Usage

### Custom Training

```python
from src.config.config_manager import get_config
from src.model.factory import ModelFactory
from src.data.dataset import DatasetFactory
from src.training.trainer import Trainer

# Load configuration
config = get_config(config_name="medium")

# Create model
model = ModelFactory.create_model("minigpt", vocab_size=5000)

# Prepare data
dataset = DatasetFactory.create_from_files([...], tokenizer, max_seq_len=512)

# Create trainer and train
trainer = Trainer(model, train_loader, val_loader, optimizer, config=config)
trainer.train()
```

### Configuration Management

The configuration system supports multiple layers of configuration:

1. **Defaults**: Built-in default values
2. **Config Files**: YAML/JSON files
3. **Predefined Configs**: Named configurations (small, medium, large)
4. **Environment Variables**: `MINIGPT_TRAINING_BATCH_SIZE=32`
5. **Direct Overrides**: Programmatic overrides

### Environment Variables

All configuration parameters can be overridden via environment variables:

```bash
export MINIGPT_TRAINING_BATCH_SIZE=64
export MINIGPT_TRAINING_LEARNING_RATE=2e-5
export MINIGPT_MODEL_EMBED_DIM=512
export MINIGPT_EXPERIMENT_NAME=env_override_run

python scripts/train.py
```

## 📊 Evaluation and Analysis

```bash
# Evaluate a trained model
python scripts/evaluate.py --model-path artifacts/checkpoints/best_model/

# Analyze model architecture
python scripts/analyze.py --model-path artifacts/checkpoints/final_model/
```

## 🐳 Docker Deployment

```bash
# Build Docker image
docker build -t minigpt .

# Run training in container
docker run -v ./data:/app/data -v ./artifacts:/app/artifacts minigpt train

# Serve model
docker run -p 8000:8000 minigpt serve
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run specific test categories
pytest tests/unit/
pytest tests/integration/

# Run with coverage
pytest --cov=src tests/
```

## 🤝 Contributing

We welcome contributions! Please see our [CONTRIBUTING.md](docs/CONTRIBUTING.md) for details.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Inspired by the original GPT papers and implementations
- Built with PyTorch and the amazing open-source ecosystem
- Thank you to the open-source community for making AI accessible to all

---

**Star this repository if you believe in open AI! ⭐**

*The future of AI is open. The future of AI is collaborative. The future of AI belongs to everyone.*