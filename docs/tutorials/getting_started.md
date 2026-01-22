# Getting Started with MiniGPT

Welcome to MiniGPT! This tutorial will guide you through setting up, training, and using your first language model.

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/minigpt.git
cd minigpt

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements/dev.txt
```

### 2. Run the Demo

```bash
python examples/quick_start.py
```

This will show you the basic components and model architecture without training.

## 📚 Detailed Tutorial

### Setting Up Your Data

1. **Create data directory:**
```bash
mkdir -p data/my_dataset
```

2. **Add your text files:**
```bash
# Add .txt files to your data directory
cp my_texts/*.txt data/my_dataset/
```

3. **Supported formats:**
- Plain text files (.txt)
- UTF-8 encoding recommended
- One document per file or multiple documents separated by newlines

### Training Your First Model

#### Method 1: Simple Training
```bash
python scripts/train.py --experiment-name my_first_model
```

#### Method 2: Advanced Training with Configuration
```bash
python scripts/train.py \
    --config-name medium \
    --data-folder data/my_dataset \
    --batch-size 16 \
    --epochs 100 \
    --learning-rate 1e-4 \
    --experiment-name advanced_model
```

#### Method 3: Environment-Based Configuration
```bash
export MINIGPT_TRAINING_BATCH_SIZE=32
export MINIGPT_TRAINING_LEARNING_RATE=2e-5
export MINIGPT_TRAINING_EPOCHS=200
python scripts/train.py --experiment-name env_configured_model
```

### Monitoring Training

#### TensorBoard
```bash
tensorboard --logdir artifacts/tensorboard/
```

#### Weights & Biases (if enabled)
```bash
python scripts/train.py --use-wandb --experiment-name tracked_model
```

### Evaluating Your Model

```bash
python scripts/evaluate.py \
    --model-path artifacts/checkpoints/best_model/ \
    --data-folder data/validation_data/ \
    --run-benchmarks
```

### Generating Text

After training, you can generate text:

```python
import torch
from src.model.factory import ModelFactory
from src.data.dataset import TokenizerBuilder

# Load model and tokenizer
tokenizer = TokenizerBuilder.load_tokenizer("artifacts/checkpoints/final_model/tokenizer.json")
model = ModelFactory.create_model("minigpt", vocab_size=tokenizer.get_vocab_size())

# Load checkpoint
checkpoint = torch.load("artifacts/checkpoints/final_model/pytorch_model.bin")
model.load_state_dict(checkpoint)

# Generate text
model.eval()
prompt = "The future of artificial intelligence"
encoded = tokenizer.encode(prompt)
input_ids = torch.tensor([encoded.ids])

with torch.no_grad():
    generated = model.generate(
        input_ids,
        max_new_tokens=100,
        temperature=0.8,
        do_sample=True
    )

result = tokenizer.decode(generated[0].tolist())
print(result)
```

## 🛠️ Configuration Guide

### Understanding Configuration Levels

MiniGPT supports hierarchical configuration:

1. **Base Configuration**: Built-in defaults
2. **Predefined Configs**: Small/Medium/Large/Research presets
3. **Config Files**: YAML/JSON files
4. **Environment Variables**: `MINIGPT_*` variables
5. **Command Line**: Direct overrides

### Common Configuration Patterns

#### Research Configuration
```bash
python scripts/train.py --config-name research --experiment-name research_run
```

#### Production Configuration
```bash
python scripts/train.py \
    --config configs/production.yaml \
    --experiment-name production_model \
    --use-wandb
```

#### Custom Configuration File
Create `configs/custom.yaml`:
```yaml
model:
  embed_dim: 384
  num_heads: 6
  num_layers: 8
  max_seq_len: 512

training:
  batch_size: 24
  epochs: 150
  learning_rate: 1.5e-4

data:
  tokenizer_vocab_size: 8000
```

Then use:
```bash
python scripts/train.py --config configs/custom.yaml --experiment-name custom_run
```

## 🔧 Advanced Topics

### Model Variants

MiniGPT supports various architectural variants:

```python
from src.model.factory import create_minigpt_with_rope, create_minigpt_with_rmsnorm

# Model with Rotary Positional Embeddings
model_rope = create_minigpt_with_rope(vocab_size=5000)

# Model with RMS Normalization
model_rms = create_minigpt_with_rmsnorm(vocab_size=5000)

# Model with SwiGLU feedforward
from src.model.factory import create_minigpt_with_swiglu
model_swiglu = create_minigpt_with_swiglu(vocab_size=5000)
```

### Custom Training Loop

```python
from src.training.trainer import Trainer
from torch.optim import AdamW

# Create custom trainer
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=AdamW(model.parameters(), lr=1e-4),
    config=custom_config
)

# Add custom callbacks
class CustomCallback:
    def on_epoch_end(self, trainer, epoch, train_metrics, val_metrics):
        print(f"Custom callback: Epoch {epoch} completed")

trainer.callbacks.add_callback(CustomCallback())
trainer.train()
```

### Data Preprocessing Pipeline

```python
from src.data.dataset import DataProcessor, DatasetFactory

# Preprocess your texts
texts = ["Your text data here..."]
cleaned_texts = [DataProcessor.clean_text(text) for text in texts]

# Filter by quality
filtered_texts = [
    text for text in cleaned_texts 
    if DataProcessor.filter_text(text, min_length=50)
]

# Create dataset
dataset = DatasetFactory.create_from_files(
    file_paths=["data/file1.txt", "data/file2.txt"],
    tokenizer=my_tokenizer,
    max_seq_len=512,
    preprocessing_fn=DataProcessor.clean_text
)
```

## 📊 Best Practices

### Data Preparation
- **Quality over Quantity**: Clean, well-formatted data beats large amounts of messy data
- **Diverse Sources**: Mix different types of text for better generalization
- **Appropriate Length**: Match sequence length to your use case

### Training Tips
- **Start Small**: Begin with smaller models to iterate quickly
- **Monitor Metrics**: Watch loss curves and validation metrics
- **Early Stopping**: Use validation loss to prevent overfitting
- **Learning Rate Scheduling**: Cosine annealing often works well

### Evaluation Strategy
- **Multiple Metrics**: Don't rely on just one metric
- **Human Evaluation**: For subjective quality, human judgment is crucial
- **Task-Specific Tests**: Evaluate on your actual use case

## 🤝 Troubleshooting

### Common Issues

#### CUDA Out of Memory
```bash
# Reduce batch size
--batch-size 8

# Use gradient accumulation
--gradient-accumulation-steps 2
```

#### Poor Convergence
```bash
# Adjust learning rate
--learning-rate 5e-5

# Try different optimizers
--optimizer adam
```

#### Slow Training
```bash
# Use mixed precision
--use-amp

# Increase num_workers
--num-workers 4
```

### Getting Help

- Check the [API Documentation](../api/README.md)
- Review existing [configuration examples](../../configs/)
- Look at [test cases](../../tests/) for usage examples
- Open an issue on GitHub for bugs or feature requests

## 🎯 Next Steps

1. **Experiment with different model sizes**
2. **Try various training configurations**
3. **Implement custom evaluation metrics**
4. **Add your own model variants**
5. **Contribute improvements back to the project**

Happy modeling! 🚀