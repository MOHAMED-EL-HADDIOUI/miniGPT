# MiniGPT API Documentation

This document provides comprehensive API documentation for the MiniGPT project.

## Table of Contents
- [Model Components](#model-components)
- [Configuration System](#configuration-system)
- [Training Infrastructure](#training-infrastructure)
- [Data Pipeline](#data-pipeline)
- [Evaluation Tools](#evaluation-tools)
- [Utilities](#utilities)

## Model Components

### Attention Components
Located in `src/model/components/attention.py`

#### MultiHeadSelfAttention
```python
class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        use_rope: bool = False,
        use_flash_attention: bool = False,
        bias: bool = True,
    )
```

**Parameters:**
- `embed_dim`: Dimension of input embeddings
- `num_heads`: Number of attention heads
- `dropout`: Dropout rate for output
- `attention_dropout`: Dropout rate for attention weights
- `use_rope`: Whether to use Rotary Positional Embeddings
- `use_flash_attention`: Whether to use Flash Attention
- `bias`: Whether to use bias in linear projections

**Methods:**
- `forward(x, attention_mask=None, use_causal_mask=True)` → torch.Tensor

#### RotaryEmbedding
```python
class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 512)
```

### Feedforward Components
Located in `src/model/components/feedforward.py`

#### FeedForward
```python
class FeedForward(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        dropout: float = 0.1,
        expansion_factor: int = 4,
        activation: str = "gelu",
        bias: bool = True,
    )
```

#### SwiGLU
```python
class SwiGLU(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        dropout: float = 0.1,
        expansion_factor: int = 2,
        bias: bool = True,
    )
```

### Normalization Components
Located in `src/model/components/normalization.py`

#### LayerNorm
```python
class LayerNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5, elementwise_affine: bool = True)
```

#### RMSNorm
```python
class RMSNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5, elementwise_affine: bool = True)
```

### Embedding Components
Located in `src/model/components/embeddings.py`

#### TokenEmbedding
```python
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, padding_idx: Optional[int] = None)
```

#### CombinedEmbedding
```python
class CombinedEmbedding(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        max_seq_len: int,
        num_segments: int = 2,
        use_learned_positional: bool = True,
        use_segment: bool = False,
        dropout: float = 0.1,
        padding_idx: Optional[int] = None,
    )
```

### Main Model Architecture
Located in `src/model/architectures/minigpt.py`

#### MiniGPT
```python
class MiniGPT(nn.Module):
    def __init__(self, config: MiniGPTConfig)
```

**Methods:**
- `forward(input_ids, attention_mask=None, labels=None, return_dict=True)` → Dict[str, torch.Tensor]
- `generate(input_ids, max_new_tokens, temperature=1.0, ...)` → torch.Tensor
- `get_num_parameters(only_trainable=False)` → int
- `estimate_flops(seq_len)` → int
- `save_pretrained(save_directory)` → None
- `from_pretrained(model_path)` → MiniGPT

#### MiniGPTConfig
```python
@dataclass
class MiniGPTConfig:
    vocab_size: int = 5000
    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 6
    max_seq_len: int = 512
    # ... other parameters
```

### Model Factory
Located in `src/model/factory.py`

#### ModelFactory
```python
class ModelFactory:
    @classmethod
    def create_model(
        cls,
        model_type: str,
        config: Optional[Any] = None,
        **kwargs
    ) -> nn.Module
```

## Configuration System

### Configuration Schemas
Located in `src/config/schemas.py`

#### Config Classes
- `ModelConfig`: Model architecture configuration
- `TrainingConfig`: Training hyperparameters
- `DataConfig`: Data processing settings
- `InferenceConfig`: Generation settings
- `ExperimentConfig`: Experiment tracking settings
- `Config`: Main configuration class combining all

#### Predefined Configurations
- `"small"`: Small model (128 embed, 4 heads, 4 layers)
- `"medium"`: Medium model (256 embed, 8 heads, 6 layers)
- `"large"`: Large model (512 embed, 8 heads, 8 layers)
- `"research"`: Advanced features (RoPE, RMSNorm, SwiGLU)

### Configuration Manager
Located in `src/config/config_manager.py`

#### ConfigManager
```python
class ConfigManager:
    def load_config(
        self,
        config_path: Optional[str] = None,
        config_name: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
        env_prefix: str = "MINIGPT_"
    ) -> Config
```

## Training Infrastructure

### Trainer
Located in `src/training/trainer.py`

#### Trainer
```python
class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        config: TrainingConfig = None,
        tokenizer: Optional[Any] = None,
        callbacks: Optional[list] = None,
    )
```

**Methods:**
- `train()` → None: Main training loop
- `_train_epoch(epoch)` → Dict[str, float]: Train single epoch
- `_validate_epoch(epoch)` → Dict[str, float]: Validate single epoch
- `evaluate()` → Dict[str, float]: Full evaluation
- `load_checkpoint(checkpoint_path)` → None
- `save_checkpoint(path)` → None
- `get_training_stats()` → Dict[str, Any]

## Data Pipeline

### Dataset Classes
Located in `src/data/dataset.py`

#### TextDataset
```python
class TextDataset(Dataset):
    def __init__(
        self,
        data: torch.Tensor,
        max_seq_len: int,
        stride: Optional[int] = None,
        min_seq_len: int = 10,
        validate_sequences: bool = True,
        vocab_size: Optional[int] = None,
    )
```

#### PreprocessedTextDataset
```python
class PreprocessedTextDataset(Dataset):
    def __init__(
        self,
        texts: List[str],
        tokenizer: Tokenizer,
        max_seq_len: int,
        stride: Optional[int] = None,
        preprocessing_fn: Optional[callable] = None,
        return_attention_mask: bool = True,
    )
```

### Data Processing Utilities
#### DataProcessor
```python
class DataProcessor:
    @staticmethod
    def clean_text(text: str) -> str
    @staticmethod
    def filter_text(text: str, min_length: int = 10, max_length: int = 10000) -> bool
    @staticmethod
    def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]
```

### Tokenizer Utilities
#### TokenizerBuilder
```python
class TokenizerBuilder:
    @staticmethod
    def create_bpe_tokenizer(
        vocab_size: int = 5000,
        min_frequency: int = 2,
        special_tokens: Optional[List[str]] = None,
    ) -> Tokenizer
    @staticmethod
    def train_tokenizer(
        texts: List[str],
        tokenizer: Tokenizer,
        output_path: str,
    ) -> Tokenizer
```

## Evaluation Tools

### Metrics
Located in `src/evaluation/metrics.py`

#### TextGenerationMetrics
```python
class TextGenerationMetrics:
    def __init__(self, tokenizer=None, device: str = "cpu")
    def calculate_perplexity(self, model, dataloader, max_batches: Optional[int] = None) -> float
    def calculate_bleu_score(self, references, candidates, max_n: int = 4) -> Dict[str, float]
    def calculate_rouge_scores(self, references, candidates) -> Dict[str, Dict[str, float]]
    def calculate_diversity_metrics(self, texts: List[str]) -> Dict[str, float]
    def calculate_coherence_metrics(self, texts: List[str]) -> Dict[str, float]
    def evaluate_generation_quality(self, references, candidates, calculate_all: bool = True) -> Dict[str, Any]
```

#### ModelBenchmark
```python
class ModelBenchmark:
    def __init__(self, device: str = "cpu")
    def benchmark_inference_speed(self, model, input_lengths, batch_sizes, num_iterations) -> Dict[str, Any]
    def benchmark_memory_usage(self, model, input_length, batch_size) -> Dict[str, float]
    def benchmark_generation_speed(self, model, prompt_length, max_new_tokens, batch_size, num_iterations) -> Dict[str, Any]
```

### Benchmarking Suite
Located in `src/evaluation/benchmark.py`

#### ComprehensiveBenchmark
```python
class ComprehensiveBenchmark:
    def __init__(self, model, tokenizer=None, device: str = "cpu")
    def run_complete_benchmark(
        self,
        test_data: Optional[Dict] = None,
        reference_texts: Optional[List[str]] = None,
        candidate_texts: Optional[List[str]] = None,
        run_all_tests: bool = True,
        output_path: Optional[str] = None
    ) -> Dict[str, Any]
```

## Utilities

### Logging Utilities
Located in `src/utils/logging_utils.py`

#### StructuredLogger
```python
class StructuredLogger:
    def __init__(self, name: str, log_file: Optional[str] = None, level: str = "INFO")
    def info(self, message: str, **kwargs) -> None
    def warning(self, message: str, **kwargs) -> None
    def error(self, message: str, **kwargs) -> None
    def debug(self, message: str, **kwargs) -> None
    def exception(self, message: str, **kwargs) -> None
```

#### TrainingLogger
```python
class TrainingLogger:
    def __init__(
        self,
        experiment_name: str,
        config: Optional[Dict[str, Any]] = None,
        log_every: int = 100,
        use_wandb: bool = False,
        use_tensorboard: bool = False,
    )
    def log_step(self, loss: float, metrics: Optional[Dict[str, float]] = None, step: Optional[int] = None, **kwargs) -> None
    def log_epoch(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Optional[Dict[str, float]] = None) -> None
    def log_model_checkpoint(self, checkpoint_path: str, metrics: Dict[str, float]) -> None
```

### Utility Functions
#### Configuration
```python
def get_config(
    config_path: Optional[str] = None,
    config_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    env_prefix: str = "MINIGPT_"
) -> Config
```

#### Model Creation
```python
def create_minigpt(vocab_size: int, **kwargs) -> MiniGPT
def create_minigpt_small(vocab_size: int) -> MiniGPT
def create_minigpt_medium(vocab_size: int) -> MiniGPT
def create_minigpt_large(vocab_size: int) -> MiniGPT
```

#### Data Utilities
```python
def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    drop_last: bool = True,
) -> DataLoader
```

#### Evaluation Utilities
```python
def run_model_benchmark(
    model,
    tokenizer=None,
    test_data=None,
    reference_texts=None,
    candidate_texts=None,
    output_path: Optional[str] = None,
    device: str = "cpu"
) -> Dict[str, Any]
```