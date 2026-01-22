"""
Configuration schemas and validation for MiniGPT project.
Defines dataclasses for type-safe configuration management.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union
import os


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    # Basic architecture
    vocab_size: int = 5000
    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 6
    max_seq_len: int = 512
    
    # Regularization
    dropout: float = 0.1
    attention_dropout: float = 0.1
    
    # Advanced features
    use_rope: bool = False
    use_flash_attention: bool = False
    use_alibi: bool = False
    
    # Normalization and activation
    norm_type: str = "layer_norm"  # "layer_norm", "rms_norm"
    ff_type: str = "standard"      # "standard", "swiglu", "glu"
    ff_expansion_factor: int = 4
    activation: str = "gelu"       # "gelu", "relu", "silu"
    
    # Initialization
    initializer_range: float = 0.02
    
    # Inference settings
    use_cache: bool = True
    pad_token_id: Optional[int] = None
    
    def __post_init__(self):
        """Validate configuration parameters."""
        # Validate basic constraints
        assert self.vocab_size > 0, "vocab_size must be positive"
        assert self.embed_dim > 0, "embed_dim must be positive"
        assert self.num_heads > 0, "num_heads must be positive"
        assert self.num_layers > 0, "num_layers must be positive"
        assert self.max_seq_len > 0, "max_seq_len must be positive"
        
        # Validate divisibility
        assert self.embed_dim % self.num_heads == 0, "embed_dim must be divisible by num_heads"
        
        # Validate ranges
        assert 0 <= self.dropout <= 1, "dropout must be between 0 and 1"
        assert 0 <= self.attention_dropout <= 1, "attention_dropout must be between 0 and 1"
        assert self.initializer_range > 0, "initializer_range must be positive"
        
        # Validate enum values
        valid_norm_types = ["layer_norm", "rms_norm"]
        assert self.norm_type in valid_norm_types, f"norm_type must be one of {valid_norm_types}"
        
        valid_ff_types = ["standard", "swiglu", "glu"]
        assert self.ff_type in valid_ff_types, f"ff_type must be one of {valid_ff_types}"
        
        valid_activations = ["gelu", "relu", "silu", "swish"]
        assert self.activation in valid_activations, f"activation must be one of {valid_activations}"


@dataclass
class TrainingConfig:
    """Training configuration."""
    # Basic training parameters
    batch_size: int = 16
    epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    
    # Optimization
    optimizer: str = "adamw"  # "adamw", "sgd", "adam"
    scheduler: str = "cosine"  # "cosine", "linear", "constant", "warmup_cosine"
    warmup_steps: int = 1000
    gradient_clipping: float = 1.0
    
    # Advanced training
    use_amp: bool = True  # Automatic Mixed Precision
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    
    # Logging and saving
    save_every: int = 1000
    eval_every: int = 500
    log_every: int = 100
    
    # Early stopping
    early_stopping_patience: int = 10
    early_stopping_metric: str = "val_loss"
    
    # Directories
    checkpoint_dir: str = "artifacts/checkpoints"
    log_dir: str = "artifacts/logs"
    tensorboard_dir: str = "artifacts/tensorboard"
    
    # Device settings
    device: str = "cuda" if os.environ.get("USE_CUDA", "true").lower() == "true" else "cpu"
    num_workers: int = 4
    pin_memory: bool = True
    
    def __post_init__(self):
        """Validate training configuration."""
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.epochs > 0, "epochs must be positive"
        assert self.learning_rate > 0, "learning_rate must be positive"
        assert self.weight_decay >= 0, "weight_decay must be non-negative"
        assert self.warmup_steps >= 0, "warmup_steps must be non-negative"
        assert self.gradient_accumulation_steps > 0, "gradient_accumulation_steps must be positive"
        assert self.save_every > 0, "save_every must be positive"
        assert self.eval_every > 0, "eval_every must be positive"
        assert self.log_every > 0, "log_every must be positive"
        assert self.early_stopping_patience > 0, "early_stopping_patience must be positive"
        assert self.num_workers >= 0, "num_workers must be non-negative"


@dataclass
class DataConfig:
    """Data configuration."""
    # Data sources
    data_folder: str = "data"
    train_data_path: Optional[str] = None
    val_data_path: Optional[str] = None
    test_data_path: Optional[str] = None
    
    # Tokenizer settings
    tokenizer_path: Optional[str] = None
    tokenizer_vocab_size: int = 5000
    min_frequency: int = 2
    special_tokens: List[str] = field(
        default_factory=lambda: ["<pad>", "<unk>", "<|user|>", "<|assistant|>", "<|end|>"]
    )
    
    # Data processing
    train_split: float = 0.9
    max_seq_length: int = 512
    stride: int = 128  # For sliding window approach
    shuffle: bool = True
    seed: int = 42
    
    # Augmentation (future extension)
    use_augmentation: bool = False
    augmentation_types: List[str] = field(default_factory=list)
    
    # Validation
    validate_data: bool = True
    min_sequence_length: int = 10
    
    def __post_init__(self):
        """Validate data configuration."""
        assert 0 < self.train_split < 1, "train_split must be between 0 and 1"
        assert self.tokenizer_vocab_size > 0, "tokenizer_vocab_size must be positive"
        assert self.min_frequency > 0, "min_frequency must be positive"
        assert self.max_seq_length > 0, "max_seq_length must be positive"
        assert self.stride > 0, "stride must be positive"
        assert self.seed >= 0, "seed must be non-negative"
        assert self.min_sequence_length > 0, "min_sequence_length must be positive"


@dataclass
class InferenceConfig:
    """Inference configuration."""
    # Generation parameters
    max_new_tokens: int = 200
    temperature: float = 0.8
    top_k: Optional[int] = 50
    top_p: Optional[float] = 0.95
    repetition_penalty: float = 1.2
    do_sample: bool = True
    
    # Decoding strategy
    num_beams: int = 1
    early_stopping: bool = False
    
    # Performance
    batch_size: int = 1
    use_cache: bool = True
    
    # Output settings
    output_scores: bool = False
    return_dict_in_generate: bool = True
    
    def __post_init__(self):
        """Validate inference configuration."""
        assert self.max_new_tokens > 0, "max_new_tokens must be positive"
        assert self.temperature > 0, "temperature must be positive"
        if self.top_k is not None:
            assert self.top_k > 0, "top_k must be positive"
        if self.top_p is not None:
            assert 0 < self.top_p <= 1, "top_p must be between 0 and 1"
        assert self.repetition_penalty > 0, "repetition_penalty must be positive"
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.num_beams > 0, "num_beams must be positive"


@dataclass
class ExperimentConfig:
    """Experiment tracking configuration."""
    # Experiment metadata
    experiment_name: str = "minigpt_experiment"
    experiment_version: str = "1.0"
    run_name: Optional[str] = None
    
    # Tracking
    use_wandb: bool = False
    wandb_project: str = "minigpt"
    wandb_entity: Optional[str] = None
    wandb_group: Optional[str] = None
    
    # Logging
    log_level: str = "INFO"  # "DEBUG", "INFO", "WARNING", "ERROR"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Environment
    environment: str = "development"  # "development", "production", "testing"
    
    def __post_init__(self):
        """Validate experiment configuration."""
        valid_log_levels = ["DEBUG", "INFO", "WARNING", "ERROR"]
        assert self.log_level in valid_log_levels, f"log_level must be one of {valid_log_levels}"
        
        valid_environments = ["development", "production", "testing"]
        assert self.environment in valid_environments, f"environment must be one of {valid_environments}"


@dataclass
class Config:
    """Main configuration class that combines all sub-configurations."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    
    # Global settings
    seed: int = 42
    debug: bool = False
    
    def __post_init__(self):
        """Global validation."""
        assert self.seed >= 0, "seed must be non-negative"
        
        # Cross-validation between configs
        assert self.model.max_seq_len <= self.data.max_seq_length, \
            "Model max_seq_len cannot exceed data max_seq_length"
        
        assert self.training.batch_size > 0, "Training batch_size must be positive"
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """Create Config from dictionary."""
        # Handle nested dictionaries
        model_dict = config_dict.get("model", {})
        training_dict = config_dict.get("training", {})
        data_dict = config_dict.get("data", {})
        inference_dict = config_dict.get("inference", {})
        experiment_dict = config_dict.get("experiment", {})
        
        return cls(
            model=ModelConfig(**model_dict),
            training=TrainingConfig(**training_dict),
            data=DataConfig(**data_dict),
            inference=InferenceConfig(**inference_dict),
            experiment=ExperimentConfig(**experiment_dict),
            seed=config_dict.get("seed", 42),
            debug=config_dict.get("debug", False),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert Config to dictionary."""
        return {
            "model": {
                "vocab_size": self.model.vocab_size,
                "embed_dim": self.model.embed_dim,
                "num_heads": self.model.num_heads,
                "num_layers": self.model.num_layers,
                "max_seq_len": self.model.max_seq_len,
                "dropout": self.model.dropout,
                "attention_dropout": self.model.attention_dropout,
                "use_rope": self.model.use_rope,
                "use_flash_attention": self.model.use_flash_attention,
                "use_alibi": self.model.use_alibi,
                "norm_type": self.model.norm_type,
                "ff_type": self.model.ff_type,
                "ff_expansion_factor": self.model.ff_expansion_factor,
                "activation": self.model.activation,
                "initializer_range": self.model.initializer_range,
                "use_cache": self.model.use_cache,
                "pad_token_id": self.model.pad_token_id,
            },
            "training": {
                "batch_size": self.training.batch_size,
                "epochs": self.training.epochs,
                "learning_rate": self.training.learning_rate,
                "weight_decay": self.training.weight_decay,
                "optimizer": self.training.optimizer,
                "scheduler": self.training.scheduler,
                "warmup_steps": self.training.warmup_steps,
                "gradient_clipping": self.training.gradient_clipping,
                "use_amp": self.training.use_amp,
                "gradient_accumulation_steps": self.training.gradient_accumulation_steps,
                "max_grad_norm": self.training.max_grad_norm,
                "save_every": self.training.save_every,
                "eval_every": self.training.eval_every,
                "log_every": self.training.log_every,
                "early_stopping_patience": self.training.early_stopping_patience,
                "early_stopping_metric": self.training.early_stopping_metric,
                "checkpoint_dir": self.training.checkpoint_dir,
                "log_dir": self.training.log_dir,
                "tensorboard_dir": self.training.tensorboard_dir,
                "device": self.training.device,
                "num_workers": self.training.num_workers,
                "pin_memory": self.training.pin_memory,
            },
            "data": {
                "data_folder": self.data.data_folder,
                "train_data_path": self.data.train_data_path,
                "val_data_path": self.data.val_data_path,
                "test_data_path": self.data.test_data_path,
                "tokenizer_path": self.data.tokenizer_path,
                "tokenizer_vocab_size": self.data.tokenizer_vocab_size,
                "min_frequency": self.data.min_frequency,
                "special_tokens": self.data.special_tokens,
                "train_split": self.data.train_split,
                "max_seq_length": self.data.max_seq_length,
                "stride": self.data.stride,
                "shuffle": self.data.shuffle,
                "seed": self.data.seed,
                "use_augmentation": self.data.use_augmentation,
                "augmentation_types": self.data.augmentation_types,
                "validate_data": self.data.validate_data,
                "min_sequence_length": self.data.min_sequence_length,
            },
            "inference": {
                "max_new_tokens": self.inference.max_new_tokens,
                "temperature": self.inference.temperature,
                "top_k": self.inference.top_k,
                "top_p": self.inference.top_p,
                "repetition_penalty": self.inference.repetition_penalty,
                "do_sample": self.inference.do_sample,
                "num_beams": self.inference.num_beams,
                "early_stopping": self.inference.early_stopping,
                "batch_size": self.inference.batch_size,
                "use_cache": self.inference.use_cache,
                "output_scores": self.inference.output_scores,
                "return_dict_in_generate": self.inference.return_dict_in_generate,
            },
            "experiment": {
                "experiment_name": self.experiment.experiment_name,
                "experiment_version": self.experiment.experiment_version,
                "run_name": self.experiment.run_name,
                "use_wandb": self.experiment.use_wandb,
                "wandb_project": self.experiment.wandb_project,
                "wandb_entity": self.experiment.wandb_entity,
                "wandb_group": self.experiment.wandb_group,
                "log_level": self.experiment.log_level,
                "log_format": self.experiment.log_format,
                "environment": self.experiment.environment,
            },
            "seed": self.seed,
            "debug": self.debug,
        }


# Predefined configurations
PREDEFINED_CONFIGS = {
    "small": Config(
        model=ModelConfig(
            embed_dim=128,
            num_heads=4,
            num_layers=4,
            max_seq_len=256,
        ),
        training=TrainingConfig(
            batch_size=32,
            learning_rate=3e-4,
        ),
        data=DataConfig(
            tokenizer_vocab_size=3000,
        )
    ),
    "medium": Config(
        model=ModelConfig(
            embed_dim=256,
            num_heads=8,
            num_layers=6,
            max_seq_len=512,
        ),
        training=TrainingConfig(
            batch_size=16,
            learning_rate=1e-4,
        )
    ),
    "large": Config(
        model=ModelConfig(
            embed_dim=512,
            num_heads=8,
            num_layers=8,
            max_seq_len=1024,
        ),
        training=TrainingConfig(
            batch_size=8,
            learning_rate=5e-5,
        )
    ),
    "research": Config(
        model=ModelConfig(
            embed_dim=768,
            num_heads=12,
            num_layers=12,
            max_seq_len=1024,
            use_rope=True,
            norm_type="rms_norm",
            ff_type="swiglu",
        ),
        training=TrainingConfig(
            batch_size=4,
            learning_rate=2e-5,
            use_amp=True,
            gradient_accumulation_steps=4,
        ),
        experiment=ExperimentConfig(
            use_wandb=True,
            log_level="DEBUG",
        )
    )
}