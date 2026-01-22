import yaml
import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class ModelConfig:
    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 6
    max_seq_len: int = 512
    vocab_size: int = 5000
    dropout: float = 0.1
    attention_dropout: float = 0.1
    use_rope: bool = False
    use_flash_attention: bool = False


@dataclass
class TrainingConfig:
    batch_size: int = 16
    epochs: int = 10000
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    save_every: int = 500
    eval_every: int = 100
    max_grad_norm: float = 1.0
    use_amp: bool = True
    gradient_accumulation_steps: int = 1
    early_stopping_patience: int = 5
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"


@dataclass
class DataConfig:
    data_folder: str = "data"
    tokenizer_vocab_size: int = 5000
    min_frequency: int = 2
    special_tokens: List[str] = field(default_factory=lambda: ["<pad>", "<unk>", "<|user|>", "<|assistant|>", "<|end|>"])
    train_split: float = 0.9
    seed: int = 42
    val_data_folder: Optional[str] = None


class Config:
    def __init__(self, config_path: Optional[str] = None):
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.data = DataConfig()
        
        if config_path and os.path.exists(config_path):
            self.load_from_yaml(config_path)
    
    def load_from_yaml(self, config_path: str) -> None:
        with open(config_path, "r") as f:
            config_dict = yaml.safe_load(f)
        
        if "model" in config_dict:
            for key, value in config_dict["model"].items():
                if hasattr(self.model, key):
                    setattr(self.model, key, value)
        
        if "training" in config_dict:
            for key, value in config_dict["training"].items():
                if hasattr(self.training, key):
                    setattr(self.training, key, value)
        
        if "data" in config_dict:
            for key, value in config_dict["data"].items():
                if hasattr(self.data, key):
                    setattr(self.data, key, value)
    
    def save_to_yaml(self, save_path: str) -> None:
        config_dict = {
            "model": {
                "embed_dim": self.model.embed_dim,
                "num_heads": self.model.num_heads,
                "num_layers": self.model.num_layers,
                "max_seq_len": self.model.max_seq_len,
                "vocab_size": self.model.vocab_size,
                "dropout": self.model.dropout,
                "attention_dropout": self.model.attention_dropout,
                "use_rope": self.model.use_rope,
                "use_flash_attention": self.model.use_flash_attention,
            },
            "training": {
                "batch_size": self.training.batch_size,
                "epochs": self.training.epochs,
                "learning_rate": self.training.learning_rate,
                "weight_decay": self.training.weight_decay,
                "warmup_steps": self.training.warmup_steps,
                "save_every": self.training.save_every,
                "eval_every": self.training.eval_every,
                "max_grad_norm": self.training.max_grad_norm,
                "use_amp": self.training.use_amp,
                "gradient_accumulation_steps": self.training.gradient_accumulation_steps,
                "early_stopping_patience": self.training.early_stopping_patience,
                "checkpoint_dir": self.training.checkpoint_dir,
                "log_dir": self.training.log_dir,
            },
            "data": {
                "data_folder": self.data.data_folder,
                "tokenizer_vocab_size": self.data.tokenizer_vocab_size,
                "min_frequency": self.data.min_frequency,
                "special_tokens": self.data.special_tokens,
                "train_split": self.data.train_split,
                "seed": self.data.seed,
                "val_data_folder": self.data.val_data_folder,
            }
        }
        
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        with open(save_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)
    
    def __repr__(self) -> str:
        return f"Config(model={self.model}, training={self.training}, data={self.data})"
