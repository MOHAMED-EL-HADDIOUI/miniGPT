"""
Enhanced configuration manager for MiniGPT project.
Handles loading, validation, merging, and saving of configurations.
"""

import os
import json
import yaml
from typing import Dict, Any, Optional, Union
from pathlib import Path
import logging

from .schemas import Config, PREDEFINED_CONFIGS


class ConfigManager:
    """Enhanced configuration manager with validation and environment support."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def load_config(
        self,
        config_path: Optional[str] = None,
        config_name: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
        env_prefix: str = "MINIGPT_"
    ) -> Config:
        """
        Load configuration from various sources with precedence.
        
        Precedence order:
        1. Environment variables (with prefix)
        2. Overrides passed as argument
        3. Config file
        4. Predefined config
        5. Default values
        
        Args:
            config_path: Path to YAML/JSON config file
            config_name: Name of predefined config to use
            overrides: Dictionary of overrides
            env_prefix: Prefix for environment variables
            
        Returns:
            Config object
        """
        # Start with default config
        config = Config()
        
        # Apply predefined config if specified
        if config_name:
            if config_name in PREDEFINED_CONFIGS:
                predefined_config = PREDEFINED_CONFIGS[config_name]
                config = self.merge_configs(config, predefined_config)
            else:
                available = list(PREDEFINED_CONFIGS.keys())
                raise ValueError(f"Unknown predefined config: {config_name}. Available: {available}")
        
        # Load from file if specified
        if config_path:
            file_config = self._load_from_file(config_path)
            config = self.merge_configs(config, file_config)
        
        # Apply environment variable overrides
        env_overrides = self._load_from_env(env_prefix)
        if env_overrides:
            env_config = Config.from_dict(env_overrides)
            config = self.merge_configs(config, env_config)
        
        # Apply direct overrides
        if overrides:
            override_config = Config.from_dict(overrides)
            config = self.merge_configs(config, override_config)
        
        # Validate final config
        self._validate_config(config)
        
        self.logger.info(f"Loaded configuration: {config.experiment.experiment_name}")
        return config
    
    def _load_from_file(self, config_path: str) -> Config:
        """Load configuration from file (YAML or JSON)."""
        path = Path(config_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(path, 'r', encoding='utf-8') as f:
            if path.suffix.lower() in ['.yaml', '.yml']:
                config_dict = yaml.safe_load(f)
            elif path.suffix.lower() == '.json':
                config_dict = json.load(f)
            else:
                raise ValueError(f"Unsupported config file format: {path.suffix}")
        
        if config_dict is None:
            config_dict = {}
        
        return Config.from_dict(config_dict)
    
    def _load_from_env(self, prefix: str) -> Dict[str, Any]:
        """Load configuration from environment variables."""
        config_dict = {}
        
        # Define mapping from env vars to config keys
        env_mapping = {
            f"{prefix}MODEL_VOCAB_SIZE": ("model", "vocab_size"),
            f"{prefix}MODEL_EMBED_DIM": ("model", "embed_dim"),
            f"{prefix}MODEL_NUM_HEADS": ("model", "num_heads"),
            f"{prefix}MODEL_NUM_LAYERS": ("model", "num_layers"),
            f"{prefix}MODEL_MAX_SEQ_LEN": ("model", "max_seq_len"),
            f"{prefix}MODEL_DROPOUT": ("model", "dropout"),
            f"{prefix}MODEL_USE_ROPE": ("model", "use_rope"),
            f"{prefix}TRAINING_BATCH_SIZE": ("training", "batch_size"),
            f"{prefix}TRAINING_EPOCHS": ("training", "epochs"),
            f"{prefix}TRAINING_LEARNING_RATE": ("training", "learning_rate"),
            f"{prefix}DATA_TRAIN_SPLIT": ("data", "train_split"),
            f"{prefix}EXPERIMENT_NAME": ("experiment", "experiment_name"),
            f"{prefix}SEED": ("seed",),
            f"{prefix}DEBUG": ("debug",),
        }
        
        for env_var, config_path in env_mapping.items():
            value = os.getenv(env_var)
            if value is not None:
                # Convert string value to appropriate type
                converted_value = self._convert_env_value(value, config_path)
                
                # Navigate to the config path and set the value
                current = config_dict
                for key in config_path[:-1]:
                    if key not in current:
                        current[key] = {}
                    current = current[key]
                current[config_path[-1]] = converted_value
        
        return config_dict
    
    def _convert_env_value(self, value: str, config_path: tuple) -> Any:
        """Convert environment variable string to appropriate type."""
        # Determine expected type based on config path
        if config_path == ("model", "vocab_size"):
            return int(value)
        elif config_path == ("model", "embed_dim"):
            return int(value)
        elif config_path == ("model", "num_heads"):
            return int(value)
        elif config_path == ("model", "num_layers"):
            return int(value)
        elif config_path == ("model", "max_seq_len"):
            return int(value)
        elif config_path == ("model", "dropout"):
            return float(value)
        elif config_path == ("model", "use_rope"):
            return value.lower() in ('true', '1', 'yes', 'on')
        elif config_path == ("training", "batch_size"):
            return int(value)
        elif config_path == ("training", "epochs"):
            return int(value)
        elif config_path == ("training", "learning_rate"):
            return float(value)
        elif config_path == ("data", "train_split"):
            return float(value)
        elif config_path == ("experiment", "experiment_name"):
            return value
        elif config_path == ("seed",):
            return int(value)
        elif config_path == ("debug",):
            return value.lower() in ('true', '1', 'yes', 'on')
        else:
            # Try to infer type
            if value.lower() in ('true', 'false'):
                return value.lower() == 'true'
            try:
                return int(value)
            except ValueError:
                try:
                    return float(value)
                except ValueError:
                    return value
    
    def merge_configs(self, base_config: Config, override_config: Config) -> Config:
        """Merge two config objects, with override taking precedence."""
        # Merge each section separately
        merged_model = self._merge_model_configs(base_config.model, override_config.model)
        merged_training = self._merge_training_configs(base_config.training, override_config.training)
        merged_data = self._merge_data_configs(base_config.data, override_config.data)
        merged_inference = self._merge_inference_configs(base_config.inference, override_config.inference)
        merged_experiment = self._merge_experiment_configs(base_config.experiment, override_config.experiment)
        
        # Create new config with merged values
        merged_config = Config(
            model=merged_model,
            training=merged_training,
            data=merged_data,
            inference=merged_inference,
            experiment=merged_experiment,
            seed=override_config.seed if override_config.seed != base_config.seed else base_config.seed,
            debug=override_config.debug if override_config.debug != base_config.debug else base_config.debug,
        )
        
        return merged_config
    
    def _merge_model_configs(self, base: Any, override: Any) -> Any:
        """Merge model configurations."""
        from .schemas import ModelConfig
        
        # Get all fields from base config
        kwargs = {}
        for field_name in ['vocab_size', 'embed_dim', 'num_heads', 'num_layers', 'max_seq_len',
                          'dropout', 'attention_dropout', 'use_rope', 'use_flash_attention',
                          'use_alibi', 'norm_type', 'ff_type', 'ff_expansion_factor',
                          'activation', 'initializer_range', 'use_cache', 'pad_token_id']:
            override_val = getattr(override, field_name)
            base_val = getattr(base, field_name)
            kwargs[field_name] = override_val if override_val != base_val else base_val
        
        return ModelConfig(**kwargs)
    
    def _merge_training_configs(self, base: Any, override: Any) -> Any:
        """Merge training configurations."""
        from .schemas import TrainingConfig
        
        kwargs = {}
        for field_name in ['batch_size', 'epochs', 'learning_rate', 'weight_decay',
                          'optimizer', 'scheduler', 'warmup_steps', 'gradient_clipping',
                          'use_amp', 'gradient_accumulation_steps', 'max_grad_norm',
                          'save_every', 'eval_every', 'log_every', 'early_stopping_patience',
                          'early_stopping_metric', 'checkpoint_dir', 'log_dir',
                          'tensorboard_dir', 'device', 'num_workers', 'pin_memory']:
            override_val = getattr(override, field_name)
            base_val = getattr(base, field_name)
            kwargs[field_name] = override_val if override_val != base_val else base_val
        
        return TrainingConfig(**kwargs)
    
    def _merge_data_configs(self, base: Any, override: Any) -> Any:
        """Merge data configurations."""
        from .schemas import DataConfig
        
        kwargs = {}
        for field_name in ['data_folder', 'train_data_path', 'val_data_path', 'test_data_path',
                          'tokenizer_path', 'tokenizer_vocab_size', 'min_frequency',
                          'special_tokens', 'train_split', 'max_seq_length', 'stride',
                          'shuffle', 'seed', 'use_augmentation', 'augmentation_types',
                          'validate_data', 'min_sequence_length']:
            override_val = getattr(override, field_name)
            base_val = getattr(base, field_name)
            kwargs[field_name] = override_val if override_val != base_val else base_val
        
        return DataConfig(**kwargs)
    
    def _merge_inference_configs(self, base: Any, override: Any) -> Any:
        """Merge inference configurations."""
        from .schemas import InferenceConfig
        
        kwargs = {}
        for field_name in ['max_new_tokens', 'temperature', 'top_k', 'top_p',
                          'repetition_penalty', 'do_sample', 'num_beams', 'early_stopping',
                          'batch_size', 'use_cache', 'output_scores', 'return_dict_in_generate']:
            override_val = getattr(override, field_name)
            base_val = getattr(base, field_name)
            kwargs[field_name] = override_val if override_val != base_val else base_val
        
        return InferenceConfig(**kwargs)
    
    def _merge_experiment_configs(self, base: Any, override: Any) -> Any:
        """Merge experiment configurations."""
        from .schemas import ExperimentConfig
        
        kwargs = {}
        for field_name in ['experiment_name', 'experiment_version', 'run_name',
                          'use_wandb', 'wandb_project', 'wandb_entity', 'wandb_group',
                          'log_level', 'log_format', 'environment']:
            override_val = getattr(override, field_name)
            base_val = getattr(base, field_name)
            kwargs[field_name] = override_val if override_val != base_val else base_val
        
        return ExperimentConfig(**kwargs)
    
    def _validate_config(self, config: Config) -> None:
        """Validate configuration parameters."""
        # Perform validation by re-initializing the config
        # This will trigger the __post_init__ validations
        try:
            # Just accessing the config will trigger validation
            _ = config.seed  # Dummy access to trigger any validation
        except AssertionError as e:
            raise ValueError(f"Invalid configuration: {str(e)}")
    
    def save_config(self, config: Config, save_path: str) -> None:
        """Save configuration to file."""
        config_dict = config.to_dict()
        
        path = Path(save_path)
        os.makedirs(path.parent, exist_ok=True)
        
        if path.suffix.lower() in ['.yaml', '.yml']:
            with open(path, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, indent=2)
        elif path.suffix.lower() == '.json':
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2)
        else:
            raise ValueError(f"Unsupported config file format: {path.suffix}")
        
        self.logger.info(f"Saved configuration to: {save_path}")
    
    def get_config_summary(self, config: Config) -> Dict[str, Any]:
        """Get a summary of the configuration for logging."""
        return {
            "model": {
                "vocab_size": config.model.vocab_size,
                "embed_dim": config.model.embed_dim,
                "num_heads": config.model.num_heads,
                "num_layers": config.model.num_layers,
                "max_seq_len": config.model.max_seq_len,
            },
            "training": {
                "batch_size": config.training.batch_size,
                "epochs": config.training.epochs,
                "learning_rate": config.training.learning_rate,
                "optimizer": config.training.optimizer,
            },
            "data": {
                "train_split": config.data.train_split,
                "max_seq_length": config.data.max_seq_length,
            },
            "experiment": {
                "experiment_name": config.experiment.experiment_name,
                "environment": config.experiment.environment,
            }
        }


# Global configuration manager instance
config_manager = ConfigManager()


def get_config(
    config_path: Optional[str] = None,
    config_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    env_prefix: str = "MINIGPT_"
) -> Config:
    """
    Get configuration using the global config manager.
    
    Args:
        config_path: Path to config file
        config_name: Name of predefined config
        overrides: Override parameters
        env_prefix: Environment variable prefix
        
    Returns:
        Config object
    """
    return config_manager.load_config(
        config_path=config_path,
        config_name=config_name,
        overrides=overrides,
        env_prefix=env_prefix
    )


def save_config_to_file(config: Config, path: str) -> None:
    """Save configuration to file using the global config manager."""
    config_manager.save_config(config, path)


def get_config_summary(config: Config) -> Dict[str, Any]:
    """Get configuration summary."""
    return config_manager.get_config_summary(config)