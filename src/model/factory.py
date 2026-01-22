"""
Model factory for creating different model architectures.
Provides easy instantiation of various model configurations.
"""

from typing import Dict, Any, Optional
import torch.nn as nn

from .architectures.minigpt import MiniGPT, MiniGPTConfig


class ModelFactory:
    """Factory class for creating different model architectures."""
    
    # Registry of available models
    _models = {
        "minigpt": MiniGPT,
    }
    
    # Registry of available configurations
    _configs = {
        "minigpt": MiniGPTConfig,
        "minigpt-small": lambda: MiniGPTConfig(
            embed_dim=128,
            num_heads=4,
            num_layers=4,
            max_seq_len=256,
        ),
        "minigpt-medium": lambda: MiniGPTConfig(
            embed_dim=256,
            num_heads=8,
            num_layers=6,
            max_seq_len=512,
        ),
        "minigpt-large": lambda: MiniGPTConfig(
            embed_dim=512,
            num_heads=8,
            num_layers=8,
            max_seq_len=1024,
        ),
        "minigpt-rope": lambda: MiniGPTConfig(
            embed_dim=256,
            num_heads=8,
            num_layers=6,
            max_seq_len=512,
            use_rope=True,
        ),
        "minigpt-rmsnorm": lambda: MiniGPTConfig(
            embed_dim=256,
            num_heads=8,
            num_layers=6,
            max_seq_len=512,
            norm_type="rms_norm",
        ),
        "minigpt-swiglu": lambda: MiniGPTConfig(
            embed_dim=256,
            num_heads=8,
            num_layers=6,
            max_seq_len=512,
            ff_type="swiglu",
        ),
    }
    
    @classmethod
    def create_model(
        cls,
        model_type: str,
        config: Optional[Any] = None,
        **kwargs
    ) -> nn.Module:
        """
        Create a model instance.
        
        Args:
            model_type: Type of model to create
            config: Configuration object (optional)
            **kwargs: Configuration parameters to override defaults
            
        Returns:
            Model instance
        """
        if model_type not in cls._models:
            available = ", ".join(cls._models.keys())
            raise ValueError(f"Unknown model type: {model_type}. Available: {available}")
        
        # Get model class
        model_class = cls._models[model_type]
        
        # Handle configuration
        if config is None:
            # Try to get predefined config
            if model_type in cls._configs:
                config_func = cls._configs[model_type]
                if callable(config_func):
                    config = config_func()
                else:
                    config = config_func
            else:
                # Use default config
                config_class = cls._configs.get(model_type, MiniGPTConfig)
                config = config_class()
        
        # Override config with kwargs
        if kwargs:
            # Update config attributes
            for key, value in kwargs.items():
                if hasattr(config, key):
                    setattr(config, key, value)
                else:
                    raise ValueError(f"Unknown config parameter: {key}")
        
        # Create model instance
        model = model_class(config)
        return model
    
    @classmethod
    def get_available_models(cls) -> Dict[str, str]:
        """Get available model types with descriptions."""
        return {
            "minigpt": "Standard MiniGPT model",
            "minigpt-small": "Small MiniGPT configuration (128 embed, 4 heads, 4 layers)",
            "minigpt-medium": "Medium MiniGPT configuration (256 embed, 8 heads, 6 layers)",
            "minigpt-large": "Large MiniGPT configuration (512 embed, 8 heads, 8 layers)",
            "minigpt-rope": "MiniGPT with Rotary Positional Embeddings",
            "minigpt-rmsnorm": "MiniGPT with RMS Normalization",
            "minigpt-swiglu": "MiniGPT with SwiGLU feedforward",
        }
    
    @classmethod
    def register_model(cls, name: str, model_class: type, config_class: type):
        """
        Register a new model type.
        
        Args:
            name: Model name
            model_class: Model class
            config_class: Configuration class
        """
        cls._models[name] = model_class
        cls._configs[name] = config_class
    
    @classmethod
    def create_predefined_configs(cls) -> Dict[str, Dict[str, Any]]:
        """Get predefined configuration parameters."""
        configs = {}
        for name, config_func in cls._configs.items():
            if callable(config_func):
                config = config_func()
            else:
                config = config_func
            
            # Convert config to dictionary
            config_dict = {}
            for attr in dir(config):
                if not attr.startswith('_') and not callable(getattr(config, attr)):
                    config_dict[attr] = getattr(config, attr)
            
            configs[name] = config_dict
        
        return configs


# Convenience functions
def create_minigpt(vocab_size: int, **kwargs) -> MiniGPT:
    """Create a MiniGPT model with specified parameters."""
    return ModelFactory.create_model(
        "minigpt",
        vocab_size=vocab_size,
        **kwargs
    )


def create_minigpt_small(vocab_size: int) -> MiniGPT:
    """Create a small MiniGPT model."""
    return ModelFactory.create_model("minigpt-small", vocab_size=vocab_size)


def create_minigpt_medium(vocab_size: int) -> MiniGPT:
    """Create a medium MiniGPT model."""
    return ModelFactory.create_model("minigpt-medium", vocab_size=vocab_size)


def create_minigpt_large(vocab_size: int) -> MiniGPT:
    """Create a large MiniGPT model."""
    return ModelFactory.create_model("minigpt-large", vocab_size=vocab_size)


def create_minigpt_with_rope(vocab_size: int) -> MiniGPT:
    """Create a MiniGPT model with Rotary Positional Embeddings."""
    return ModelFactory.create_model("minigpt-rope", vocab_size=vocab_size)


def create_minigpt_with_rmsnorm(vocab_size: int) -> MiniGPT:
    """Create a MiniGPT model with RMS Normalization."""
    return ModelFactory.create_model("minigpt-rmsnorm", vocab_size=vocab_size)


def create_minigpt_with_swiglu(vocab_size: int) -> MiniGPT:
    """Create a MiniGPT model with SwiGLU feedforward."""
    return ModelFactory.create_model("minigpt-swiglu", vocab_size=vocab_size)