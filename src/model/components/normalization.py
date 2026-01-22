"""
Normalization components for transformer models.
Implements various normalization techniques including LayerNorm, RMSNorm, and others.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class LayerNorm(nn.Module):
    """
    Standard Layer Normalization implementation.
    
    Normalizes across the last dimension: mean and variance computed over the embedding dimension.
    """
    
    def __init__(self, normalized_shape: int, eps: float = 1e-5, elementwise_affine: bool = True):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(normalized_shape))
            self.bias = nn.Parameter(torch.zeros(normalized_shape))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of Layer Normalization.
        
        Args:
            x: Input tensor of shape (*, normalized_shape)
            
        Returns:
            Normalized tensor of same shape as input
        """
        # Compute mean and variance along the last dimension
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        
        # Normalize
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)
        
        # Apply learnable affine transformation if enabled
        if self.elementwise_affine:
            x_normalized = x_normalized * self.weight + self.bias
        
        return x_normalized


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).
    
    More efficient than LayerNorm as it omits mean subtraction.
    Used in models like LLaMA, Gemma, etc.
    """
    
    def __init__(self, normalized_shape: int, eps: float = 1e-5, elementwise_affine: bool = True):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(normalized_shape))
        else:
            self.register_parameter('weight', None)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of RMS Normalization.
        
        Args:
            x: Input tensor of shape (*, normalized_shape)
            
        Returns:
            Normalized tensor of same shape as input
        """
        # Compute RMS along the last dimension
        rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + self.eps)
        
        # Normalize
        x_normalized = x / rms
        
        # Apply learnable scaling if enabled
        if self.elementwise_affine:
            x_normalized = x_normalized * self.weight
        
        return x_normalized


class GroupNorm(nn.Module):
    """
    Group Normalization implementation.
    
    Divides channels into groups and normalizes within each group.
    Useful for certain architectures where batch-dependent normalization is problematic.
    """
    
    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        
        if affine:
            self.weight = nn.Parameter(torch.ones(num_channels))
            self.bias = nn.Parameter(torch.zeros(num_channels))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of Group Normalization.
        
        Args:
            x: Input tensor of shape (batch_size, channels, ...)
            
        Returns:
            Normalized tensor of same shape as input
        """
        batch_size = x.size(0)
        
        # Reshape to (batch_size, num_groups, -1)
        x_reshaped = x.view(batch_size, self.num_groups, -1)
        
        # Compute mean and variance within each group
        mean = x_reshaped.mean(dim=-1, keepdim=True)
        var = x_reshaped.var(dim=-1, keepdim=True, unbiased=False)
        
        # Normalize
        x_normalized = (x_reshaped - mean) / torch.sqrt(var + self.eps)
        
        # Reshape back to original shape
        x_normalized = x_normalized.view_as(x)
        
        # Apply learnable affine transformation if enabled
        if self.affine:
            x_normalized = x_normalized * self.weight.view(1, -1, *(1 for _ in x_normalized.shape[2:])) + \
                           self.bias.view(1, -1, *(1 for _ in x_normalized.shape[2:]))
        
        return x_normalized


class AdaptiveLayerNorm(nn.Module):
    """
    Adaptive Layer Normalization.
    
    Applies LayerNorm but with adaptive scale and bias from external conditioning signal.
    Used in diffusion models and other conditional generation tasks.
    """
    
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        
        # Learnable parameters for the conditioning transformation
        self.scale_transform = nn.Linear(normalized_shape, normalized_shape)
        self.shift_transform = nn.Linear(normalized_shape, normalized_shape)
        
        # Initialize with identity transformation
        nn.init.zeros_(self.scale_transform.weight)
        nn.init.ones_(self.scale_transform.bias)
        nn.init.zeros_(self.shift_transform.weight)
        nn.init.zeros_(self.shift_transform.bias)
    
    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of Adaptive Layer Normalization.
        
        Args:
            x: Input tensor to normalize, shape (*, normalized_shape)
            condition: Conditioning tensor, shape (*, normalized_shape)
            
        Returns:
            Adaptively normalized tensor of same shape as input
        """
        # Compute mean and variance along the last dimension
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        
        # Normalize
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)
        
        # Compute adaptive scale and bias from condition
        adaptive_scale = self.scale_transform(condition)
        adaptive_shift = self.shift_transform(condition)
        
        # Apply adaptive transformation
        output = x_normalized * adaptive_scale + adaptive_shift
        
        return output


class BatchNorm1d(nn.Module):
    """
    Batch Normalization for 1D sequences (for comparison/research purposes).
    
    Note: Less commonly used in transformer architectures compared to LayerNorm/RMSNorm.
    """
    
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
        
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of Batch Normalization.
        
        Args:
            x: Input tensor of shape (batch_size, num_features, *)
            
        Returns:
            Normalized tensor of same shape as input
        """
        # Apply batch norm
        x = F.batch_norm(
            x, self.running_mean, self.running_var, self.weight, self.bias,
            self.training, self.momentum, self.eps
        )
        return x


class NormalizationFactory:
    """
    Factory class for creating different types of normalization layers.
    """
    
    @staticmethod
    def create_norm(norm_type: str, normalized_shape: int, **kwargs) -> nn.Module:
        """
        Create normalization layer based on type.
        
        Args:
            norm_type: Type of normalization ('layer_norm', 'rms_norm', 'group_norm', etc.)
            normalized_shape: Shape to normalize over
            **kwargs: Additional arguments for specific normalization types
            
        Returns:
            Normalization module
        """
        norm_type = norm_type.lower()
        
        if norm_type == 'layer_norm':
            return LayerNorm(
                normalized_shape=normalized_shape,
                eps=kwargs.get('eps', 1e-5),
                elementwise_affine=kwargs.get('elementwise_affine', True)
            )
        elif norm_type == 'rms_norm':
            return RMSNorm(
                normalized_shape=normalized_shape,
                eps=kwargs.get('eps', 1e-5),
                elementwise_affine=kwargs.get('elementwise_affine', True)
            )
        elif norm_type == 'group_norm':
            return GroupNorm(
                num_groups=kwargs['num_groups'],
                num_channels=normalized_shape,
                eps=kwargs.get('eps', 1e-5),
                affine=kwargs.get('affine', True)
            )
        elif norm_type == 'adaptive_layer_norm':
            # For adaptive norm, we return a partial that requires condition in forward
            raise NotImplementedError(
                "AdaptiveLayerNorm requires condition in forward pass. "
                "Instantiate directly or use a wrapper."
            )
        else:
            raise ValueError(f"Unknown normalization type: {norm_type}")


class PreNorm(nn.Module):
    """
    Pre-normalization wrapper that applies normalization before the submodule.
    
    Implements: norm(x) -> submodule(norm(x))
    """
    
    def __init__(self, normalized_shape: int, submodule: nn.Module, norm_type: str = 'layer_norm'):
        super().__init__()
        self.norm = NormalizationFactory.create_norm(norm_type, normalized_shape)
        self.submodule = submodule
    
    def forward(self, *args, **kwargs):
        # Apply normalization first, then submodule
        norm_args = [self.norm(args[0])] + list(args[1:])
        return self.submodule(*norm_args, **kwargs)


class PostNorm(nn.Module):
    """
    Post-normalization wrapper that applies normalization after the submodule.
    
    Implements: x -> norm(submodule(x))
    """
    
    def __init__(self, normalized_shape: int, submodule: nn.Module, norm_type: str = 'layer_norm'):
        super().__init__()
        self.submodule = submodule
        self.norm = NormalizationFactory.create_norm(norm_type, normalized_shape)
    
    def forward(self, *args, **kwargs):
        # Apply submodule first, then normalization
        output = self.submodule(*args, **kwargs)
        if isinstance(output, tuple):
            # Handle cases where submodule returns multiple values
            return (self.norm(output[0]),) + output[1:]
        else:
            return self.norm(output)