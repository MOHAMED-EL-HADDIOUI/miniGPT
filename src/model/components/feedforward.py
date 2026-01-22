"""
Feed-forward network components for transformer models.
Implements various feed-forward architectures including standard and gated variants.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FeedForward(nn.Module):
    """
    Standard feed-forward network with configurable expansion and activation.
    
    Implements: FFN(x) = linear2(dropout(activation(linear1(x))))
    """
    
    def __init__(
        self,
        embed_dim: int,
        dropout: float = 0.1,
        expansion_factor: int = 4,
        activation: str = "gelu",
        bias: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.expansion_factor = expansion_factor
        self.intermediate_dim = embed_dim * expansion_factor
        self.dropout = dropout
        
        # Hidden layer: expand embedding dimension
        self.linear1 = nn.Linear(embed_dim, self.intermediate_dim, bias=bias)
        
        # Activation function
        self.activation_fn = self._get_activation(activation)
        
        # Dropout after activation
        self.dropout_layer = nn.Dropout(dropout)
        
        # Output layer: project back to original embedding dimension
        self.linear2 = nn.Linear(self.intermediate_dim, embed_dim, bias=bias)
        
        # Final dropout
        self.output_dropout = nn.Dropout(dropout)
        
        self._initialize_weights()

    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function module."""
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "silu": nn.SiLU(),  # Swish
            "swish": nn.SiLU(),
        }
        
        if activation.lower() not in activations:
            raise ValueError(f"Unknown activation: {activation}. Available: {list(activations.keys())}")
        
        return activations[activation.lower()]

    def _initialize_weights(self):
        """Initialize weights using Xavier uniform distribution."""
        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.xavier_uniform_(self.linear2.weight)
        if self.linear1.bias is not None:
            nn.init.zeros_(self.linear1.bias)
        if self.linear2.bias is not None:
            nn.init.zeros_(self.linear2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of feed-forward network.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim)
        """
        # Expand: (B, T, embed_dim) -> (B, T, intermediate_dim)
        x = self.linear1(x)
        
        # Apply activation
        x = self.activation_fn(x)
        
        # Apply dropout
        x = self.dropout_layer(x)
        
        # Project back: (B, T, intermediate_dim) -> (B, T, embed_dim)
        x = self.linear2(x)
        
        # Apply final dropout
        x = self.output_dropout(x)
        
        return x


class GatedLinearUnit(nn.Module):
    """
    Gated Linear Unit (GLU) variant of feed-forward network.
    
    Implements: GLU(x) = linear2(x) * sigmoid(gate(x))
    where gate is a separate linear transformation.
    """
    
    def __init__(
        self,
        embed_dim: int,
        dropout: float = 0.1,
        expansion_factor: int = 2,  # GLU typically uses 2x expansion, not 4x
        activation: str = "sigmoid",
        bias: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.expansion_factor = expansion_factor
        self.intermediate_dim = embed_dim * expansion_factor
        self.dropout = dropout
        
        # Linear transformations for input and gate
        self.input_proj = nn.Linear(embed_dim, self.intermediate_dim, bias=bias)
        self.gate_proj = nn.Linear(embed_dim, self.intermediate_dim, bias=bias)
        
        # Activation function for gate
        self.gate_activation = self._get_activation(activation)
        
        # Output projection
        self.output_proj = nn.Linear(self.intermediate_dim, embed_dim, bias=bias)
        
        # Dropout layers
        self.dropout_layer = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        
        self._initialize_weights()

    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function module."""
        activations = {
            "sigmoid": nn.Sigmoid(),
            "swish": nn.SiLU(),
            "gelu": nn.GELU(),
        }
        
        if activation.lower() not in activations:
            raise ValueError(f"Unknown activation: {activation}. Available: {list(activations.keys())}")
        
        return activations[activation.lower()]

    def _initialize_weights(self):
        """Initialize weights using Xavier uniform distribution."""
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.xavier_uniform_(self.gate_proj.weight)
        nn.init.xavier_uniform_(self.output_proj.weight)
        
        if self.input_proj.bias is not None:
            nn.init.zeros_(self.input_proj.bias)
        if self.gate_proj.bias is not None:
            nn.init.zeros_(self.gate_proj.bias)
        if self.output_proj.bias is not None:
            nn.init.zeros_(self.output_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of gated linear unit.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim)
        """
        # Project input and gate separately
        input_transform = self.input_proj(x)
        gate_transform = self.gate_proj(x)
        
        # Apply activation to gate
        gate = self.gate_activation(gate_transform)
        
        # Element-wise multiplication
        gated_input = input_transform * gate
        
        # Apply dropout
        gated_input = self.dropout_layer(gated_input)
        
        # Project to output dimension
        output = self.output_proj(gated_input)
        
        # Apply final dropout
        output = self.output_dropout(output)
        
        return output


class SwiGLU(nn.Module):
    """
    Swish-Gated Linear Unit (SwiGLU) implementation.
    Used in modern architectures like PaLM, Chinchilla, etc.
    
    Implements: SwiGLU(x) = silu(linear1(x)) * linear2(x)
    """
    
    def __init__(
        self,
        embed_dim: int,
        dropout: float = 0.1,
        expansion_factor: int = 2,
        bias: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.expansion_factor = expansion_factor
        self.intermediate_dim = embed_dim * expansion_factor
        self.dropout = dropout
        
        # Two separate projections
        self.gate_proj = nn.Linear(embed_dim, self.intermediate_dim, bias=bias)
        self.up_proj = nn.Linear(embed_dim, self.intermediate_dim, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_dim, embed_dim, bias=bias)
        
        # Activation function (SiLU/Swish)
        self.silu = nn.SiLU()
        
        # Dropout layers
        self.dropout_layer = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using Xavier uniform distribution."""
        nn.init.xavier_uniform_(self.gate_proj.weight)
        nn.init.xavier_uniform_(self.up_proj.weight)
        nn.init.xavier_uniform_(self.down_proj.weight)
        
        if self.gate_proj.bias is not None:
            nn.init.zeros_(self.gate_proj.bias)
        if self.up_proj.bias is not None:
            nn.init.zeros_(self.up_proj.bias)
        if self.down_proj.bias is not None:
            nn.init.zeros_(self.down_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of SwiGLU.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim)
        """
        # Gate and up-projection
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        
        # Apply SiLU activation to gate
        gate_silu = self.silu(gate)
        
        # Element-wise multiplication
        activated = gate_silu * up
        
        # Apply dropout
        activated = self.dropout_layer(activated)
        
        # Down-projection
        output = self.down_proj(activated)
        
        # Apply final dropout
        output = self.output_dropout(output)
        
        return output


class Expert(nn.Module):
    """
    Single expert feed-forward network for Mixture of Experts (MoE).
    """
    
    def __init__(
        self,
        embed_dim: int,
        intermediate_dim: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.ffn = FeedForward(
            embed_dim=embed_dim,
            dropout=dropout,
            expansion_factor=intermediate_dim // embed_dim,
            activation=activation,
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(x)


class MixtureOfExperts(nn.Module):
    """
    Mixture of Experts (MoE) layer.
    Uses a gating network to route inputs to different experts.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_experts: int,
        top_k: int = 2,
        expert_intermediate_dim: Optional[int] = None,
        dropout: float = 0.1,
        capacity_factor: float = 1.25,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        
        # Expert intermediate dimension (defaults to 4x embed_dim per expert)
        if expert_intermediate_dim is None:
            expert_intermediate_dim = embed_dim * 4
        
        # Gating network to compute routing weights
        self.gate = nn.Linear(embed_dim, num_experts)
        
        # Expert networks
        self.experts = nn.ModuleList([
            Expert(
                embed_dim=embed_dim,
                intermediate_dim=expert_intermediate_dim,
                dropout=dropout,
            )
            for _ in range(num_experts)
        ])
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of MoE layer.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim)
        """
        batch_size, seq_len, embed_dim = x.shape
        
        # Flatten for routing: (batch_size * seq_len, embed_dim)
        flat_x = x.view(-1, embed_dim)
        
        # Compute routing weights
        gate_logits = self.gate(flat_x)  # (batch_size * seq_len, num_experts)
        gate_weights = F.softmax(gate_logits, dim=-1)  # (batch_size * seq_len, num_experts)
        
        # Top-k selection
        top_k_weights, top_k_indices = torch.topk(gate_weights, self.top_k, dim=-1)  # (..., top_k)
        
        # Normalize top-k weights
        top_k_weights = F.softmax(top_k_weights, dim=-1)
        
        # Process each expert separately
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            # Mask to identify positions routed to this expert
            expert_mask = (top_k_indices == i).any(dim=-1)  # (batch_size * seq_len,)
            
            if expert_mask.sum() > 0:
                # Extract inputs for this expert
                expert_inputs = flat_x[expert_mask]  # (num_positions_for_expert, embed_dim)
                
                # Process through expert
                expert_output = expert(expert_inputs)  # (num_positions_for_expert, embed_dim)
                
                # Store output
                expert_outputs.append((expert_output, expert_mask))
            else:
                expert_outputs.append(None)
        
        # Combine expert outputs
        output = torch.zeros_like(flat_x)
        for i, (expert_out, mask) in enumerate(expert_outputs):
            if expert_out is not None:
                # Get the weights for this expert at each position
                expert_weights = top_k_weights[mask, :]  # (num_positions_for_expert, top_k)
                expert_weight = expert_weights[:, i]  # (num_positions_for_expert,)
                
                # Add weighted contribution to output
                output[mask] += expert_out * expert_weight.unsqueeze(-1)
        
        # Reshape back to original shape
        output = output.view(batch_size, seq_len, embed_dim)
        output = self.dropout(output)
        
        return output