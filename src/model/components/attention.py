"""
Attention mechanisms for transformer models.
Implements various attention variants including standard, rotary, and flash attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) implementation."""
    
    def __init__(self, dim: int, max_seq_len: int = 512):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len_cached = max_seq_len
        
        # Precompute cos/sin for initial max_seq_len
        t = torch.arange(max_seq_len, device=self.inv_freq.device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    def forward(self, x: torch.Tensor, seq_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns cos and sin embeddings for given sequence length."""
        if seq_len is None:
            seq_len = x.shape[-2]
            
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len, x.device)
        
        return (
            self.cos_cached[:, :, :seq_len, :],
            self.sin_cached[:, :, :seq_len, :],
        )

    def _set_cos_sin_cache(self, seq_len: int, device: torch.device):
        """Extend cached cos/sin embeddings to new sequence length."""
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the dimensions for rotary embedding."""
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to query and key tensors."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention mechanism with optional enhancements.
    
    Supports:
    - Standard scaled dot-product attention
    - Causal masking
    - Rotary positional embeddings (RoPE)
    - Flash attention (if available)
    - Dropout regularization
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        use_rope: bool = False,
        use_flash_attention: bool = False,
        bias: bool = True,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.use_rope = use_rope
        self.use_flash_attention = use_flash_attention
        
        # Linear projections for Q, K, V
        self.qkv_projection = nn.Linear(embed_dim, embed_dim * 3, bias=bias)
        self.output_projection = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        # Dropout layers
        self.attention_dropout_layer = nn.Dropout(attention_dropout)
        self.residual_dropout_layer = nn.Dropout(dropout)
        
        # Rotary embeddings (if enabled)
        if use_rope:
            self.rotary_emb = RotaryEmbedding(self.head_dim)
        
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using Xavier uniform distribution."""
        nn.init.xavier_uniform_(self.qkv_projection.weight)
        nn.init.xavier_uniform_(self.output_projection.weight)
        if self.qkv_projection.bias is not None:
            nn.init.zeros_(self.qkv_projection.bias)
        if self.output_projection.bias is not None:
            nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_causal_mask: bool = True,
    ) -> torch.Tensor:
        """
        Forward pass of multi-head self-attention.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            attention_mask: Optional attention mask of shape (batch_size, 1, seq_len, seq_len)
            use_causal_mask: Whether to apply causal (triangular) masking
            
        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim)
        """
        batch_size, seq_len, embed_dim = x.shape
        
        # Project to Q, K, V
        qkv = self.qkv_projection(x)  # (B, T, 3 * embed_dim)
        q, k, v = qkv.chunk(3, dim=-1)  # Each: (B, T, embed_dim)
        
        # Reshape for multi-head attention: (B, num_heads, T, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply rotary embeddings if enabled
        if self.use_rope:
            cos, sin = self.rotary_emb(v, seq_len=seq_len)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        
        # Create causal mask if needed
        if use_causal_mask:
            causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device))
            causal_mask = causal_mask.view(1, 1, seq_len, seq_len)
            if attention_mask is not None:
                attention_mask = attention_mask * causal_mask
            else:
                attention_mask = causal_mask
        
        # Compute attention
        if self.use_flash_attention and hasattr(F, "scaled_dot_product_attention"):
            # Use PyTorch's optimized flash attention
            attn_output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attention_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=False,  # We handle causality manually above
            )
        else:
            # Manual attention computation
            # Scaled dot-product attention: (Q @ K^T) / sqrt(d_k)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            
            # Apply attention mask
            if attention_mask is not None:
                scores = scores.masked_fill(attention_mask == 0, float("-inf"))
            
            # Softmax and dropout
            attention_weights = F.softmax(scores, dim=-1)
            attention_weights = self.attention_dropout_layer(attention_weights)
            
            # Apply attention to values
            attn_output = torch.matmul(attention_weights, v)
        
        # Reshape back: (B, T, embed_dim)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        
        # Output projection with residual dropout
        output = self.residual_dropout_layer(self.output_projection(attn_output))
        
        return output


class CrossAttention(nn.Module):
    """
    Cross-attention mechanism for encoder-decoder architectures.
    Allows attending to different sequences (e.g., encoder outputs).
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        
        # Projections for query (from decoder) and key/value (from encoder)
        self.query_proj = nn.Linear(embed_dim, embed_dim)
        self.key_value_proj = nn.Linear(embed_dim, embed_dim * 2)
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        
        self.attention_dropout_layer = nn.Dropout(attention_dropout)
        self.residual_dropout_layer = nn.Dropout(dropout)
        
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights."""
        nn.init.xavier_uniform_(self.query_proj.weight)
        nn.init.xavier_uniform_(self.key_value_proj.weight)
        nn.init.xavier_uniform_(self.output_proj.weight)
        if self.query_proj.bias is not None:
            nn.init.zeros_(self.query_proj.bias)
        if self.key_value_proj.bias is not None:
            nn.init.zeros_(self.key_value_proj.bias)
        if self.output_proj.bias is not None:
            nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass for cross-attention.
        
        Args:
            query: Decoder-side inputs (batch_size, query_len, embed_dim)
            key_value: Encoder-side inputs (batch_size, key_len, embed_dim)
            attention_mask: Optional mask (batch_size, 1, query_len, key_len)
            
        Returns:
            Output tensor (batch_size, query_len, embed_dim)
        """
        batch_size, query_len, embed_dim = query.shape
        key_len = key_value.shape[1]
        
        # Project query, key, value
        q = self.query_proj(query)
        kv = self.key_value_proj(key_value)
        k, v = kv.chunk(2, dim=-1)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, query_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, key_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, key_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply attention mask
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask == 0, float("-inf"))
        
        # Softmax and dropout
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.attention_dropout_layer(attention_weights)
        
        # Apply attention
        attn_output = torch.matmul(attention_weights, v)
        
        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, query_len, embed_dim)
        output = self.residual_dropout_layer(self.output_proj(attn_output))
        
        return output