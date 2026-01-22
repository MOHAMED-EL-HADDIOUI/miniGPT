"""
Embedding components for transformer models.
Includes token embeddings, positional embeddings, and learned embeddings.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Union, Tuple


class TokenEmbedding(nn.Module):
    """
    Token embedding layer that converts token IDs to dense vectors.
    """
    
    def __init__(self, vocab_size: int, embed_dim: int, padding_idx: Optional[int] = None):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.padding_idx = padding_idx
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize embedding weights with normal distribution."""
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        if self.padding_idx is not None:
            self.embedding.weight.data[self.padding_idx].zero_()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Convert token IDs to embeddings.
        
        Args:
            input_ids: Token IDs of shape (batch_size, seq_len)
            
        Returns:
            Token embeddings of shape (batch_size, seq_len, embed_dim)
        """
        return self.embedding(input_ids)


class LearnedPositionalEmbedding(nn.Module):
    """
    Learned positional embeddings.
    Each position has a learnable embedding vector.
    """
    
    def __init__(self, max_seq_len: int, embed_dim: int):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        
        self.position_embeddings = nn.Embedding(max_seq_len, embed_dim)
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize positional embeddings."""
        nn.init.normal_(self.position_embeddings.weight, mean=0.0, std=0.02)

    def forward(self, positions: Optional[torch.Tensor] = None, seq_len: Optional[int] = None) -> torch.Tensor:
        """
        Get positional embeddings.
        
        Args:
            positions: Explicit position indices of shape (batch_size, seq_len) or (seq_len,)
            seq_len: Sequence length (used if positions not provided)
            
        Returns:
            Positional embeddings of shape (batch_size, seq_len, embed_dim) or (1, seq_len, embed_dim)
        """
        if positions is not None:
            # Use provided positions
            if positions.dim() == 1:
                positions = positions.unsqueeze(0)  # Add batch dimension
        else:
            # Generate positions based on seq_len
            if seq_len is None:
                raise ValueError("Either positions or seq_len must be provided")
            positions = torch.arange(seq_len, device=self.position_embeddings.weight.device)
            positions = positions.unsqueeze(0)  # Shape: (1, seq_len)
        
        return self.position_embeddings(positions)


class SinusoidalPositionalEmbedding(nn.Module):
    """
    Fixed sinusoidal positional embeddings (from original Transformer paper).
    Uses sine and cosine functions of different frequencies.
    """
    
    def __init__(self, embed_dim: int, max_seq_len: int = 512):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        
        # Pre-compute positional encodings
        pe = torch.zeros(max_seq_len, embed_dim)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        
        # Different frequencies for each dimension
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not trainable parameter)
        self.register_buffer('pe', pe.unsqueeze(0))  # Shape: (1, max_seq_len, embed_dim)

    def forward(self, seq_len: int) -> torch.Tensor:
        """
        Get sinusoidal positional embeddings for given sequence length.
        
        Args:
            seq_len: Length of sequence
            
        Returns:
            Positional embeddings of shape (1, seq_len, embed_dim)
        """
        return self.pe[:, :seq_len, :]


class AlibiPositionalEmbedding(nn.Module):
    """
    ALiBi (Attention with Linear Biases) positional embeddings.
    Adds biases to attention scores instead of modifying embeddings.
    """
    
    def __init__(self, num_heads: int, max_seq_len: int = 2048):
        super().__init__()
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        
        # Pre-compute ALiBi slopes
        self.register_buffer('slopes', self._get_alibi_slopes())
        self.register_buffer('biases', self._get_alibi_biases())

    def _get_alibi_slopes(self) -> torch.Tensor:
        """Compute ALiBi slopes for each attention head."""
        # Slopes are powers of 1/2^(8/h) where h is number of heads
        # But we use a simplified version: 1/2^(i+1) for head i
        slopes = torch.pow(0.5, torch.arange(1, self.num_heads + 1, dtype=torch.float))
        return slopes

    def _get_alibi_biases(self) -> torch.Tensor:
        """Pre-compute ALiBi bias matrix."""
        # Create position differences matrix
        positions = torch.arange(self.max_seq_len, dtype=torch.float)
        pos_diff = positions.unsqueeze(0) - positions.unsqueeze(1)  # (max_seq_len, max_seq_len)
        
        # Apply negative sign since we subtract in attention
        pos_diff = -pos_diff.abs()  # (max_seq_len, max_seq_len)
        
        # Expand for each head
        biases = pos_diff.unsqueeze(0).expand(self.num_heads, -1, -1)  # (num_heads, max_seq_len, max_seq_len)
        
        # Multiply by slopes for each head
        biases = biases * self.slopes.view(-1, 1, 1)  # (num_heads, max_seq_len, max_seq_len)
        
        return biases

    def get_bias(self, seq_len: int) -> torch.Tensor:
        """
        Get ALiBi bias for given sequence length.
        
        Args:
            seq_len: Current sequence length
            
        Returns:
            Bias tensor of shape (num_heads, seq_len, seq_len)
        """
        return self.biases[:, :seq_len, :seq_len]


class RelativePositionalEmbedding(nn.Module):
    """
    Relative positional embeddings.
    Computes embeddings based on relative distances between positions.
    """
    
    def __init__(self, embed_dim: int, max_relative_distance: int = 128):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_relative_distance = max_relative_distance
        
        # Embeddings for positive and negative relative positions
        self.relative_embeddings = nn.Embedding(2 * max_relative_distance + 1, embed_dim)
        self.center_index = max_relative_distance  # Index for distance 0
        
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize relative embeddings."""
        nn.init.normal_(self.relative_embeddings.weight, mean=0.0, std=0.02)

    def forward(self, seq_len: int) -> torch.Tensor:
        """
        Get relative positional embeddings for sequence.
        
        Args:
            seq_len: Length of sequence
            
        Returns:
            Relative embeddings matrix of shape (seq_len, seq_len, embed_dim)
        """
        # Compute relative positions
        positions = torch.arange(seq_len, device=self.relative_embeddings.weight.device)
        relative_positions = positions.unsqueeze(1) - positions.unsqueeze(0)  # (seq_len, seq_len)
        
        # Clamp to valid range
        relative_positions = torch.clamp(
            relative_positions, 
            -self.max_relative_distance, 
            self.max_relative_distance
        )
        
        # Shift to positive indices
        relative_indices = relative_positions + self.center_index
        
        # Get embeddings
        embeddings = self.relative_embeddings(relative_indices)  # (seq_len, seq_len, embed_dim)
        
        return embeddings


class SegmentEmbedding(nn.Module):
    """
    Segment/token type embeddings for distinguishing different sequences.
    Used in models like BERT for sentence pairs.
    """
    
    def __init__(self, num_segments: int, embed_dim: int):
        super().__init__()
        self.num_segments = num_segments
        self.embed_dim = embed_dim
        
        self.segment_embeddings = nn.Embedding(num_segments, embed_dim)
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize segment embeddings."""
        nn.init.normal_(self.segment_embeddings.weight, mean=0.0, std=0.02)

    def forward(self, segment_ids: torch.Tensor) -> torch.Tensor:
        """
        Get segment embeddings.
        
        Args:
            segment_ids: Segment IDs of shape (batch_size, seq_len)
            
        Returns:
            Segment embeddings of shape (batch_size, seq_len, embed_dim)
        """
        return self.segment_embeddings(segment_ids)


class EmbeddingFactory:
    """
    Factory class for creating different types of embeddings.
    """
    
    @staticmethod
    def create_embedding(embed_type: str, **kwargs) -> nn.Module:
        """
        Create embedding layer based on type.
        
        Args:
            embed_type: Type of embedding ('token', 'positional', 'segment', etc.)
            **kwargs: Arguments for specific embedding type
            
        Returns:
            Embedding module
        """
        embed_type = embed_type.lower()
        
        if embed_type == 'token':
            return TokenEmbedding(
                vocab_size=kwargs['vocab_size'],
                embed_dim=kwargs['embed_dim'],
                padding_idx=kwargs.get('padding_idx')
            )
        elif embed_type == 'learned_positional':
            return LearnedPositionalEmbedding(
                max_seq_len=kwargs['max_seq_len'],
                embed_dim=kwargs['embed_dim']
            )
        elif embed_type == 'sinusoidal_positional':
            return SinusoidalPositionalEmbedding(
                embed_dim=kwargs['embed_dim'],
                max_seq_len=kwargs.get('max_seq_len', 512)
            )
        elif embed_type == 'segment':
            return SegmentEmbedding(
                num_segments=kwargs['num_segments'],
                embed_dim=kwargs['embed_dim']
            )
        else:
            raise ValueError(f"Unknown embedding type: {embed_type}")


class CombinedEmbedding(nn.Module):
    """
    Combines multiple embedding types (token, positional, segment, etc.) into one.
    """
    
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
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.use_segment = use_segment
        
        # Token embeddings
        self.token_embedding = TokenEmbedding(vocab_size, embed_dim, padding_idx)
        
        # Positional embeddings
        if use_learned_positional:
            self.positional_embedding = LearnedPositionalEmbedding(max_seq_len, embed_dim)
        else:
            self.positional_embedding = SinusoidalPositionalEmbedding(embed_dim, max_seq_len)
        
        # Segment embeddings (optional)
        if use_segment:
            self.segment_embedding = SegmentEmbedding(num_segments, embed_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights."""
        # Already initialized in individual components
        pass

    def forward(
        self,
        input_ids: torch.Tensor,
        segment_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Combine embeddings for input tokens.
        
        Args:
            input_ids: Token IDs of shape (batch_size, seq_len)
            segment_ids: Segment IDs of shape (batch_size, seq_len) (optional)
            position_ids: Position IDs of shape (batch_size, seq_len) (optional)
            
        Returns:
            Combined embeddings of shape (batch_size, seq_len, embed_dim)
        """
        batch_size, seq_len = input_ids.shape
        
        # Token embeddings
        embeddings = self.token_embedding(input_ids)
        
        # Positional embeddings
        if position_ids is not None:
            pos_embeddings = self.positional_embedding(position_ids)
        else:
            pos_embeddings = self.positional_embedding(seq_len=seq_len)
        
        embeddings = embeddings + pos_embeddings
        
        # Segment embeddings (if used)
        if self.use_segment and segment_ids is not None:
            segment_embeddings = self.segment_embedding(segment_ids)
            embeddings = embeddings + segment_embeddings
        
        # Apply dropout
        embeddings = self.dropout(embeddings)
        
        return embeddings


class PatchEmbedding(nn.Module):
    """
    Patch embedding for vision transformers (ViT).
    Converts image patches to embeddings.
    Included here for completeness/extensibility.
    """
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        
        self.num_patches = (img_size // patch_size) ** 2
        self.projection = nn.Conv2d(
            in_channels, embed_dim, 
            kernel_size=patch_size, stride=patch_size
        )
        
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize projection weights."""
        nn.init.xavier_uniform_(self.projection.weight)
        if self.projection.bias is not None:
            nn.init.zeros_(self.projection.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert image to patch embeddings.
        
        Args:
            x: Image tensor of shape (batch_size, channels, height, width)
            
        Returns:
            Patch embeddings of shape (batch_size, num_patches, embed_dim)
        """
        # Convolution to get patches
        x = self.projection(x)  # (batch_size, embed_dim, num_patches_sqrt, num_patches_sqrt)
        
        # Flatten spatial dimensions
        x = x.flatten(2)  # (batch_size, embed_dim, num_patches)
        x = x.transpose(1, 2)  # (batch_size, num_patches, embed_dim)
        
        return x