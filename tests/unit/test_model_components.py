"""
Unit tests for model components.
"""

import pytest
import torch
import torch.nn as nn
from src.model.components.attention import MultiHeadSelfAttention, RotaryEmbedding
from src.model.components.feedforward import FeedForward, SwiGLU
from src.model.components.normalization import LayerNorm, RMSNorm
from src.model.components.embeddings import TokenEmbedding, LearnedPositionalEmbedding


class TestAttentionComponents:
    """Test attention mechanism components."""
    
    @pytest.fixture
    def attention_layer(self):
        return MultiHeadSelfAttention(
            embed_dim=128,
            num_heads=8,
            dropout=0.1
        )
    
    def test_attention_initialization(self, attention_layer):
        """Test attention layer initialization."""
        assert isinstance(attention_layer, MultiHeadSelfAttention)
        assert attention_layer.embed_dim == 128
        assert attention_layer.num_heads == 8
        assert attention_layer.head_dim == 16  # 128/8
    
    def test_attention_forward_pass(self, attention_layer):
        """Test attention forward pass."""
        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, 128)
        
        output = attention_layer(x)
        
        assert output.shape == (batch_size, seq_len, 128)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_attention_causal_masking(self, attention_layer):
        """Test causal masking functionality."""
        batch_size, seq_len = 1, 5
        x = torch.randn(batch_size, seq_len, 128)
        
        # Test with and without causal masking
        output_causal = attention_layer(x, use_causal_mask=True)
        output_no_causal = attention_layer(x, use_causal_mask=False)
        
        # Both should produce valid outputs
        assert output_causal.shape == output_no_causal.shape
        assert not torch.isnan(output_causal).any()
        assert not torch.isnan(output_no_causal).any()


class TestFeedForwardComponents:
    """Test feedforward components."""
    
    @pytest.fixture
    def ff_layer(self):
        return FeedForward(
            embed_dim=128,
            dropout=0.1,
            expansion_factor=4
        )
    
    @pytest.fixture
    def swiglu_layer(self):
        return SwiGLU(
            embed_dim=128,
            dropout=0.1,
            expansion_factor=2
        )
    
    def test_feedforward_initialization(self, ff_layer):
        """Test feedforward layer initialization."""
        assert isinstance(ff_layer, FeedForward)
        assert ff_layer.embed_dim == 128
        assert ff_layer.intermediate_dim == 512  # 128 * 4
    
    def test_feedforward_forward_pass(self, ff_layer):
        """Test feedforward forward pass."""
        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, 128)
        
        output = ff_layer(x)
        
        assert output.shape == (batch_size, seq_len, 128)
        assert not torch.isnan(output).any()
    
    def test_swiglu_forward_pass(self, swiglu_layer):
        """Test SwiGLU forward pass."""
        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, 128)
        
        output = swiglu_layer(x)
        
        assert output.shape == (batch_size, seq_len, 128)
        assert not torch.isnan(output).any()


class TestNormalizationComponents:
    """Test normalization components."""
    
    @pytest.fixture
    def layernorm_layer(self):
        return LayerNorm(normalized_shape=128)
    
    @pytest.fixture
    def rmsnorm_layer(self):
        return RMSNorm(normalized_shape=128)
    
    def test_layernorm_initialization(self, layernorm_layer):
        """Test LayerNorm initialization."""
        assert isinstance(layernorm_layer, LayerNorm)
        assert layernorm_layer.normalized_shape == 128
    
    def test_rmsnorm_initialization(self, rmsnorm_layer):
        """Test RMSNorm initialization."""
        assert isinstance(rmsnorm_layer, RMSNorm)
        assert rmsnorm_layer.normalized_shape == 128
    
    def test_layernorm_forward_pass(self, layernorm_layer):
        """Test LayerNorm forward pass."""
        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, 128)
        
        output = layernorm_layer(x)
        
        assert output.shape == x.shape
        # Check that normalization worked (mean ≈ 0, std ≈ 1 for each feature)
        feature_means = output.mean(dim=(0, 1))
        feature_stds = output.std(dim=(0, 1))
        
        assert torch.allclose(feature_means, torch.zeros_like(feature_means), atol=1e-5)
        assert torch.allclose(feature_stds, torch.ones_like(feature_stds), atol=1e-1)
    
    def test_rmsnorm_forward_pass(self, rmsnorm_layer):
        """Test RMSNorm forward pass."""
        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, 128)
        
        output = rmsnorm_layer(x)
        
        assert output.shape == x.shape


class TestEmbeddingComponents:
    """Test embedding components."""
    
    @pytest.fixture
    def token_embedding(self):
        return TokenEmbedding(vocab_size=1000, embed_dim=128)
    
    @pytest.fixture
    def positional_embedding(self):
        return LearnedPositionalEmbedding(max_seq_len=512, embed_dim=128)
    
    def test_token_embedding_initialization(self, token_embedding):
        """Test token embedding initialization."""
        assert isinstance(token_embedding, TokenEmbedding)
        assert token_embedding.vocab_size == 1000
        assert token_embedding.embed_dim == 128
    
    def test_positional_embedding_initialization(self, positional_embedding):
        """Test positional embedding initialization."""
        assert isinstance(positional_embedding, LearnedPositionalEmbedding)
        assert positional_embedding.max_seq_len == 512
        assert positional_embedding.embed_dim == 128
    
    def test_token_embedding_forward_pass(self, token_embedding):
        """Test token embedding forward pass."""
        batch_size, seq_len = 2, 10
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        
        output = token_embedding(input_ids)
        
        assert output.shape == (batch_size, seq_len, 128)
        assert not torch.isnan(output).any()
    
    def test_positional_embedding_forward_pass(self, positional_embedding):
        """Test positional embedding forward pass."""
        batch_size, seq_len = 2, 10
        positions = torch.arange(seq_len).unsqueeze(0).repeat(batch_size, 1)
        
        output = positional_embedding(positions)
        
        assert output.shape == (batch_size, seq_len, 128)
        assert not torch.isnan(output).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])