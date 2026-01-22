import pytest
import torch
from model import MiniGPT, SelfAttention, FeedForward, TransformerBlock


class TestModelComponents:
    def test_self_attention_forward(self):
        embed_dim = 64
        num_heads = 4
        batch_size = 2
        seq_len = 10
        
        attn = SelfAttention(embed_dim, num_heads)
        x = torch.randn(batch_size, seq_len, embed_dim)
        output = attn(x)
        
        assert output.shape == x.shape
    
    def test_feed_forward_forward(self):
        embed_dim = 64
        batch_size = 2
        seq_len = 10
        
        ff = FeedForward(embed_dim)
        x = torch.randn(batch_size, seq_len, embed_dim)
        output = ff(x)
        
        assert output.shape == x.shape
    
    def test_transformer_block_forward(self):
        embed_dim = 64
        num_heads = 4
        batch_size = 2
        seq_len = 10
        
        block = TransformerBlock(embed_dim, num_heads)
        x = torch.randn(batch_size, seq_len, embed_dim)
        output = block(x)
        
        assert output.shape == x.shape


class TestMiniGPT:
    def test_minigpt_forward(self):
        vocab_size = 100
        embed_dim = 64
        num_heads = 4
        num_layers = 2
        max_seq_len = 32
        batch_size = 2
        seq_len = 10
        
        model = MiniGPT(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            max_seq_len=max_seq_len
        )
        
        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        output = model(x)
        
        assert output.shape == (batch_size, seq_len, vocab_size)
    
    def test_minigpt_generate(self):
        vocab_size = 100
        embed_dim = 64
        num_heads = 4
        num_layers = 2
        max_seq_len = 32
        batch_size = 1
        seq_len = 5
        
        model = MiniGPT(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            max_seq_len=max_seq_len
        )
        model.eval()
        
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
        output = model.generate(input_ids, max_new_tokens=10)
        
        assert output.shape == (batch_size, seq_len + 10)
    
    def test_model_parameter_count(self):
        vocab_size = 1000
        embed_dim = 128
        num_heads = 8
        num_layers = 4
        
        model = MiniGPT(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers
        )
        
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
