"""
Main MiniGPT model architecture implementation.
Combines all components into a complete transformer model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass

# Import components
from ..components.attention import MultiHeadSelfAttention
from ..components.feedforward import FeedForward, SwiGLU
from ..components.normalization import LayerNorm, RMSNorm
from ..components.embeddings import CombinedEmbedding


@dataclass
class MiniGPTConfig:
    """Configuration class for MiniGPT model."""
    # Model architecture
    vocab_size: int = 5000
    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 6
    max_seq_len: int = 512
    
    # Regularization
    dropout: float = 0.1
    attention_dropout: float = 0.1
    
    # Attention variants
    use_rope: bool = False
    use_flash_attention: bool = False
    use_alibi: bool = False
    
    # Normalization
    norm_type: str = "layer_norm"  # "layer_norm" or "rms_norm"
    
    # Feedforward
    ff_type: str = "standard"  # "standard", "swiglu", "glu"
    ff_expansion_factor: int = 4
    
    # Initialization
    initializer_range: float = 0.02
    
    # Inference
    use_cache: bool = True
    pad_token_id: Optional[int] = None


class TransformerBlock(nn.Module):
    """
    Single transformer block combining attention and feedforward components.
    """
    
    def __init__(self, config: MiniGPTConfig):
        super().__init__()
        self.config = config
        
        # Self-attention layer
        self.attention = MultiHeadSelfAttention(
            embed_dim=config.embed_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
            attention_dropout=config.attention_dropout,
            use_rope=config.use_rope,
            use_flash_attention=config.use_flash_attention,
        )
        
        # Feedforward layer
        if config.ff_type == "swiglu":
            self.feedforward = SwiGLU(
                embed_dim=config.embed_dim,
                dropout=config.dropout,
                expansion_factor=config.ff_expansion_factor,
            )
        else:
            self.feedforward = FeedForward(
                embed_dim=config.embed_dim,
                dropout=config.dropout,
                expansion_factor=config.ff_expansion_factor,
                activation="gelu",
            )
        
        # Normalization layers
        if config.norm_type == "rms_norm":
            norm_class = RMSNorm
        else:
            norm_class = LayerNorm
            
        self.norm1 = norm_class(config.embed_dim)
        self.norm2 = norm_class(config.embed_dim)
        
        # Dropout for residual connections
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_causal_mask: bool = True,
    ) -> torch.Tensor:
        """
        Forward pass of transformer block.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            attention_mask: Optional attention mask
            use_causal_mask: Whether to apply causal masking
            
        Returns:
            Output tensor of same shape as input
        """
        # Self-attention with residual connection
        attn_out = self.attention(
            self.norm1(x),
            attention_mask=attention_mask,
            use_causal_mask=use_causal_mask,
        )
        x = x + attn_out
        
        # Feedforward with residual connection
        ff_out = self.feedforward(self.norm2(x))
        x = x + ff_out
        
        return x


class MiniGPT(nn.Module):
    """
    Complete MiniGPT model implementation.
    
    Features:
    - Configurable architecture parameters
    - Multiple attention variants (standard, RoPE, ALiBi)
    - Different normalization schemes (LayerNorm, RMSNorm)
    - Various feedforward types (Standard, SwiGLU)
    - Support for inference with caching
    - Proper weight initialization
    """
    
    def __init__(self, config: MiniGPTConfig):
        super().__init__()
        self.config = config
        
        # Embedding layer
        self.embedding = CombinedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.embed_dim,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
            padding_idx=config.pad_token_id,
        )
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_layers)
        ])
        
        # Final normalization
        if config.norm_type == "rms_norm":
            self.final_norm = RMSNorm(config.embed_dim)
        else:
            self.final_norm = LayerNorm(config.embed_dim)
        
        # Output head
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        
        # Weight tying: share embedding and output weights
        self.lm_head.weight = self.embedding.token_embedding.embedding.weight
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights following best practices."""
        # Already initialized in components, but we can add custom initialization here
        # For example, scale final layer initialization
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=self.config.initializer_range)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the model.
        
        Args:
            input_ids: Token IDs of shape (batch_size, seq_len)
            attention_mask: Attention mask of shape (batch_size, seq_len)
            labels: Target labels for language modeling (batch_size, seq_len)
            return_dict: Whether to return dict or tuple
            
        Returns:
            Dictionary containing logits and optionally loss
        """
        batch_size, seq_len = input_ids.shape
        
        # Create causal attention mask
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=input_ids.device))
        causal_mask = causal_mask.view(1, 1, seq_len, seq_len)
        
        # Combine with attention mask if provided
        if attention_mask is not None:
            # Expand attention mask to match causal mask dimensions
            attention_mask = attention_mask.view(batch_size, 1, 1, seq_len)
            combined_mask = causal_mask * attention_mask
        else:
            combined_mask = causal_mask
        
        # Apply embeddings
        hidden_states = self.embedding(input_ids)
        
        # Pass through transformer blocks
        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                attention_mask=combined_mask,
                use_causal_mask=True,
            )
        
        # Apply final normalization
        hidden_states = self.final_norm(hidden_states)
        
        # Compute logits
        logits = self.lm_head(hidden_states)
        
        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift logits and labels for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # Flatten for cross-entropy loss
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
        
        if return_dict:
            return {
                "logits": logits,
                "loss": loss,
                "hidden_states": hidden_states,
            }
        else:
            return (logits, loss)
    
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        do_sample: bool = True,
    ) -> torch.Tensor:
        """
        Generate text using the trained model.
        
        Args:
            input_ids: Initial token IDs (batch_size, seq_len)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k filtering
            top_p: Nucleus sampling threshold
            repetition_penalty: Penalty for repeated tokens
            do_sample: Whether to sample or take argmax
            
        Returns:
            Generated token IDs of shape (batch_size, seq_len + max_new_tokens)
        """
        self.eval()
        batch_size, seq_len = input_ids.shape
        
        generated = input_ids.clone()
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Get logits for the last token
                outputs = self.forward(generated, return_dict=True)
                next_token_logits = outputs["logits"][:, -1, :]  # (batch_size, vocab_size)
                
                # Apply repetition penalty
                if repetition_penalty != 1.0:
                    for batch_idx in range(batch_size):
                        for token_id in set(generated[batch_idx].tolist()):
                            if token_id < next_token_logits.shape[-1]:
                                if next_token_logits[batch_idx, token_id] < 0:
                                    next_token_logits[batch_idx, token_id] *= repetition_penalty
                                else:
                                    next_token_logits[batch_idx, token_id] /= repetition_penalty
                
                # Apply temperature
                if temperature != 1.0:
                    next_token_logits = next_token_logits / temperature
                
                # Top-k filtering
                if top_k is not None:
                    top_k = min(top_k, next_token_logits.size(-1))
                    values, indices = torch.topk(next_token_logits, k=top_k)
                    # Set all other logits to -inf
                    next_token_logits = torch.full_like(next_token_logits, float('-inf')).scatter_(
                        -1, indices, values
                    )
                
                # Top-p (nucleus) filtering
                if top_p is not None and top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    # Remove tokens with cumulative probability above threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    # Keep at least one token
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    # Scatter to original indices
                    indices_to_remove = sorted_indices.scatter(
                        -1, sorted_indices, sorted_indices_to_remove
                    )
                    next_token_logits = next_token_logits.masked_fill(indices_to_remove, float('-inf'))
                
                # Sample or take argmax
                if do_sample:
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token_id = torch.multinomial(probs, num_samples=1)
                else:
                    next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                # Append to generated sequence
                generated = torch.cat([generated, next_token_id], dim=1)
                
                # Truncate if we exceed max sequence length
                if generated.shape[1] > self.config.max_seq_len:
                    generated = generated[:, -self.config.max_seq_len:]
        
        return generated
    
    def get_num_parameters(self, only_trainable: bool = False) -> int:
        """Get total number of parameters."""
        if only_trainable:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        else:
            return sum(p.numel() for p in self.parameters())
    
    def estimate_flops(self, seq_len: int) -> int:
        """
        Estimate FLOPs for a forward pass.
        
        Args:
            seq_len: Sequence length
            
        Returns:
            Estimated FLOPs
        """
        config = self.config
        embed_dim = config.embed_dim
        num_heads = config.num_heads
        head_dim = embed_dim // num_heads
        num_layers = config.num_layers
        
        # Attention FLOPs per layer
        # QKV projection: 3 * seq_len * embed_dim * embed_dim
        # Attention computation: 2 * seq_len^2 * embed_dim
        # Output projection: seq_len * embed_dim * embed_dim
        attn_flops = 4 * seq_len * embed_dim * embed_dim + 2 * seq_len * seq_len * embed_dim
        
        # FFN FLOPs per layer
        # Two linear layers with expansion factor
        ffn_flops = 2 * seq_len * embed_dim * embed_dim * config.ff_expansion_factor
        
        # Total per layer
        layer_flops = attn_flops + ffn_flops
        
        # Total for all layers
        total_flops = layer_flops * num_layers
        
        return total_flops
    
    def save_pretrained(self, save_directory: str):
        """Save model and configuration."""
        import os
        import json
        
        os.makedirs(save_directory, exist_ok=True)
        
        # Save model weights
        torch.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))
        
        # Save configuration
        config_dict = {
            "vocab_size": self.config.vocab_size,
            "embed_dim": self.config.embed_dim,
            "num_heads": self.config.num_heads,
            "num_layers": self.config.num_layers,
            "max_seq_len": self.config.max_seq_len,
            "dropout": self.config.dropout,
            "attention_dropout": self.config.attention_dropout,
            "use_rope": self.config.use_rope,
            "use_flash_attention": self.config.use_flash_attention,
            "norm_type": self.config.norm_type,
            "ff_type": self.config.ff_type,
            "ff_expansion_factor": self.config.ff_expansion_factor,
        }
        
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)
    
    @classmethod
    def from_pretrained(cls, model_path: str) -> "MiniGPT":
        """Load model from saved checkpoint."""
        import os
        import json
        
        # Load configuration
        with open(os.path.join(model_path, "config.json"), "r") as f:
            config_dict = json.load(f)
        
        config = MiniGPTConfig(**config_dict)
        
        # Create model
        model = cls(config)
        
        # Load weights
        state_dict = torch.load(os.path.join(model_path, "pytorch_model.bin"), map_location="cpu")
        model.load_state_dict(state_dict)
        
        return model