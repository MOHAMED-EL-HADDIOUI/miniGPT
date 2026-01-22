import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len=512):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len_cached = max_seq_len
        t = torch.arange(max_seq_len, device=self.inv_freq.device).type_as(
            self.inv_freq
        )
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    def forward(self, x, seq_len=None):
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len, x.device)
        return (
            self.cos_cached[:, :, :seq_len, :],
            self.sin_cached[:, :, :seq_len, :],
        )

    def _set_cos_sin_cache(self, seq_len, device):
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class SelfAttention(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.1,
        use_rope=False,
        use_flash_attention=False,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.use_rope = use_rope
        self.use_flash_attention = use_flash_attention

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        if use_rope:
            self.rotary_emb = RotaryEmbedding(self.head_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.qkv.bias)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, mask=None):
        B, T, C = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            cos, sin = self.rotary_emb(v, seq_len=T)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.use_flash_attention and hasattr(F, "scaled_dot_product_attention"):
            attn_output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

            if mask is not None:
                scores = scores.masked_fill(mask == 0, float("-inf"))

            attn = F.softmax(scores, dim=-1)
            attn = self.attn_dropout(attn)
            attn_output = attn @ v

        out = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out(out))


class FeedForward(nn.Module):
    def __init__(self, embed_dim, dropout=0.1, expansion_factor=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * expansion_factor),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * expansion_factor, embed_dim),
            nn.Dropout(dropout),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.xavier_uniform_(self.net[3].weight)
        nn.init.zeros_(self.net[3].bias)

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.1,
        attention_dropout=0.1,
        use_rope=False,
        use_flash_attention=False,
    ):
        super().__init__()
        self.attn = SelfAttention(
            embed_dim,
            num_heads,
            dropout=attention_dropout,
            use_rope=use_rope,
            use_flash_attention=use_flash_attention,
        )
        self.ff = FeedForward(embed_dim, dropout=dropout)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=256,
        num_heads=8,
        num_layers=6,
        max_seq_len=512,
        dropout=0.1,
        attention_dropout=0.1,
        use_rope=False,
        use_flash_attention=False,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.use_rope = use_rope

        self.token_emb = nn.Embedding(vocab_size, embed_dim)

        if not use_rope:
            self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
            nn.init.normal_(self.pos_emb.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim,
                    num_heads,
                    dropout,
                    attention_dropout,
                    use_rope,
                    use_flash_attention,
                )
                for _ in range(num_layers)
            ]
        )

        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_emb.weight, std=0.02)
        nn.init.normal_(self.head.weight, std=0.02)

    def forward(self, x, return_cache=False, past_key_values=None):
        B, T = x.shape

        if not self.use_rope:
            positions = torch.arange(T, device=x.device)
            x = self.token_emb(x) + self.pos_emb(positions)
        else:
            x = self.token_emb(x)

        causal_mask = torch.tril(torch.ones(T, T, device=x.device))
        causal_mask = causal_mask.view(1, 1, T, T)

        all_key_values = [] if return_cache else None

        for i, block in enumerate(self.blocks):
            if past_key_values is not None and return_cache:
                past_kv = past_key_values[i]
            else:
                past_kv = None

            x = block(x, causal_mask)

            if return_cache:
                all_key_values.append(None)

        x = self.ln_f(x)
        logits = self.head(x)

        if return_cache:
            return logits, all_key_values
        return logits

    def generate(
        self,
        input_ids,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
        top_p=0.9,
        repetition_penalty=1.0,
        use_cache=True,
    ):
        self.eval()
        batch_size, seq_len = input_ids.shape
        generated = input_ids.clone()

        past_key_values = None if use_cache else None

        with torch.no_grad():
            for _ in range(max_new_tokens):
                if use_cache and past_key_values is not None:
                    input_ids = generated[:, -1:]

                if use_cache:
                    logits, past_key_values = self(
                        input_ids, return_cache=True, past_key_values=past_key_values
                    )
                else:
                    logits = self(generated)

                next_token_logits = logits[:, -1, :]

                if repetition_penalty > 1.0:
                    for token_id in set(generated[0].tolist()):
                        if token_id < next_token_logits.shape[-1]:
                            next_token_logits[:, token_id] /= repetition_penalty

                if temperature != 1.0:
                    next_token_logits = next_token_logits / temperature

                if top_k is not None:
                    values, indices = torch.topk(next_token_logits, k=top_k)
                    next_token_logits = torch.full_like(
                        next_token_logits, float("-inf")
                    )
                    next_token_logits.scatter_(-1, indices, values)

                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(
                        next_token_logits, descending=True
                    )
                    cumulative_probs = torch.cumsum(
                        F.softmax(sorted_logits, dim=-1), dim=-1
                    )
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[
                        ..., :-1
                    ].clone()
                    sorted_indices_to_remove[..., 0] = False
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    next_token_logits.scatter_(-1, indices_to_remove, float("-inf"))

                probs = F.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)

                generated = torch.cat([generated, next_token_id], dim=1)

                if generated.shape[1] >= self.max_seq_len:
                    generated = generated[:, -self.max_seq_len :]

        return generated
