from config import DeepSeekConfig
import torch
import torch.nn as nn
import torch.nn.functional as F



class RotaryEmbedding(nn.Module):
    def __init__(self, config: DeepSeekConfig, base=10000):
        super().__init__()
        self.head_dim = config.hidden_dim // config.n_heads
        self.max_seq_len = config.max_seq_len
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(0, self.max_seq_len, dtype=torch.float32)
        freqs = torch.einsum("i , j -> i j", pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos())
        self.register_buffer("sin", emb.sin())

    def forward(self, seq_len):
        # return cos[:seq_len], sin[:seq_len]
        return self.cos[:seq_len], self.sin[:seq_len]

def rotate_half(x):
    # split x into two halves x1, x2
    # return cat(-x2, x1, dim=-1)
    x1 , x2 = x[...,:x.shape[-1]//2], x[...,x.shape[-1]//2:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(q, k, cos, sin):
    # unsqueeze cos and sin to match (batch, heads, seq_len, head_dim)
    # rotate q and k
    # return q_rot, k_rot
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    def __init__(self, config: DeepSeekConfig):
        super().__init__()
        self.config = config
        self.head_dim = self.config.hidden_dim // self.config.n_heads
        self.linear = nn.Linear(self.config.hidden_dim, self.config.hidden_dim * 3)
        self.rope = RotaryEmbedding(self.config)
        self.register_buffer("mask", torch.triu(torch.ones(self.config.max_seq_len, self.config.max_seq_len), diagonal=1).bool())
        self.linear_out = nn.Linear(self.config.hidden_dim, self.config.hidden_dim)
        self.scale = torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        self.soft = nn.Softmax(dim=-1)
    def forward(self, x):
        qkv = self.linear(x)
        q, k, v = qkv.chunk(3, dim=-1) 
        q = q.view(x.shape[0], x.shape[1], self.config.n_heads, self.head_dim).transpose(1,2)
        k = k.view(x.shape[0], x.shape[1], self.config.n_heads, self.head_dim).transpose(1,2)
        v = v.view(x.shape[0], x.shape[1], self.config.n_heads, self.head_dim).transpose(1,2)
        cos, sin = self.rope(x.shape[1])
        q_rot, k_rot = apply_rope(q, k, cos, sin)
        attention_scores = torch.einsum("b h i d, b h j d -> b h i j", q_rot, k_rot) / self.scale
        attention_scores = attention_scores.masked_fill(self.mask[:x.shape[1], :x.shape[1]], float("-inf"))
        attention_probs = self.soft(attention_scores)
        final_output = torch.einsum("b h i j, b h j d -> b h i d", attention_probs, v)
        final_output = final_output.transpose(1, 2).contiguous().view(x.shape[0], x.shape[1], self.config.hidden_dim)
        final_output = self.linear_out(final_output)
        return final_output
    
class SwiGLU(nn.Module):
    def __init__(self, config: DeepSeekConfig):
        super().__init__()
        self.linear1 = nn.Linear(config.hidden_dim, int(config.hidden_dim * 2))
        self.linear2 = nn.Linear(config.hidden_dim, int(config.hidden_dim * 2))
        self.linear3 = nn.Linear(int(config.hidden_dim * 2), config.hidden_dim)
        self.swish = nn.SiLU()

    def forward(self, x):
        x1 = self.linear1(x)
        x2 = self.linear2(x)
        return self.linear3(self.swish(x1) * x2)
    

class RMSNorm(nn.Module):
    def __init__(self, config:DeepSeekConfig):
        super().__init__()
        self.hidden_size = config.hidden_dim
        self.gamma = nn.Parameter(torch.ones(self.hidden_size))
    def forward(self, x): 
        dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.mean(x**2, dim=-1, keepdim=True,dtype=torch.float32)
        x = x/(rms+1e-8)**(0.5)
        return x.to(dtype) * self.gamma
    

class TransformerBlock(nn.Module):
    def __init__(self, config: DeepSeekConfig):
        super().__init__()

        self.attn = CausalSelfAttention(config)
        self.mlp = SwiGLU(config)
        self.norm1 = RMSNorm(config)
        self.norm2 = RMSNorm(config)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
    

class DeepSeek(nn.Module):
    def __init__(self, config: DeepSeekConfig):
        super().__init__()
        self.config = config
        self.hidden_dim = self.config.hidden_dim
        self.max_seq_len = self.config.max_seq_len
        self.n_heads = self.config.n_heads
        self.embedding = nn.Embedding(self.config.vocab_size, self.hidden_dim)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(self.config)
            for _ in range(self.config.n_layers)
        ])
        self.ln = RMSNorm(self.config)
        self.head = nn.Linear(self.hidden_dim, self.config.vocab_size)
        self.head.weight = self.embedding.weight

    def forward(self, x):
        x = self.embedding(x) 
        for block in self.transformer_blocks:
            x = block(x)
        x = self.ln(x)
        return self.head(x)