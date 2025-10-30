import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelArgs:

    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: Optional[int] = None
    vocab_size: int = -1
    multiple_of: int = 256
    ffn_dim_multiplier: Optional[float] = None
    norm_eps: float = 1e-5
    max_batch_size: int = 32
    max_seq_len: int = 2048
    device: str = None

def precompute_theta_pos_frequencies(head_dim: int, seq_len: int, device: str, theta: float = 10000.0):

    assert head_dim % 2 == 0, "Head dimension must be divisible by 2."

    #theta_i = 10000 ^ (-2(i-1)/dim) for i = [1, 2, 3,..., dim / 2]    # 2(i-1) = [0, 2, 4, 6, ..., head_dim - 2]
    theta_numerator = torch.arange(0, head_dim, 2).float()             # [0, 2, 4, 6, ..., head_dim -2]
    theta = 1.0 / (theta ** (theta_numerator / head_dim)).to(device)   # shape: (head_dim/2)
    m = torch.arange(seq_len, device = device)
    freqs = torch.outer(m, theta).float()                              # shape: (seq_len, head_dim / 2)
    freqs_complex = torch.polar(torch.ones_like(freqs), freqs)         # torch.polar(magnitude, angle)

    return freqs_complex                                               # shape: (seq_len, head_dim / 2)


def apply_rotary_embeddings(x: torch.Tensor, freqs_complex: torch.Tensor, device: str):
    
    # shape of x: (batch, seq_len, h, head_dim)                                  # seq_len != 1 here(?)
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))   # (batch, seq_len, h, head_dim / 2)
    freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2)                      # (1, seq_len, 1, head_dim / 2)
    x_rotated = x_complex * freqs_complex                                        # (batch, seq_len, h, head_dim / 2)
    x_out = torch.view_as_real(x_rotated)                                        # (batch, seq_len, h, head_dim / 2, 2)
    x_out = x_out.reshape(*x.shape)                                              # (batch, seq_len, h, head_dim)

    return x_out.type_as(x).to(device)

def repeat_kv(x: torch.Tensor, n_rep: int):
    
    batch_size, seq_len, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    else:
        return (
            x[:,:,:,None, :]
            .expand(batch_size, seq_len, n_kv_heads, n_rep, head_dim)
            .reshape(batch_size, seq_len, n_kv_heads * n_rep, head_dim)         # n_kv_heads * n_rep = n_heads
        )
    
class RMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor):
        return x * torch.rsqrt(x.pow(2).mean(dim = -1, keepdim = True) + self.eps)
    
    def forward(self, x: torch.Tensor):
        return self.weight * self._norm(x.float()).type_as(x)
    

class SelfAttention(nn.Module):

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        self.n_heads_q = args.n_heads
        self.n_rep = self.n_heads_q // self.n_kv_heads
        self.head_dim = args.dim // args.n_heads

        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias = False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias = False)
        self.wv = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias = False)
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias = False)

        self.cache_k = torch.zeros((args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim))
        self.cache_v = torch.zeros((args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim))


    def forward(self, x: torch.Tensor, start_pos: int, freqs_complex: torch.Tensor):

        batch_size, seq_len, _ = x.shape                                            # (batch, 1, dim)
        xq = self.wq(x)                                                             # (batch, 1, h_q, head_dim)
        xk = self.wk(x)                                                             # (batch, 1, h_kv, head_dim)
        xv = self.wv(x)                                                             # (batch, 1, h_kv, head_dim)

        xq = xq.view(batch_size, seq_len, self.n_heads_q, self.head_dim)
        xk = xk.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        xv = xv.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)

        xq = apply_rotary_embeddings(xq, freqs_complex, device = x.device)
        xk = apply_rotary_embeddings(xk, freqs_complex, device = x.device)

        self.cache_k[:batch_size, start_pos: start_pos + seq_len] = xk
        self.cache_v[:batch_size, start_pos: start_pos + seq_len] = xv

        keys = self.cache_k[:batch_size, 0: start_pos + seq_len]                    # seq_len of keys and values is no more 1
        values = self.cache_v[:batch_size, 0: start_pos + seq_len]

        keys = repeat_kv(keys, self.n_rep)                                          # (batch, seq_len_kv, h_q, head_dim)
        values = repeat_kv(values, self.n_rep)                                      # (batch, seq_len_kv, h_q, head_dim)

        xq = xq.transpose(1,2)                                                      # (batch, h_q, 1, head_dim)
        keys = keys.transpose(1,2)                                                  # (batch, h_q, seq_len_kv, head_dim)
        values = values.transpose(1,2)                                              # (batch, h_q, seq_len_kv, head_dim)

        scores = torch.matmul(xq, keys.transpose(2,3)) / math.sqrt(self.head_dim)   # (batch, h_q, 1, seq_len_kv)
        scores = F.softmax(scores.float(), dim = -1).type_as(xq)

        output = torch.matmul(scores, values)                                       # (batch, h_q, 1, head_dim)
        output = output.transpose(1,2).contiguous().view(batch_size, seq_len, -1)   # (batch, 1, dim)

        return self.wo(output)
    
class FeedForward(nn.Module):

    def __init__(self, args: ModelArgs):
        super().__init__()
        hidden_dim = 4 * args.dim
        hidden_dim = int(2 * hidden_dim / 3)
        if args.ffn_dim_multiplier is not None:
            hidden_dim = int(args.ffn_dim_multiplier * hidden_dim)

        hidden_dim = args.multiple_of * ((hidden_dim + args.multiple_of - 1) // args.multiple_of)

        self.w1 = nn.Linear(args.dim, hidden_dim, bias = False)
        self.w2 = nn.Linear(hidden_dim, args.dim, bias = False)
        self.w3 = nn.Linear(args.dim, hidden_dim, bias = False)

    def forward(self, x: torch.Tensor):
        swish = F.silu(self.w1(x))
        x_V = self.w3(x)
        x = swish * x_V
        x = self.w2(x)
        return x
    
class EncoderBlock(nn.Module):

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads

        self.attention = SelfAttention(args)
        self.feed_forward = FeedForward(args)

        self.attention_norm = RMSNorm(args.dim, eps = args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps = args.norm_eps)

    def forward(self, x: torch.Tensor, start_pos: int, freqs_complex: torch.Tensor):
        h = x + self.attention.forward(self.attention_norm(x), start_pos, freqs_complex)
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out
    
class Transformer(nn.Module):

    def __init__(self, args: ModelArgs):
        super().__init__()

        assert args.vocab_size != -1, "Vcab size must be set"
        
        self.args = args
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layers
        self.tok_embeddings = nn.Embedding(self.vocab_size, args.dim)
        
        self.layers = nn.ModuleList()
        for _ in range(args.n_layers):
            self.layers.append(EncoderBlock(args))

        self.norm = RMSNorm(args.dim, eps = args.norm_eps)
        self.output = nn.Linear(args.dim, self.vocab_size, bias = False)

        self.freqs_complex = precompute_theta_pos_frequencies(self.args.dim // self.args.n_heads, self.args.max_seq_len * 2, device = self.args.device)

    def forward(self, tokens: torch.Tensor, start_pos: int):
        batch_size, seq_len = tokens.shape
        assert seq_len == 1, "Only one token at a tie can be processed."

        h = self.tok_embeddings(tokens)
        freqs_complex = self.freqs_complex[start_pos: start_pos + seq_len]
        for layer in self.layers:
            h = layer(h, start_pos, freqs_complex)
        h = self.norm(h)
        output = self.output(h).float()

        return output