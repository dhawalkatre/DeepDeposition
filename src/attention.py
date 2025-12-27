import torch
from torch import nn
from torch.nn import functional as F
import math

class SelfAttention(nn.Module):
    def __init__(self, n_heads: int, d_embed: int, in_proj_bias= True, out_proj_bias= True):
        super().__init__()

        self.in_proj = nn.Linear(d_embed, 3 * d_embed, bias=in_proj_bias)
        self.out_proj = nn.Linear(d_embed, d_embed, bias=out_proj_bias)
        self.n_heads = n_heads
        self.d_head = d_embed // n_heads

    def forward(self, x: torch.Tensor, causal_mask: bool = False) -> torch.Tensor:
        # x: (Batch_size, Seq_len, Dim)

        input_shape = x.shape
        batch_size, sequence_length, d_embed = input_shape

        interim_shape = (batch_size, sequence_length, self.n_heads, self.d_head)

        # (Batch_size, seq_len, Dim) -> (Batch_size, seq_len, dim*3) -> 3 tensors of shape (Batch_size, seq_len, dim)
        q, k, v = self.in_proj(x).chunk(3, dim=-1)

        # H = heads
        # (Batch_size, seq_len, dim) -> (Batch_size, seq_len, H, dim/H) -> (Batch_size, H, seq_len, dim/H)
        q = q.view(interim_shape).transpose(1,2)
        k = k.view(interim_shape).transpose(1,2)
        v = v.view(interim_shape).transpose(1,2)

        # (Batch_size, H, seq_len, seq_len)
        weight = q @ k.transpose(-1, -2)

        if causal_mask:
            # Mask where the upper triangle (Above the principle diagonal) is made of 1
            mask = torch.ones_like(weight, dtype = torch.bool).triu(1)
            weight.masked_fill_(mask, -torch.inf)

        weight /= math.sqrt(self.d_head)
        weight = F.softmax(weight, dim = -1)

        # (Batch_size, H, seq_len, seq_len) @ (Batch_size, H, seq_len, dim/H) -> (Batch_size, H, seq_len, Dim/H)
        output = weight @ v

        # (Batch_size, H, seq_len, dim/H) -> (Batch_size, seq_len, H, dim/H)
        output = output.transpose(1, 2)

        output = output.reshape(input_shape)

        output = self.out_proj(output)

        # (Batch_size, seq_len, Dim)
        return output


class CrossAttention(nn.Module):
    def __init__(self, n_heads: int, d_embd: int, d_cross: int, in_proj_bias=True, out_proj_bias=True):
        super().__init__()
        self.q_proj = nn.Linear(d_embd, d_embd, bias=in_proj_bias)
        self.k_proj = nn.Linear(d_cross, d_embd, bias=in_proj_bias)
        self.v_proj = nn.Linear(d_cross, d_embd, bias=in_proj_bias)

        self.out_proj = nn.Linear(d_embd, d_embd, bias=out_proj_bias)

        self.n_heads = n_heads
        self.d_head = d_embd // n_heads


    def forward(self, x, y):
        # x:(latent): (Batch_size, Seq_len_Q, Dim_Q)
        # y:(context): (Batch_size, Seq_len_KV, Dim_KV) = (Batch_size, 77, 768)

        input_shape = x.shape
        batch_size, sequence_length, d_embd = input_shape

        interim_shape = (batch_size, -1, self.n_heads, self.d_head)

        # Multiply query by Wq
        q = self.q_proj(x)
        k = self.k_proj(y)
        v = self.v_proj(y)

        q = q.view(interim_shape).transpose(1,2)
        k = k.view(interim_shape).transpose(1,2)
        v = v.view(interim_shape).transpose(1,2)

        weight = q @ k.transpose(-1, -2)

        weight /= math.sqrt(self.d_head)

        weight = F.softmax(weight, dim=-1)

        output = weight @ v

        output = output.transpose(1, 2).contiguous()

        output = output.view(input_shape)

        output = self.out_proj(output)

        return output


"""
Self Attention is used for the latent space to learn dependencies between the tokens of the latent space.
Cross Attention is used for the latent space to learn dependencies with the context (the image).
The latent space is the output of the encoder, and the context is the input image.
The attention blocks are similar to transformer structure, only cross attention block is used 
for dependencies between the latent space and the context.
"""