from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttentionWithBestHead(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.5):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能整除 num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.best_head_proj = nn.Linear(self.d_k, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, D = x.shape
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        def split_heads(t):
            return t.view(B, L, self.num_heads, self.d_k).transpose(1, 2)

        Qh = split_heads(Q)
        Kh = split_heads(K)
        Vh = split_heads(V)

        scores = torch.matmul(Qh, Kh.transpose(-2, -1)) / np.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        head_outputs = torch.matmul(attn, Vh)

        concat = head_outputs.transpose(1, 2).contiguous().view(B, L, D)
        attn_out = self.W_o(concat)

        l1_per_head = attn.abs().sum(dim=(-1, -2))
        best_head_idx = torch.argmax(l1_per_head, dim=-1)

        best_head_out = []
        for b in range(B):
            h_idx = best_head_idx[b]
            best_head_out.append(head_outputs[b, h_idx])
        best_head_out = torch.stack(best_head_out, dim=0)

        best_head_proj = self.best_head_proj(best_head_out)

        final_out = attn_out + best_head_proj
        return final_out

class TransformerEncoderLayerCustom(nn.Module):
    def __init__(self,
                 d_model: int,
                 num_heads: int,
                 d_ff: int = 256,
                 dropout: float = 0.5):
        super().__init__()
        self.self_attn = MultiHeadSelfAttentionWithBestHead(
            d_model=d_model, num_heads=num_heads, dropout=dropout
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_out = self.self_attn(x, mask=mask)
        x = self.norm1(x + self.dropout1(attn_out))

        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_out))
        return x
