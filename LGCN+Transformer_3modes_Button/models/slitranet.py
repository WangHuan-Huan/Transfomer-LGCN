import math
import torch
import torch.nn as nn

from models.lgcn import LGCNLayer
from models.transformer import TransformerEncoderLayerCustom


class SLiTRANet(nn.Module):
    def __init__(
        self,
        *,
        A_norm: torch.Tensor,
        # LGCN
        in_features_lgcn: int = 256,
        hidden1: int = 128,
        hidden2: int = 64,
        lgcn_activation: str = "relu",
        lgcn_dropout: float = 0.0,
        lgcn_norm: str = "none",
        lgcn_residual: bool = False,
        # Transformer
        d_model: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.5,
        ff_mult: int = 4,
        d_ff: int = 128,
        # Tokenization
        token_groups: int = 6,
        pooling: str = "mean",  # mean|max|cls|attn
        # Head
        mlp_hidden: int = 64,
        num_classes: int = 2,
    ):
        super().__init__()
        self.A_norm = A_norm

        self.in_features_lgcn = int(in_features_lgcn)
        self.hidden1 = int(hidden1)
        self.hidden2 = int(hidden2)

        self.lgcn1 = LGCNLayer(
            self.in_features_lgcn, self.hidden1,
            A_norm=A_norm,
            activation=lgcn_activation,
            dropout=lgcn_dropout,
            norm=lgcn_norm,
            residual=lgcn_residual,
        )
        self.lgcn2 = LGCNLayer(
            self.hidden1, self.hidden2,
            A_norm=A_norm,
            activation=lgcn_activation,
            dropout=lgcn_dropout,
            norm=lgcn_norm,
            residual=lgcn_residual,
        )

        self.d_model = int(d_model)
        self.token_groups = int(token_groups)
        self.pooling = (pooling or "mean").lower()

        total_feat = self.hidden1 + self.hidden2
        if total_feat != self.token_groups * self.d_model:
            raise ValueError(
                f"(hidden1+hidden2) must equal token_groups*d_model, got {total_feat} vs {self.token_groups}*{self.d_model}={self.token_groups*self.d_model}.\n"
                f"Fix by tuning one of: hidden1/hidden2/token_groups/d_model."
            )

        if ff_mult and ff_mult > 0:
            d_ff_eff = self.d_model * int(ff_mult)
        else:
            d_ff_eff = int(d_ff)

        self.transformer_layers = nn.ModuleList(
            [
                TransformerEncoderLayerCustom(
                    d_model=self.d_model,
                    num_heads=num_heads,
                    d_ff=d_ff_eff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.dropout = nn.Dropout(dropout)

        # optional pooling params
        if self.pooling == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.d_model))
            nn.init.normal_(self.cls_token, std=0.02)
        else:
            self.cls_token = None

        if self.pooling == "attn":
            self.pool_q = nn.Parameter(torch.zeros(self.d_model))
            nn.init.normal_(self.pool_q, std=0.02)
        else:
            self.pool_q = None

        self.fc = nn.Sequential(
            nn.Linear(self.d_model, int(mlp_hidden)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(int(mlp_hidden), int(num_classes)),
        )

    def _pool(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: (B, L, D)
        if self.pooling == "mean":
            return seq.mean(dim=1)
        if self.pooling == "max":
            return seq.max(dim=1).values
        if self.pooling == "cls":
            return seq[:, 0]
        if self.pooling == "attn":
            # attention pooling with a learnable query vector
            # weights: (B, L)
            q = self.pool_q / math.sqrt(seq.shape[-1])
            weights = torch.softmax(torch.einsum("bld,d->bl", seq, q), dim=1)
            return torch.einsum("bl,bld->bd", weights, seq)
        raise ValueError(f"Unknown pooling: {self.pooling}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, T)
        h1 = self.lgcn1(x)
        h2 = self.lgcn2(h1)
        h_cat = torch.cat([h1, h2], dim=-1)  # (B,N,hidden1+hidden2)

        B, N, _ = h_cat.shape

        # tokenize: (B,N,token_groups,d_model) -> (B, token_groups*N, d_model)
        h_cat = h_cat.view(B, N, self.token_groups, self.d_model).permute(0, 2, 1, 3)
        seq = h_cat.reshape(B, self.token_groups * N, self.d_model)

        if self.pooling == "cls":
            cls = self.cls_token.expand(B, -1, -1)
            seq = torch.cat([cls, seq], dim=1)

        for layer in self.transformer_layers:
            seq = layer(seq)

        pooled = self._pool(seq)
        logits = self.fc(self.dropout(pooled))
        return logits
