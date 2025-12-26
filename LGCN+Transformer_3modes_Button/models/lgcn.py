import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_activation(name: str) -> nn.Module:
    name = (name or "relu").lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "elu":
        return nn.ELU()
    if name == "leakyrelu":
        return nn.LeakyReLU(0.1)
    if name in ("none", "identity", "linear"):
        return nn.Identity()
    raise ValueError(f"Unknown activation: {name}")


class LGCNLayer(nn.Module):
    """A slightly more configurable LGCN block.

    X: (B, N, Fin) -> (B, N, Fout)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        A_norm: torch.Tensor,
        activation: str = "relu",
        dropout: float = 0.0,
        norm: str = "none",  # none|layer|batch
        residual: bool = False,
        bias: bool = True,
    ):
        super().__init__()
        self.register_buffer("A", A_norm)
        self.linear = nn.Linear(in_features, out_features, bias=bias)

        self.act = _make_activation(activation)
        self.drop = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()

        norm = (norm or "none").lower()
        if norm == "layer":
            self.norm = nn.LayerNorm(out_features)
        elif norm == "batch":
            self.norm = nn.BatchNorm1d(out_features)
        elif norm in ("none", "identity"):
            self.norm = nn.Identity()
        else:
            raise ValueError(f"Unknown norm: {norm}")

        self.use_residual = bool(residual)
        if self.use_residual and in_features != out_features:
            self.res_proj = nn.Linear(in_features, out_features, bias=False)
        else:
            self.res_proj = None

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # Linear projection
        H = self.linear(X)  # (B,N,Fout)
        # Graph propagation
        H = torch.einsum("ij,bjf->bif", self.A, H)  # (B,N,Fout)

        # Residual
        if self.use_residual:
            if self.res_proj is not None:
                H = H + self.res_proj(X)
            else:
                H = H + X

        # Norm
        if isinstance(self.norm, nn.BatchNorm1d):
            B, N, Fout = H.shape
            H = self.norm(H.reshape(B * N, Fout)).reshape(B, N, Fout)
        else:
            H = self.norm(H)

        H = self.act(H)
        H = self.drop(H)
        return H
