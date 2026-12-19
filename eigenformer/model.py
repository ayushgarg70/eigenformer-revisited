"""Exact full-spectrum attention with an optional query-conditioned filter bank.

Graph structure is consumed inside attention. No node IDs, LapPE, RWSE, SPD,
or precomputed relative-position feature vectors are concatenated to inputs.
Spectral biases can nevertheless be called relative encodings under a broad
definition; see the research notes for this terminology limitation.
"""
from dataclasses import dataclass, replace
import math

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 64
    heads: int = 4
    layers: int = 4
    filter_hidden: int = 24
    filter_rank: int = 4
    filter_basis: str = "raw"  # raw | chebyshev (features of eigenvalues, not node PEs)
    filter_order: int = 8
    conditioning: str = "query"  # static | static-multi | query
    content_attention: bool = False  # Already present as an option in the 2024 paper.
    edge_values: bool = True
    edge_updates: bool = False
    kernel_values: bool = False  # Separate ablation: structural information in messages.
    degree_scaling: bool = True
    dropout: float = 0.0
    attention_dropout: float = 0.0
    node_vocab: int = 28
    edge_vocab: int = 4  # 0 = absent edge, 1..3 = ZINC edge types.
    input_dim: int = 0  # >0 uses continuous node features instead of an embedding.
    output_dim: int = 1
    pooling: str = "sum"  # sum | mean | node
    attention: str = "spectral"  # spectral | fm (feature-modulated pair attention)
    filter_family: str = "mlp"  # mlp | affine (control: f(lambda)=a+b*lambda, so K=aI+bL, one hop)
    fm_pair_dim: int = 16
    fm_modulate: bool = True  # (W_Q x_i + W_K x_j) * p_ij term; False is the no-modulation control
    fm_endpoint_degrees: bool = True
    fm_pair_values: bool = True  # W_z z_ij added to messages
    fm_activation: str = "soft-sqrt"  # soft-sqrt | silu | legacy-signed-sqrt (discontinuous at 0)
    # Later options; the defaults reproduce the pre-LayerNorm models exactly.
    norm: str = "layer-pre"  # layer-pre | batch-post (BatchNorm after each residual, no final norm)
    filter_per_head: bool = False  # one filter MLP per head (the earlier allocation) instead of one shared MLP
    filter_layers: int = 1  # hidden layers in each filter MLP
    pair_layers: int = 1  # hidden layers in each per-head pair map
    pair_hidden: int = 0  # pair-map width; 0 means filter_hidden
    ffn_ratio: int = 2  # FFN hidden width = ffn_ratio * hidden_dim (earlier allocation: 1)


def spectral_logits(vectors: Tensor, weights: Tensor) -> Tensor:
    """U_ik w_hik U_jk summed over k; weights shape is (B,H,Nquery,Nfreq).

    The largest structural intermediate is B*H*N*N, never B*N*N*N.
    Static weights may have Nquery=1 and broadcast over nodes.
    """
    return (vectors[:, None] * weights) @ vectors.transpose(-1, -2)[:, None]


def eigenvalue_features(values: Tensor, basis: str, order: int) -> Tensor:
    """Scalar frequency parameterization; does not assign a position to any node."""
    if basis == "raw":
        return values[..., None]
    if basis != "chebyshev" or order < 1:
        raise ValueError("Use raw or positive-order chebyshev frequency features")
    t = values.clamp(0, 2) - 1
    terms = [torch.ones_like(t), t]
    for _ in range(2, order + 1):
        terms.append(2 * t * terms[-1] - terms[-2])
    return torch.stack(terms, -1)


def mlp(inputs: int, hidden: int, outputs: int, hidden_layers: int) -> nn.Sequential:
    """inputs -> hidden (-> hidden ...) -> outputs with SiLU; one hidden layer gives the original layout."""
    if hidden_layers < 1:
        raise ValueError("An MLP needs at least one hidden layer")
    layers = [nn.Linear(inputs, hidden), nn.SiLU()]
    for _ in range(hidden_layers - 1):
        layers += [nn.Linear(hidden, hidden), nn.SiLU()]
    return nn.Sequential(*layers, nn.Linear(hidden, outputs))


class PerHeadFilter(nn.Module):
    """Independent filter MLPs, one per head; outputs are concatenated head by head."""
    def __init__(self, filters: list[nn.Module]):
        super().__init__()
        self.heads = nn.ModuleList(filters)

    def forward(self, features: Tensor) -> Tensor:
        return torch.cat([f(features) for f in self.heads], -1)


def make_filter(config: ModelConfig, outputs: int) -> nn.Module:
    """Learned scalar functions of the eigenvalue, one per output channel."""
    if config.filter_family == "affine":
        return nn.Linear(1, outputs)
    inputs = 1 if config.filter_basis == "raw" else config.filter_order + 1
    return mlp(inputs, config.filter_hidden, outputs, config.filter_layers)


class MaskedBatchNorm(nn.Module):
    """BatchNorm over the valid nodes of a padded batch (padding never enters the statistics).

    Training normalizes with the batch's statistics and updates running estimates; evaluation uses
    the running estimates only, so a prediction does not depend on its batch-mates or padding.
    """
    def __init__(self, dim: int, momentum: float = 0.1, eps: float = 1e-5):
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.register_buffer("running_mean", torch.zeros(dim))
        self.register_buffer("running_var", torch.ones(dim))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        m = mask[..., None].to(x.dtype)
        if self.training:
            count = m.sum()
            mean = (x * m).sum((0, 1)) / count
            var = ((x - mean) * m).square().sum((0, 1)) / count
            with torch.no_grad():
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(var * count / (count - 1).clamp_min(1), self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        return ((x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias) * m


def filter_inputs(values: Tensor, config: ModelConfig) -> Tensor:
    if config.filter_family == "affine":
        return values[..., None]
    return eigenvalue_features(values, config.filter_basis, config.filter_order)


def fm_activation(t: Tensor, kind: str) -> Tensor:
    if kind == "soft-sqrt":
        # Continuous, slope at most 1, grows like sqrt(|t|) for large |t|.
        t = t / torch.sqrt(t.abs() + 1.0)
    elif kind == "legacy-signed-sqrt":
        # Original FM prototype; jumps by 2e-4 at t=0. Kept only as an ablation.
        t = torch.sign(t) * torch.sqrt(t.abs() + 1e-8)
    elif kind != "silu":
        raise ValueError("fm_activation must be soft-sqrt, silu, or legacy-signed-sqrt")
    return nn.functional.silu(t)


class SpectralAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.hidden_dim % config.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if config.conditioning not in {"static", "static-multi", "query"}:
            raise ValueError("conditioning must be static, static-multi, or query")
        if config.filter_rank < 1:
            raise ValueError("filter_rank must be positive")
        if config.filter_basis not in {"raw", "chebyshev"} or config.filter_order < 1:
            raise ValueError("Invalid filter_basis or filter_order")
        self.config = config
        d, h, r = config.hidden_dim, config.heads, config.filter_rank
        self.head_dim = d // h
        self.filter = (PerHeadFilter([make_filter(config, r) for _ in range(h)]) if config.filter_per_head
                       else make_filter(config, h * r))
        if config.conditioning == "query":
            self.mixture = nn.Linear(d, h * r)
        elif config.conditioning == "static":
            self.mixture_logits = nn.Parameter(torch.zeros(h, r))
        pair_dim = r if config.conditioning == "static-multi" else 1
        self.pair_maps = nn.ModuleList([
            mlp(pair_dim, config.pair_hidden or config.filter_hidden, 1, config.pair_layers) for _ in range(h)
        ])
        self.log_gain = nn.Parameter(torch.zeros(h))
        self.value = nn.Linear(d, d)
        self.output = nn.Linear(d, d)
        self.edge_bias = nn.Linear(d, h, bias=False)
        self.edge_value = nn.Linear(d, d, bias=False) if config.edge_values else None
        self.kernel_value = (nn.Sequential(nn.Linear(pair_dim, self.head_dim), nn.SiLU(),
                                           nn.Linear(self.head_dim, self.head_dim))
                              if config.kernel_values else None)
        self.query = nn.Linear(d, d, bias=False) if config.content_attention else None
        self.key = nn.Linear(d, d, bias=False) if config.content_attention else None
        self.attention_dropout = nn.Dropout(config.attention_dropout)

    def forward(self, x: Tensor, edge: Tensor, edge_mask: Tensor, mask: Tensor,
                eigenvalues: Tensor, eigenvectors: Tensor,
                return_attention: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        b, n, d = x.shape
        h, r = self.config.heads, self.config.filter_rank
        filters = self.filter(filter_inputs(eigenvalues, self.config)).view(b, n, h, r)
        if self.config.conditioning == "query":
            mixture = self.mixture(x).view(b, n, h, r).softmax(-1)
            weights = torch.einsum("bihr,bkhr->bhik", mixture, filters)
        elif self.config.conditioning == "static":
            mixture = self.mixture_logits.softmax(-1)
            weights = torch.einsum("hr,bkhr->bhk", mixture, filters).unsqueeze(-2)
        if self.config.conditioning == "static-multi":
            weighted_u = (eigenvectors[:, None, None] *
                          filters.permute(0, 2, 3, 1).unsqueeze(-2))
            kernels = weighted_u @ eigenvectors.transpose(-1, -2)[:, None, None]
            pair_kernel = kernels.permute(0, 1, 3, 4, 2)
        else:
            pair_kernel = spectral_logits(eigenvectors, weights)[..., None]
        logits = torch.stack([
            mapping(pair_kernel[:, head]).squeeze(-1)
            for head, mapping in enumerate(self.pair_maps)
        ], dim=1)
        logits = logits * self.log_gain.exp()[None, :, None, None]
        logits = logits + self.edge_bias(edge).permute(0, 3, 1, 2) * edge_mask[:, None]
        if self.query is not None:
            q = self.query(x).view(b, n, h, self.head_dim).transpose(1, 2)
            k = self.key(x).view(b, n, h, self.head_dim).transpose(1, 2)
            logits = logits + q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
        # Every real graph has >=1 valid key. Padded queries are zeroed after softmax.
        logits = logits.masked_fill(~mask[:, None, None, :], -torch.inf)
        attention = logits.softmax(-1) * mask[:, None, :, None]
        attention = self.attention_dropout(attention)
        values = self.value(x).view(b, n, h, self.head_dim).transpose(1, 2)
        out = attention @ values
        if self.kernel_value is not None:
            # Learned values of the attention-internal kernel, not input PE vectors.
            # This deliberately adds pair-dependent structural message content.
            structural_values = self.kernel_value(pair_kernel)
            out = out + (attention[..., None] * structural_values).sum(-2)
        if self.edge_value is not None:
            edge_values = self.edge_value(edge).view(b, n, n, h, self.head_dim)
            edge_values = edge_values * edge_mask[..., None, None]
            out = out + torch.einsum("bhij,bijhc->bhic", attention, edge_values)
        out = self.output(out.transpose(1, 2).reshape(b, n, d)) * mask[..., None]
        return (out, attention) if return_attention else out


class FMSpectralAttention(nn.Module):
    """Feature-modulated attention over a shared bank of learned spectral kernels.

    kappa_ij = (K_1[i,j], ..., K_R[i,j]) with K_r = U f_r(Lambda) U^T
    p_ij     = W_kappa kappa_ij + 1[(i,j) in E] W_e e_ij + W_d [log(1+d_i), log(1+d_j)]
    z_ij     = act((W_Q x_i + W_K x_j) * p_ij + W_b p_ij + b)
    a^h_ij   = softmax_j(w_h^T z_ij);  m^h_i = sum_j a^h_ij (W_V x_j + W_z^h z_ij)
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.hidden_dim % config.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if config.fm_pair_dim < 1 or config.filter_rank < 1:
            raise ValueError("fm_pair_dim and filter_rank must be positive")
        fm_activation(torch.zeros(1), config.fm_activation)
        self.config = config
        d, p, r = config.hidden_dim, config.fm_pair_dim, config.filter_rank
        self.head_dim = d // config.heads
        self.filter = make_filter(config, r)
        self.kernel_in = nn.Linear(r, p)
        self.edge_in = nn.Linear(d, p, bias=False)
        self.degree_in = nn.Linear(2, p, bias=False) if config.fm_endpoint_degrees else None
        if config.fm_modulate:
            self.q = nn.Linear(d, p, bias=False)
            self.k = nn.Linear(d, p, bias=False)
        self.pair_bias = nn.Linear(p, p)
        self.score = nn.Linear(p, config.heads, bias=False)
        self.value = nn.Linear(d, d)
        self.pair_value = nn.Linear(p, d, bias=False) if config.fm_pair_values else None
        self.output = nn.Linear(d, d)
        self.attention_dropout = nn.Dropout(config.attention_dropout)

    def kernels(self, eigenvalues: Tensor, eigenvectors: Tensor) -> Tensor:
        """(B, N, N, R) bank of basis-free kernels U f_r(Lambda) U^T."""
        f = self.filter(filter_inputs(eigenvalues, self.config))            # (B, Nfreq, R)
        weighted = eigenvectors[:, None] * f.permute(0, 2, 1)[:, :, None, :]  # (B, R, N, Nfreq)
        return (weighted @ eigenvectors.transpose(-1, -2)[:, None]).permute(0, 2, 3, 1)

    def forward(self, x: Tensor, edge: Tensor, edge_mask: Tensor, mask: Tensor,
                eigenvalues: Tensor, eigenvectors: Tensor,
                return_attention: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        b, n, d = x.shape
        h = self.config.heads
        p = self.kernel_in(self.kernels(eigenvalues, eigenvectors))
        p = p + self.edge_in(edge) * edge_mask[..., None]
        if self.degree_in is not None:
            degree = edge_mask.sum(-1).to(p.dtype).log1p()
            ends = torch.stack([degree[:, :, None].expand(-1, -1, n),
                                degree[:, None, :].expand(-1, n, -1)], -1)
            p = p + self.degree_in(ends)
        z = self.pair_bias(p)
        if self.config.fm_modulate:
            z = z + (self.q(x)[:, :, None] + self.k(x)[:, None, :]) * p
        z = fm_activation(z, self.config.fm_activation)
        logits = self.score(z).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~mask[:, None, None, :], -torch.inf)
        attention = logits.softmax(-1) * mask[:, None, :, None]
        attention = self.attention_dropout(attention)
        values = self.value(x).view(b, n, h, self.head_dim).transpose(1, 2)
        out = attention @ values
        if self.pair_value is not None:
            pair_values = self.pair_value(z).view(b, n, n, h, self.head_dim)
            out = out + torch.einsum("bhij,bijhc->bhic", attention, pair_values)
        out = self.output(out.transpose(1, 2).reshape(b, n, d)) * mask[..., None]
        return (out, attention) if return_attention else out


class EigenformerLayer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        d = config.hidden_dim
        if config.norm == "batch-post":
            self.norm1, self.norm2 = MaskedBatchNorm(d), MaskedBatchNorm(d)
        else:
            self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attention = (FMSpectralAttention(config) if config.attention == "fm"
                          else SpectralAttention(config))
        self.ffn = nn.Sequential(nn.Linear(d, config.ffn_ratio * d), nn.GELU(), nn.Dropout(config.dropout),
                                 nn.Linear(config.ffn_ratio * d, d))
        self.dropout = nn.Dropout(config.dropout)
        if config.degree_scaling:
            self.degree_base = nn.Parameter(torch.ones(d))
            self.degree_scale = nn.Parameter(torch.zeros(d))
        self.edge_norm = nn.LayerNorm(d) if config.edge_updates else None
        self.edge_mlp = (nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, d))
                         if config.edge_updates else None)

    def forward(self, x: Tensor, edge: Tensor, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        mask = batch["mask"]
        edge_mask = (batch["adjacency"] > 0) & mask[:, :, None] & mask[:, None, :]
        post = self.config.norm == "batch-post"
        y = self.attention(x if post else self.norm1(x), edge, edge_mask, mask,
                           batch["eigenvalues"], batch["eigenvectors"])
        if self.config.degree_scaling:
            degree = (batch["adjacency"] * edge_mask).sum(-1).log1p()[..., None]
            y = y * (self.degree_base + self.degree_scale * degree)
        x = (x + self.dropout(y)) * mask[..., None]
        if post:
            x = self.norm1(x, mask)
        x = (x + self.dropout(self.ffn(x if post else self.norm2(x)))) * mask[..., None]
        if post:
            x = self.norm2(x, mask)
        if self.edge_mlp is not None:
            # Symmetric endpoint functions preserve undirected edge semantics.
            pair_sum = x[:, :, None] + x[:, None, :]
            pair_diff = (x[:, :, None] - x[:, None, :]).abs()
            update = self.edge_mlp(torch.cat([self.edge_norm(edge), pair_sum, pair_diff], -1))
            edge = (edge + self.dropout(update)) * edge_mask[..., None]
        return x, edge


class Eigenformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.pooling not in {"sum", "mean", "node"}:
            raise ValueError("pooling must be sum, mean, or node")
        if config.attention not in {"spectral", "fm"}:
            raise ValueError("attention must be spectral or fm")
        if config.filter_family not in {"mlp", "affine"}:
            raise ValueError("filter_family must be mlp or affine")
        if config.norm not in {"layer-pre", "batch-post"}:
            raise ValueError("norm must be layer-pre or batch-post")
        if config.filter_per_head and config.attention == "fm":
            raise ValueError("filter_per_head applies to spectral attention only; FM uses one shared bank")
        if min(config.filter_layers, config.pair_layers, config.ffn_ratio) < 1 or config.pair_hidden < 0:
            raise ValueError("filter_layers, pair_layers and ffn_ratio must be positive; pair_hidden >= 0")
        self.config = config
        d = config.hidden_dim
        self.node_encoder = (nn.Linear(config.input_dim, d) if config.input_dim else
                             nn.Embedding(config.node_vocab, d))
        self.edge_encoder = nn.Embedding(config.edge_vocab, d, padding_idx=0)
        # An edge update after the final node layer would never reach the loss.
        self.layers = nn.ModuleList([
            EigenformerLayer(replace(config, edge_updates=config.edge_updates and i < config.layers - 1))
            for i in range(config.layers)
        ])
        # Post-residual BatchNorm already normalizes the last layer's output (this setup has no final norm).
        self.final_norm = nn.Identity() if config.norm == "batch-post" else nn.LayerNorm(d)
        self.readout = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, config.output_dim))

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        mask = batch["mask"]
        x = self.node_encoder(batch["x"]) * mask[..., None]
        edge_mask = (batch["adjacency"] > 0) & mask[:, :, None] & mask[:, None, :]
        edge = self.edge_encoder(batch["edge_types"]) * edge_mask[..., None]
        for layer in self.layers:
            x, edge = layer(x, edge, batch)
        x = self.final_norm(x) * mask[..., None]
        if self.config.pooling == "node":
            return self.readout(x) * mask[..., None]
        x = x.sum(1)
        if self.config.pooling == "mean":
            x = x / mask.sum(1, keepdim=True)
        return self.readout(x)
