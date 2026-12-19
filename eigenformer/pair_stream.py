"""Feature-modulated attention with a residual pair stream carried across layers.

Plain FM rebuilds its pair state z_ij in every layer and then discards it. Here a running
state s_ij for every valid ordered node pair is carried from one layer to the next:

    p_ij^(l)   = (plain FM pair input of layer l) + s_ij^(l)          with s^(1) = 0
    z_ij^(l)   = FM pair state of layer l, after the activation
    s_ij^(l+1) = BatchNorm_pairs(s_ij^(l) + W_s^(l) z_ij^(l))         for l = 1 .. L-1

This is the residual-plus-BatchNorm form of the pair update in GRIT's block, applied to FM's
own pair state. No positional or structural encoding is added to the inputs: the stream starts
at zero and is written only by the layers. The last layer writes nothing, because an update
after the final node layer would never reach the loss.

The existing modules are reused unchanged, so the base parameters have the same names, shapes
and initial values as Eigenformer(config) at the same seed. Each stream BatchNorm starts with a
zero scale, so at initialization the model computes exactly the plain FM function.
"""
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .model import Eigenformer, MaskedBatchNorm, ModelConfig, fm_activation


@dataclass(frozen=True)
class PairStreamConfig(ModelConfig):
    pair_stream: bool = True  # recorded in run metadata; this class always builds the stream


def fm_attention_with_stream(att, x: Tensor, edge: Tensor, edge_mask: Tensor, mask: Tensor,
                             eigenvalues: Tensor, eigenvectors: Tensor,
                             stream: Tensor | None) -> tuple[Tensor, Tensor]:
    """FMSpectralAttention.forward with `stream` added to the pair input. Returns (output, z)."""
    b, n, d = x.shape
    h = att.config.heads
    p = att.kernel_in(att.kernels(eigenvalues, eigenvectors))
    p = p + att.edge_in(edge) * edge_mask[..., None]
    if att.degree_in is not None:
        degree = edge_mask.sum(-1).to(p.dtype).log1p()
        ends = torch.stack([degree[:, :, None].expand(-1, -1, n),
                            degree[:, None, :].expand(-1, n, -1)], -1)
        p = p + att.degree_in(ends)
    if stream is not None:
        p = p + stream
    z = att.pair_bias(p)
    if att.config.fm_modulate:
        z = z + (att.q(x)[:, :, None] + att.k(x)[:, None, :]) * p
    z = fm_activation(z, att.config.fm_activation)
    logits = att.score(z).permute(0, 3, 1, 2)
    logits = logits.masked_fill(~mask[:, None, None, :], -torch.inf)
    attention = logits.softmax(-1) * mask[:, None, :, None]
    attention = att.attention_dropout(attention)
    values = att.value(x).view(b, n, h, att.head_dim).transpose(1, 2)
    out = attention @ values
    if att.pair_value is not None:
        pair_values = att.pair_value(z).view(b, n, n, h, att.head_dim)
        out = out + torch.einsum("bhij,bijhc->bhic", attention, pair_values)
    out = att.output(out.transpose(1, 2).reshape(b, n, d)) * mask[..., None]
    return out, z


def layer_with_stream(layer, x: Tensor, edge: Tensor, batch: dict[str, Tensor],
                      stream: Tensor | None) -> tuple[Tensor, Tensor]:
    """EigenformerLayer.forward (post-residual BatchNorm, no edge updates). Returns (x, z)."""
    mask = batch["mask"]
    edge_mask = (batch["adjacency"] > 0) & mask[:, :, None] & mask[:, None, :]
    y, z = fm_attention_with_stream(layer.attention, x, edge, edge_mask, mask,
                                    batch["eigenvalues"], batch["eigenvectors"], stream)
    if layer.config.degree_scaling:
        degree = (batch["adjacency"] * edge_mask).sum(-1).log1p()[..., None]
        y = y * (layer.degree_base + layer.degree_scale * degree)
    x = (x + layer.dropout(y)) * mask[..., None]
    x = layer.norm1(x, mask)
    x = (x + layer.dropout(layer.ffn(x))) * mask[..., None]
    x = layer.norm2(x, mask)
    return x, z


class PairStreamEigenformer(Eigenformer):
    def __init__(self, config: ModelConfig):
        if config.attention != "fm" or config.norm != "batch-post" or config.edge_updates:
            raise ValueError("The pair stream needs FM attention, batch-post norm and no edge updates")
        if config.layers < 2:
            raise ValueError("The pair stream needs at least two layers")
        super().__init__(config)
        p = config.fm_pair_dim
        # Build the stream after the base model and restore the generator, so the base weights and
        # every later random draw are those of Eigenformer(config) at the same seed.
        rng = torch.get_rng_state()
        self.stream_proj = nn.ModuleList([nn.Linear(p, p) for _ in range(config.layers - 1)])
        self.stream_norm = nn.ModuleList([MaskedBatchNorm(p) for _ in range(config.layers - 1)])
        torch.set_rng_state(rng)
        for norm in self.stream_norm:
            nn.init.zeros_(norm.weight)

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        mask = batch["mask"]
        x = self.node_encoder(batch["x"]) * mask[..., None]
        edge_mask = (batch["adjacency"] > 0) & mask[:, :, None] & mask[:, None, :]
        edge = self.edge_encoder(batch["edge_types"]) * edge_mask[..., None]
        b, n = mask.shape
        pair_mask = (mask[:, :, None] & mask[:, None, :]).reshape(b, n * n)
        stream = None
        for i, layer in enumerate(self.layers):
            x, z = layer_with_stream(layer, x, edge, batch, stream)
            if i < len(self.stream_proj):
                update = self.stream_proj[i](z)
                total = update if stream is None else stream + update
                stream = self.stream_norm[i](total.reshape(b, n * n, -1), pair_mask).reshape(b, n, n, -1)
        x = self.final_norm(x) * mask[..., None]
        if self.config.pooling == "node":
            return self.readout(x) * mask[..., None]
        x = x.sum(1)
        if self.config.pooling == "mean":
            x = x / mask.sum(1, keepdim=True)
        return self.readout(x)
