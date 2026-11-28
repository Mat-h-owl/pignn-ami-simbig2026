"""Shared backbone and loss helpers for the paper reproductions.

``PaperBackbone`` is the message-passing stack of the thesis (Listing 7/9):
two NNConv layers with LayerNorm + ReLU + Dropout and a residual connection,
followed by a linear readout. It is applied per timestep (each (b, t) snapshot is
an independent graph over the shared per-phase topology), matching a purely spatial
state-estimation model extended to T=24 timesteps.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import EdgeNNConv

PI = 3.141592653589793


def masked_mse(pred, target, mask):
    """MSE over masked (==1) cells only, in normalized space (framework default)."""
    err = (pred - target) ** 2
    return (err * mask).sum() / mask.sum().clamp_min(1.0)


class PaperBackbone(nn.Module):
    def __init__(self, in_ch, hidden, out_ch, edge_dim, dropout=0.2, graph_chunk=128):
        super().__init__()
        self.conv1 = EdgeNNConv(in_ch, hidden, edge_dim)
        self.norm1 = nn.LayerNorm(hidden)
        self.conv2 = EdgeNNConv(hidden, hidden, edge_dim)
        self.norm2 = nn.LayerNorm(hidden)
        self.lin = nn.Linear(hidden, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.graph_chunk = graph_chunk

    def forward(self, x, edge_index, edge_attr, deg):
        """x: (G, N, in_ch) -> (G, N, out_ch). Chunked over graphs to bound memory."""
        G = x.shape[0]
        outs = []
        step = self.graph_chunk if self.graph_chunk and self.graph_chunk > 0 else G
        for s in range(0, G, step):
            xc = x[s:s + step]
            h1 = F.relu(self.norm1(self.conv1(xc, edge_index, edge_attr, deg)))
            h1 = self.dropout(h1)
            h2 = F.relu(self.norm2(self.conv2(h1, edge_index, edge_attr, deg)))
            h = h2 + h1                      # residual connection
            outs.append(self.lin(h))
        return torch.cat(outs, dim=0)
