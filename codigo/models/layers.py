"""Edge-conditioned graph convolution.

Faithful, dependency-free re-implementation of the ``NNConv`` operator used by the
thesis (``GNNStateEstimator2`` / ``PINNGNN``, Listings 7 & 9). NNConv generates a
*dynamic* weight matrix per edge from the edge attributes [R, X, edge_type] and
applies it to the source node's features, then mean-aggregates and adds a root
(self) transform plus bias.

Because the IEEE-123 per-phase topology is *shared* across the (B*T) graphs of a
batch, messages are vectorised over the graph axis: the per-edge kernels depend only
on the (constant) edge attributes and are computed once, then applied to all graphs
simultaneously via an einsum. This avoids replicating ``edge_index`` B*T times and
keeps memory bounded.
"""
import torch
import torch.nn as nn


class EdgeNNConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, edge_dim: int, edge_hidden: int = 64):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        # edge -> (in_ch * out_ch) dynamic kernel (the "nn1"/"nn2" MLPs of the thesis)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, edge_hidden), nn.ReLU(),
            nn.Linear(edge_hidden, in_ch * out_ch),
        )
        self.root = nn.Parameter(torch.empty(in_ch, out_ch))   # root_weight (self loop)
        self.bias = nn.Parameter(torch.zeros(out_ch))
        nn.init.xavier_uniform_(self.root)

    def forward(self, x, edge_index, edge_attr, deg):
        """x: (G, N, in_ch) node features for G graphs sharing one topology.

        edge_index: (2, E) long, edge_attr: (E, edge_dim), deg: (N,) in-degree.
        Returns (G, N, out_ch).
        """
        G, N, _ = x.shape
        E = edge_index.shape[1]
        W = self.edge_mlp(edge_attr).view(E, self.in_ch, self.out_ch)   # (E, in, out)
        src, dst = edge_index[0], edge_index[1]
        x_src = x.index_select(1, src)                                  # (G, E, in)
        msg = torch.einsum("gei,eio->geo", x_src, W)                    # (G, E, out)
        agg = x.new_zeros(G, N, self.out_ch)
        agg.index_add_(1, dst, msg)                                     # mean-agg numerator
        agg = agg / deg.view(1, N, 1).clamp_min(1.0)
        return agg + x @ self.root + self.bias
