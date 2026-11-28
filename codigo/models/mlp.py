"""MLP sin grafo (línea base no-GNN, A2).

Mismas entradas por nodo que la GNN ([P,Q,V,θ enmascarados, disponibilidad, fase]),
misma cabeza [P,Q,V,sinθ,cosθ] y misma pérdida; solo se elimina el paso de mensajes.
Sirve como ablación de la topología (¿por qué un problema de grafos?, R4).
"""
import torch.nn as nn

from .paper_gnn import PaperGNNImputer


class MLPBackbone(nn.Module):
    def __init__(self, in_ch, hidden, out_ch, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_ch, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, hidden),
                                 nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, out_ch))

    def forward(self, x, edge_index=None, edge_attr=None, deg=None):
        return self.net(x)


class MLPImputer(PaperGNNImputer):
    def __init__(self, *args, hidden=64, dropout=0.2, **kwargs):
        super().__init__(*args, hidden=hidden, dropout=dropout, **kwargs)
        self.backbone = MLPBackbone(8, hidden, 5, dropout)
