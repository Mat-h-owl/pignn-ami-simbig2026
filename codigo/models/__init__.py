from .paper_gnn import PaperGNNImputer
from .pignn_corregida import PIGNNCorregida
from .mlp import MLPImputer


def build(model, scaler, fisica_torch=None, alpha=0.1, hidden=64, dropout=0.2):
    kw = dict(in_ch=8, hidden=hidden, edge_dim=3, dropout=dropout, angle_sincos=True,
              use_time=False, scaler=scaler, graph_chunk=128)
    if model == "gnn":
        return PaperGNNImputer(**kw)
    if model == "pignn":
        return PIGNNCorregida(**kw, physics_alpha=alpha, fisica=fisica_torch)
    if model == "mlp":
        return MLPImputer(**kw)
    raise ValueError(model)
