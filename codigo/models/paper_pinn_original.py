"""PINN imputer — thesis ``PINNGNN`` (Ch. 6.5, Listings 9-11).

Identical backbone to ``PaperGNNImputer``; the only difference is the loss, which
adds the thesis Ohm's-law residual term  L = L_data + α·L_physics.

Per the Module 02 framework, physics is **internal to the model** (the framework
never injects it). The framework still measures KCL/KVL post-hoc as an evaluation
metric on every model. So the PINN owns its physics term; it is opaque to the
framework, and the `metadata.physics_in_training` flag in metrics.json documents it.

Ohm residual per type-0 (line) edge (thesis Eq. 100-101):
    Ṽ_i = V_i·∠θ_i ,   S_i = P_i + jQ_i ,   I_ij = conj(S_i / Ṽ_i)
    r_ij = Ṽ_i − Ṽ_j − Z_ij·I_ij ,   Z_ij = R_ij + jX_ij
Complex arithmetic is done with real/imag tensors (portable to MPS, which has
limited complex support) and is fully vectorised over (B, T) and edges.
"""
import torch

from .paper_gnn import PaperGNNImputer
from .base import PI


class PaperPINNImputer(PaperGNNImputer):
    def __init__(self, *args, physics_alpha=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.physics_alpha = physics_alpha

    def physics_loss(self, pred_norm, graph):
        mu, sigma = self.mu, self.sigma
        P = pred_norm[..., 0] * sigma[0] + mu[0]
        Q = pred_norm[..., 1] * sigma[1] + mu[1]
        V = pred_norm[..., 2] * sigma[2] + mu[2]
        th = (pred_norm[..., 3] * sigma[3] + mu[3]) * (PI / 180.0)
        a = V * torch.cos(th)            # Re(Ṽ)
        b = V * torch.sin(th)            # Im(Ṽ)

        ei, ea, line = graph["edge_index"], graph["edge_attr"], graph["line_mask"]
        if line.sum() == 0:
            return pred_norm.new_zeros(())
        src, dst = ei[0][line], ei[1][line]
        R, X = ea[line, 0], ea[line, 1]

        a_i, a_j = a[..., src], a[..., dst]
        b_i, b_j = b[..., src], b[..., dst]
        P_i, Q_i = P[..., src], Q[..., src]

        V2 = (a_i * a_i + b_i * b_i).clamp_min(1e-6)
        # I = conj(S / Ṽ) = ((P·a + Q·b) + j(P·b − Q·a)) / |V|²
        I_re = (P_i * a_i + Q_i * b_i) / V2
        I_im = (P_i * b_i - Q_i * a_i) / V2
        ZI_re = R * I_re - X * I_im
        ZI_im = R * I_im + X * I_re
        res_re = a_i - a_j - ZI_re
        res_im = b_i - b_j - ZI_im
        return torch.sqrt(res_re * res_re + res_im * res_im + 1e-12).mean()

    def loss(self, out, target, mask, graph=None):
        d = self.data_loss(out, target, mask)
        p = self.physics_loss(out["pred_norm"], graph)
        return d + self.physics_alpha * p
