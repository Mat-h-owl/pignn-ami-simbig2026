"""GNN imputer — thesis ``GNNStateEstimator2`` (Ch. 6.4) adapted to Module 02.

Differences from the thesis, dictated by the data_silver v3 contract:
  * Task: imputation of absent meter-groups (not full-grid state estimation). The
    fidelity term is evaluated **only on masked cells** (mask==1), as the framework
    requires; everything else (architecture, angle handling) is unchanged.
  * Node input has 8 dims `[P,Q,V,θ (masked), avail, A,B,C]` (vs. the thesis's
    [z, mask, var, sensor]); the contract builds it (§6.1).
  * Edge attributes are 3-dim `[R, X, edge_type]` (the thesis used [R, X]).
  * Output is the 4 contract variables `[P,Q,V,θ]` in **normalized** space. The
    thesis sin/cos angle representation is preserved (`angle_sincos=True`): the head
    emits [P,Q,V,sinθ,cosθ], θ is recovered with atan2 and re-normalised, so the
    returned tensor still respects the (B,T,Nφ,4) contract.
"""
import torch
import torch.nn as nn

from .base import PaperBackbone, masked_mse, PI  # noqa: F401


class PaperGNNImputer(nn.Module):
    uses_time = False
    uses_graph = True

    def __init__(self, in_ch=8, hidden=64, edge_dim=3, dropout=0.2,
                 angle_sincos=True, use_time=False, time_dim=6,
                 scaler=None, graph_chunk=128):
        super().__init__()
        self.use_time = use_time
        self.angle_sincos = angle_sincos
        node_in = in_ch + (time_dim if use_time else 0)
        out_ch = 5 if angle_sincos else 4          # [P,Q,V,sinθ,cosθ] or [P,Q,V,θ]
        self.backbone = PaperBackbone(node_in, hidden, out_ch, edge_dim, dropout, graph_chunk)

        if scaler is not None:
            self.register_buffer("mu", torch.as_tensor(scaler["mu"], dtype=torch.float32))
            self.register_buffer("sigma", torch.as_tensor(scaler["sigma"], dtype=torch.float32))
        elif angle_sincos:
            raise ValueError("angle_sincos=True needs the scaler (mu, sigma) to convert θ.")

    # ---- forward / inference -------------------------------------------------
    def _run_backbone(self, x_node, x_time, graph):
        B, T, N, _ = x_node.shape
        if self.use_time:
            xt = x_time.view(B, T, 1, -1).expand(B, T, N, x_time.shape[-1])
            x = torch.cat([x_node, xt], dim=-1)
        else:
            x = x_node
        x = x.reshape(B * T, N, x.shape[-1])
        head = self.backbone(x, graph["edge_index"], graph["edge_attr"], graph["deg"])
        return head.view(B, T, N, -1)

    def _head_to_norm(self, head):
        if not self.angle_sincos:
            return head
        pqv = head[..., :3]
        theta_rad = torch.atan2(head[..., 3], head[..., 4])
        theta_deg = theta_rad * (180.0 / PI)
        theta_norm = (theta_deg - self.mu[3]) / self.sigma[3]
        return torch.cat([pqv, theta_norm.unsqueeze(-1)], dim=-1)

    def forward(self, x_node, x_time, graph):
        head = self._run_backbone(x_node, x_time, graph)
        return {"head": head, "pred_norm": self._head_to_norm(head)}

    @torch.no_grad()
    def predict(self, x_node, x_time, graph):
        """AMIImputer interface: (B,T,Nφ,4) prediction in NORMALIZED space."""
        return self.forward(x_node, x_time, graph)["pred_norm"]

    # ---- loss ----------------------------------------------------------------
    def data_loss(self, out, target, mask):
        head = out["head"]
        if self.angle_sincos:
            Lp = masked_mse(head[..., 0], target[..., 0], mask[..., 0])
            Lq = masked_mse(head[..., 1], target[..., 1], mask[..., 1])
            Lv = masked_mse(head[..., 2], target[..., 2], mask[..., 2])
            theta_rad_t = (target[..., 3] * self.sigma[3] + self.mu[3]) * (PI / 180.0)
            Lsin = masked_mse(head[..., 3], torch.sin(theta_rad_t), mask[..., 3])
            Lcos = masked_mse(head[..., 4], torch.cos(theta_rad_t), mask[..., 3])
            return Lp + Lq + Lv + 0.5 * (Lsin + Lcos)     # thesis weighting (λ=0.5)
        return sum(masked_mse(head[..., f], target[..., f], mask[..., f]) for f in range(4))

    def loss(self, out, target, mask, graph=None):
        return self.data_loss(out, target, mask)
