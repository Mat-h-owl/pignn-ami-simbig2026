"""datos.py — Carga del data_silver del paper y dataset con Q de capacitores.

El enmascarado de entrenamiento es EXACTAMENTE el del manuscrito (framework/dataset.py,
copiado sin cambios del módulo v7): máscaras dinámicas por grupo-medidor, semilla
compuesta aug_seed·1_000_003 + época·9973 + snapshot·31, pool de severidad
{0.1, 0.3, 0.5} y amplificación ×5. La única adición es devolver Q_cap (kVAR) de cada
ventana, que el término físico corregido necesita.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .dataset import AMIDataset

ROOT = Path(__file__).resolve().parent.parent
SILVER = ROOT / "data" / "data_silver"
FISICA = ROOT / "data" / "fisica.npz"


def _npz(p, k):
    with np.load(p, allow_pickle=True) as d:
        return d[k]


def load():
    g, n, t = SILVER / "graph", SILVER / "normalized", SILVER / "temporal"
    train = _npz(n / "train.npz", "snapshots").astype("float32")
    val = _npz(n / "val.npz", "snapshots").astype("float32")
    test = _npz(n / "test.npz", "snapshots").astype("float32")
    ntr, nva = len(train), len(val)
    with np.load(n / "scaler.npz") as s:
        mu, sigma = s["mu"].astype("float32"), s["sigma"].astype("float32")
    tf = _npz(t / "time_features.npz", "features").astype("float32")
    ts = _npz(t / "time_features.npz", "timestamps")
    qcap = _npz(FISICA, "qcap").astype("float32")
    mg = json.load(open(g / "meter_groups.json"))
    N = train.shape[2]
    node_type = np.array(["none"] * N, dtype=object)
    for grp in mg.values():
        for nd in grp["phase_nodes"]:
            node_type[nd] = grp.get("type", "tri")
    phase_id = _npz(g / "phase_identity.npz", "phase_id").astype("float32")
    return dict(
        train=train, val=val, test=test, mu=mu, sigma=sigma,
        time_train=tf[:ntr], time_val=tf[ntr:ntr + nva], time_test=tf[ntr + nva:],
        ts_train=ts[:ntr], ts_val=ts[ntr:ntr + nva], ts_test=ts[ntr + nva:],
        q_train=qcap[:ntr], q_val=qcap[ntr:ntr + nva], q_test=qcap[ntr + nva:],
        edge_index=_npz(g / "edge_index.npz", "edge_index").astype("int64"),
        edge_attr=_npz(g / "edge_attributes.npz", "edge_attr").astype("float32"),
        incidence=_npz(g / "incidence_matrix.npz", "incidence").astype("float32"),
        phase_id=phase_id, phase_idx=phase_id.argmax(1).astype("int64"),
        meter_groups=mg, node_type=node_type, N_phi=N,
    )


def load_mask(kind, rate, seed, split="test"):
    pct = int(round(rate * 100))
    name = (f"mask_rate{pct}_seed{seed}_{split}.npz" if kind == "random"
            else f"cluster_rate{pct}_seed{seed}_{split}.npz")
    return _npz(SILVER / "masks" / name, "mask").astype("float32")


def graph_tensors(data, device):
    ei = torch.as_tensor(data["edge_index"], dtype=torch.long, device=device)
    ea = torch.as_tensor(data["edge_attr"], dtype=torch.float32, device=device)
    deg = torch.zeros(data["N_phi"], device=device)
    deg.index_add_(0, ei[1], torch.ones(ei.shape[1], device=device))
    return {"edge_index": ei, "edge_attr": ea, "deg": deg,
            "line_mask": ea[:, 2] == 0,
            "phase_id": torch.as_tensor(data["phase_id"], device=device)}


class AMIDatasetQ(AMIDataset):
    """AMIDataset del manuscrito + Q de capacitores de la ventana."""

    def __init__(self, *args, qcap=None, **kw):
        super().__init__(*args, **kw)
        self.qcap = qcap

    def __getitem__(self, idx):
        target, mask, x_time = super().__getitem__(idx)
        snap_idx = idx % self.n if self.split == "train" else idx
        return target, mask, x_time, torch.from_numpy(np.ascontiguousarray(self.qcap[snap_idx]))
