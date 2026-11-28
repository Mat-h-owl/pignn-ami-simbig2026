"""Dataset + masking, exactly per the framework.

Train masks are *dynamic* (regenerated each epoch via the standard composite seed,
§7.2); Val/Test masks are the fixed ones from data_silver/masks. Both follow the
meter-group convention (1 = absent, the whole node-phase column over all t, f).

v7 — data augmentation:
  * tasas: el split de entrenamiento acepta un *pool* de tasas en ``missing_rate``;
    cada muestra elige una tasa al azar.
  * semillas: el split de entrenamiento acepta un *pool* de semillas en ``aug_seeds``;
    cada snapshot se repite K veces (K = nº de semillas), una por semilla, con un
    patrón de medidores ausentes distinto. Las semillas amplifican los DATOS de un
    único entrenamiento — no entrenan modelos distintos.
"""
import numpy as np
import torch
from torch.utils.data import Dataset


def get_train_mask_seed(base_seed, epoch, batch_idx):
    """Standard composite seed (identical to Module 01)."""
    return base_seed * 1_000_003 + epoch * 9973 + batch_idx * 31


def generate_train_mask(shape_TNF, meter_groups, missing_rate, seed):
    """Máscara meter-group MCAR. 1 = ausente.

    ``missing_rate`` puede ser un float (tasa fija) **o** una lista/tupla de tasas
    (pool de augmentation): en ese caso, cada muestra elige una tasa al azar del
    pool con la misma rng determinista, de modo que un único entrenamiento ve una
    mezcla de tasas y de medidores ausentes (data augmentation, v7).
    """
    T, N, F = shape_TNF
    rng = np.random.default_rng(seed)
    if isinstance(missing_rate, (list, tuple, np.ndarray)):
        rate = float(rng.choice(np.asarray(missing_rate, dtype=float)))
    else:
        rate = float(missing_rate)
    groups = list(meter_groups.keys())
    n_absent = max(1, round(len(groups) * rate))
    mask = np.zeros((T, N, F), dtype=np.float32)
    for gi in rng.choice(len(groups), size=n_absent, replace=False):
        for node in meter_groups[groups[gi]]["phase_nodes"]:
            mask[:, node, :] = 1.0
    return mask


class AMIDataset(Dataset):
    """Dataset de imputación.

    v7 — amplificación por semillas (train): si ``aug_seeds`` tiene K semillas, el
    split de entrenamiento expone **n_snapshots × K** ejemplos por época. Cada par
    (snapshot, semilla) genera un patrón de medidores ausentes distinto (y una tasa
    aleatoria del pool ``missing_rate``). Las semillas NO entrenan modelos distintos:
    sólo multiplican y diversifican los datos de un único entrenamiento.

    Val/Test conservan longitud n_snapshots y usan la máscara fija de ``fixed_mask``.
    """

    def __init__(self, snapshots, time_feats, meter_groups, split,
                 missing_rate=0.30, base_seed=42, fixed_mask=None, aug_seeds=None):
        self.snap = snapshots
        self.time = time_feats
        self.meter_groups = meter_groups
        self.split = split
        self.missing_rate = missing_rate
        self.base_seed = base_seed
        self.fixed_mask = fixed_mask
        # pool de semillas de amplificación (sólo train). Por defecto: [base_seed].
        self.aug_seeds = list(aug_seeds) if aug_seeds else [base_seed]
        self.n = len(snapshots)
        self.epoch = 0

    def __len__(self):
        if self.split == "train":
            return self.n * len(self.aug_seeds)        # datos amplificados ×K
        return self.n

    def __getitem__(self, idx):
        if self.split == "train":
            block = idx // self.n                       # cuál semilla de amplificación
            snap_idx = idx % self.n                     # cuál snapshot
            aug_seed = self.aug_seeds[block]
            target = self.snap[snap_idx]
            x_time = self.time[snap_idx]
            # la semilla de amplificación entra en la semilla compuesta -> patrón único
            seed = get_train_mask_seed(aug_seed, self.epoch, snap_idx)
            mask = generate_train_mask(target.shape, self.meter_groups, self.missing_rate, seed)
        else:
            target = self.snap[idx]
            x_time = self.time[idx]
            mask = self.fixed_mask[idx]
        return (torch.from_numpy(np.ascontiguousarray(target)),
                torch.from_numpy(np.ascontiguousarray(mask)).float(),
                torch.from_numpy(np.ascontiguousarray(x_time)))


def build_node_input(target, mask, phase_id):
    """Framework §6.1: x_node (B,T,Nφ,8) = [P,Q,V,θ·(1-mask), avail, A,B,C]."""
    x_masked = target * (1.0 - mask)
    avail = 1.0 - mask[..., :1]
    B, T, N, _ = target.shape
    phase_exp = phase_id.view(1, 1, N, 3).expand(B, T, N, 3)
    return torch.cat([x_masked, avail, phase_exp], dim=-1)
