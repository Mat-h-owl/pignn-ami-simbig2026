"""metricas.py — Métricas de exactitud (idénticas al manuscrito) y físicas.

Exactitud (unidades físicas, solo celdas enmascaradas, como en el manuscrito):
  MAE  = mean |ŷ − y|
  RMSE = sqrt(mean (ŷ − y)²)
  sMAPE = mean 2|ŷ − y| / (|ŷ| + |y| + ε),  ε = 1e-6, en [0, 2]

Física:
  * `original_*`: KCL = |Bᵀ·P| y KVL = |ΔV − (R·P_i + X·Q_i)/V_i| exactamente como en el
    manuscrito, calculadas sobre la salida CRUDA de la red (como en el manuscrito) y
    sobre el estado COMPUESTO (para mostrar la diferencia).
  * corregidas (framework.fisica.FisicaNP.consistency): Ohm por rama y balance de
    corriente por nodo, sobre el estado compuesto, en ramas/nodos afectados.
"""
from __future__ import annotations

import numpy as np

VARS = ["P_kW", "Q_kVAR", "V_pu", "theta_deg"]


def _mae(d, m):
    return float(np.abs(d)[m].mean()) if m.any() else float("nan")


def _rmse(d, m):
    return float(np.sqrt((d[m] ** 2).mean())) if m.any() else float("nan")


def _smape(p, t, m):
    v = 2.0 * np.abs(p - t) / (np.abs(p) + np.abs(t) + 1e-6)
    return float(v[m].mean()) if m.any() else float("nan")


def precision(pred, true, mask, phase_idx, node_type):
    diff, m = pred - true, mask == 1
    N = pred.shape[2]
    out = {"global": {"mae": _mae(diff, m), "rmse": _rmse(diff, m), "smape": _smape(pred, true, m)}}
    for f, name in enumerate(VARS):
        mf = m[..., f]
        out[name] = {"mae": _mae(diff[..., f], mf), "rmse": _rmse(diff[..., f], mf),
                     "smape": _smape(pred[..., f], true[..., f], mf)}
    ph = phase_idx.reshape(1, 1, N, 1)
    for p, lbl in zip((0, 1, 2), "ABC"):
        out[f"phase_{lbl}"] = {"mae": _mae(diff, m & (ph == p))}
    nt = node_type.reshape(1, 1, N, 1)
    for tp in ("mono", "bi", "tri"):
        out[f"meter_{tp}"] = {"mae": _mae(diff, m & (nt == tp))}
    return out


def per_snapshot_mae(pred, true, mask):
    """MAE global y por variable de cada snapshot (para tests pareados)."""
    m = mask == 1
    a = np.abs(pred - true)
    glob = np.array([a[s][m[s]].mean() for s in range(len(a))])
    per_var = np.stack([[a[s, ..., f][m[s, ..., f]].mean() for s in range(len(a))]
                        for f in range(4)], 1)
    return glob, per_var


def original_physics(state, incidence, edge_index, edge_attr):
    """Métricas KCL/KVL tal como se definieron en el manuscrito original."""
    P, Q, V = state[..., 0], state[..., 1], state[..., 2]
    kcl = np.abs(np.einsum("ne,...n->...e", incidence, P))
    lm = edge_attr[:, 2] == 0
    s, d = edge_index[0][lm], edge_index[1][lm]
    R, X = edge_attr[lm, 0], edge_attr[lm, 1]
    kvl = np.abs((V[..., s] - V[..., d]) - (R * P[..., s] + X * Q[..., s]) / (V[..., s] + 1e-6))
    return {"kcl_mean": float(kcl.mean()), "kcl_max": float(kcl.max()),
            "kvl_mean": float(kvl.mean()), "kvl_max": float(kvl.max())}
