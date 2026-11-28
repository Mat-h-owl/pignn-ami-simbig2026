#!/usr/bin/env python3
"""preparar_datos.py — Datos y artefactos físicos para la revisión del paper SIMBig #86.

1. Copia a ./data/data_silver el MISMO dataset del paper (Módulo 01 v3.0, IEEE 123
   per-fase, Nφ = 278) y verifica sus huellas SHA-256 contra dataset_report.json.
2. Construye ./data/fisica.npz con la física CORREGIDA (hallazgos H1/H2 y A7):
     * árbol por fase orientado desde la subestación (una rama por nodo);
     * corriente de RAMA = conj(flujo aguas abajo / Ṽ_receptor), no corriente nodal;
     * impedancia TOTAL (por-unidad-de-longitud × longitud) en p.u.
       (S_base = 1 MVA por fase, V_base = kV fase-neutro);
     * acoplamiento mutuo trifásico (matriz 3×3 de cada línea);
     * Q de capacitores incluida; ramas de regulador/transformador excluidas.
   y la matriz de admitancias por línea para el balance de corriente (KCL).
3. Valida ambas leyes contra el estado REAL del simulador (QSTS OpenDSS).
4. Genera máscaras de prueba con fallas AGRUPADAS por concentrador (A6).

La topología eléctrica (longitudes, matrices R/X, kV base, Q de capacitores) se
toma de la extracción corregida de experimentos_v4 (mismo QSTS, mismo orden de
nodos; se verifica).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TESIS = HERE.parent.parent                       # .../Tesis v3
SRC_SILVER = TESIS / "modulo_01_datos_v3" / "data_silver"
SRC_V4 = TESIS / "experimentos_v4" / "01_datos" / "data_silver_v4"
OUT = HERE / "data"
SILVER = OUT / "data_silver"
THETA_NOM = {"A": 0.0, "B": -120.0, "C": 120.0}
S_BASE_KVA = 1000.0
RATES = [0.10, 0.30, 0.50]
SEEDS = [42, 123, 456, 789, 2024]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def copiar_dataset():
    rep = json.load(open(SRC_SILVER / "reports" / "dataset_report.json"))
    SILVER.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    for sub in ("normalized", "masks", "graph", "temporal", "reports"):
        shutil.copytree(SRC_SILVER / sub, SILVER / sub, dirs_exist_ok=True)
    for rel, h in rep["sha256"].items():
        p = SILVER / rel
        if p.exists():
            assert sha(p) == h, f"SHA-256 distinto en {rel}"
            n_ok += 1
    print(f"✓ dataset copiado y verificado ({n_ok} archivos con SHA-256 correcto)")


def construir_fisica():
    tc = json.load(open(SRC_V4 / "raw" / "topology_context.json"))
    pnm_v3 = json.load(open(SILVER / "graph" / "phase_node_map.json"))
    assert {str(k): v for k, v in tc["phase_node_map"].items()} == pnm_v3, "orden de nodos distinto"
    topo = tc["topology"]
    pnm = {int(k): v for k, v in tc["phase_node_map"].items()}
    bp = {(k.split("|")[0], k.split("|")[1]): v for k, v in tc["bus_phase_to_idx"].items()}
    N = tc["N_phi"]
    kv = {b["name"]: b["kv_base_ln"] for b in topo["buses"]}

    adj = {i: [] for i in range(N)}
    for br in topo["lines"] + topo["transformers"]:
        for ph in br["phases"]:
            a, b = (br["from_bus"], ph), (br["to_bus"], ph)
            if a in bp and b in bp:
                adj[bp[a]].append((bp[b], br)); adj[bp[b]].append((bp[a], br))
    roots = [bp[(topo["root_bus"], p)] for p in "ABC"]
    parent = -np.ones(N, np.int64); depth = np.zeros(N, np.int64); br_of = [None] * N
    seen, q = set(roots), deque(roots)
    while q:
        u = q.popleft()
        for v, br in adj[u]:
            if v not in seen:
                seen.add(v); parent[v], depth[v], br_of[v] = u, depth[u] + 1, br; q.append(v)
    assert len(seen) == N

    subtree = np.eye(N)
    for j in np.argsort(-depth):
        if parent[j] >= 0:
            subtree[parent[j]] += subtree[j]
    subtree = (subtree > 0).astype(np.float64)

    Z = np.zeros((N, N), complex)        # Z[j,k]: impedancia (p.u.) entre la rama de j y la de k
    Y = np.zeros((N, N), complex)        # admitancia por línea (bloques), para el KCL
    valid = np.zeros(N, bool)
    kind = np.array(["root"] * N, dtype=object)
    lines = {}
    for j in range(N):
        br = br_of[j]
        if br is None:
            continue
        kind[j] = br["kind"]
        if br["kind"] != "line":
            continue
        valid[j] = True
        cond = br["cond_phases"]; nc = len(cond)
        R = np.asarray(br["rmatrix_per_len"]).reshape(nc, nc) * br["length"]
        X = np.asarray(br["xmatrix_per_len"]).reshape(nc, nc) * br["length"]
        zb = (kv[br["to_bus"]] * 1e3) ** 2 / (S_BASE_KVA * 1e3)
        ij = cond.index(pnm[j]["phase"])
        for ik, phk in enumerate(cond):
            k = bp.get((br["to_bus"], phk))
            if k is not None:
                Z[j, k] = complex(R[ij, ik], X[ij, ik]) / zb
        lines.setdefault(br["name"], []).append(j)
    for js in lines.values():
        js = sorted(js)
        Y[np.ix_(js, js)] = np.linalg.inv(Z[np.ix_(js, js)])
    child = np.zeros((N, N))
    for j in range(N):
        if parent[j] >= 0:
            child[parent[j], j] = 1.0
    # KCL: se excluyen los nodos adyacentes a interruptores (líneas de 0.001 kft,
    # |Z| ≈ 1.7e-7 p.u.): ahí Y = Z⁻¹ ≈ 6e6 amplifica cualquier error de voltaje.
    zself = np.abs(np.diag(Z))
    ok_br = valid & (zself > 1e-4)
    kcl_valid = np.array([ok_br[j] and all(ok_br[c] for c in np.where(child[j] > 0)[0])
                          for j in range(N)])
    theta_nom = np.array([THETA_NOM[pnm[i]["phase"]] for i in range(N)])

    qcap = np.load(SRC_V4 / "physics" / "qcap_windows.npz")["qcap"]      # (1460,24,N) kVAR
    bus = np.array([pnm[i]["bus"] for i in range(N)], dtype=object)
    phase = np.array([pnm[i]["phase"] for i in range(N)], dtype=object)
    np.savez_compressed(OUT / "fisica.npz", parent=parent, depth=depth, valid=valid,
                        kcl_valid=kcl_valid, subtree=subtree, child=child,
                        Z_re=Z.real, Z_im=Z.imag, Y_re=Y.real, Y_im=Y.imag,
                        theta_nom=theta_nom, qcap=qcap.astype(np.float32),
                        kind=kind.astype(str), bus=bus.astype(str), phase=phase.astype(str),
                        s_base_kva=S_BASE_KVA)
    n_leaf = int(sum(1 for j in range(N) if child[j].sum() == 0))
    print(f"✓ física: {int(valid.sum())} ramas de línea, {int(kcl_valid.sum())} nodos para KCL, "
          f"{int((kind == 'transformer').sum())} ramas de regulador/transformador, {n_leaf} hojas")


def validar():
    sys.path.insert(0, str(HERE))
    from framework.fisica import FisicaNP
    fis = FisicaNP(OUT / "fisica.npz")
    sc = np.load(SILVER / "normalized" / "scaler.npz")
    mu, sg = sc["mu"].astype(float), sc["sigma"].astype(float)
    tr = np.load(SILVER / "normalized" / "train.npz")["snapshots"][:300] * sg + mu
    qc = fis.qcap_all[:300]
    out = {"n_ventanas": 300}
    for nombre, kw in [("ohm_rama_trifasico", {}),
                       ("ohm_sin_acoplamiento", {"acople": False}),
                       ("ohm_corriente_nodal_H2", {"nodal": True})]:
        r, dv = fis.ohm(tr, qc, **kw)
        m = fis.valid
        out[nombre] = {"dV_medio_pu": float(np.abs(dv[..., m]).mean()),
                       "residuo_medio_pu": float(np.abs(r[..., m]).mean()),
                       "error_relativo": float(np.abs(r[..., m]).mean() / np.abs(dv[..., m]).mean())}
    k, iref = fis.kcl(tr, qc)
    m = fis.kcl_valid
    out["kcl_balance_corriente"] = {"residuo_medio_pu": float(np.abs(k[..., m]).mean()),
                                    "I_rama_media_pu": float(np.abs(iref[..., m]).mean()),
                                    "error_relativo": float(np.abs(k[..., m]).mean() / np.abs(iref[..., m]).mean())}
    json.dump(out, open(OUT / "validacion_fisica.json", "w"), indent=2)
    for k_, v in out.items():
        if isinstance(v, dict):
            print(f"  {k_:28s} error relativo = {100 * v['error_relativo']:.1f} %")


def mascaras_agrupadas():
    """A6: falla de un concentrador → caen los medidores vecinos en el árbol de barras."""
    tc = json.load(open(SRC_V4 / "raw" / "topology_context.json"))
    topo = tc["topology"]
    mg = json.load(open(SILVER / "graph" / "meter_groups.json"))
    sr = json.load(open(TESIS / "modulo_01_datos_v3" / "data_silver" / "snapshots" / "split_report.json"))
    adj = {}
    for br in topo["lines"] + topo["transformers"]:
        adj.setdefault(br["from_bus"], set()).add(br["to_bus"])
        adj.setdefault(br["to_bus"], set()).add(br["from_bus"])

    def bfs(s):
        d, q = {s: 0}, deque([s])
        while q:
            u = q.popleft()
            for v in adj.get(u, ()):
                if v not in d:
                    d[v] = d[u] + 1; q.append(v)
        return d
    gids = sorted(mg); buses = [mg[g]["bus"] for g in gids]
    dist = {b: bfs(b) for b in set(buses)}
    N, ns = 278, sr["n_test"]
    for rate in RATES:
        na = max(1, round(len(gids) * rate))
        for seed in SEEDS:
            rng = np.random.default_rng(seed * 1_000_003 + 3 * 7919)
            m = np.zeros((ns, 24, N, 4), np.float32)
            for s in range(ns):
                d = dist[buses[rng.integers(len(gids))]]
                ties = rng.random(len(gids))
                order = sorted(range(len(gids)), key=lambda i: (d.get(buses[i], 10 ** 6), ties[i]))
                for gi in order[:na]:
                    m[s, :, mg[gids[gi]]["phase_nodes"], :] = 1.0
            np.savez_compressed(SILVER / "masks" / f"cluster_rate{int(rate * 100)}_seed{seed}_test.npz", mask=m)
    print("✓ máscaras agrupadas por concentrador (3 tasas × 5 semillas)")


def copiar_extras():
    """Coordenadas de barras, topología y predicciones del manuscrito original
    (para la tabla del artefacto de la métrica física y la figura de localización)."""
    shutil.copy(SRC_V4.parent / "oedisi-ieee123" / "qsts" / "Buscoords.dss", OUT / "Buscoords.dss")
    shutil.copy(SRC_V4 / "raw" / "topology_context.json", OUT / "topology_context.json")
    v7 = TESIS.parent / "Tesis v2" / "modulo_02_upc_v7" / "results_full" / "experiments"
    for m in ("paper_gnn", "paper_pinn"):
        for r in (10, 30, 50):
            d = OUT / "manuscrito_original" / f"{m}_rate{r}"
            d.mkdir(parents=True, exist_ok=True)
            for f in ("predictions_test.npz", "metrics.json", "train_log.csv", "timing.json"):
                if (v7 / f"{m}_rate{r}" / f).exists():
                    shutil.copy(v7 / f"{m}_rate{r}" / f, d / f)
    print("✓ extras copiados (coordenadas, topología, predicciones del manuscrito)")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    copiar_dataset()
    copiar_extras()
    construir_fisica()
    validar()
    mascaras_agrupadas()
