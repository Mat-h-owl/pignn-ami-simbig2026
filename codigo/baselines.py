#!/usr/bin/env python3
"""baselines.py — Líneas base no-GNN sin entrenamiento (A2, revisor R2).

  hist_mean   media histórica por nodo-fase y hora del día (conjunto de entrenamiento)
  locf        última observación disponible del medidor antes de la ventana
              (práctica habitual de VEE en sistemas de gestión de medición)
  interp      interpolación temporal lineal entre la última observación previa y la
              primera posterior a la ventana (imputación fuera de línea)

Se evalúan con las MISMAS máscaras, métricas y física corregida que los modelos.
En los nodos observados la predicción es el valor real, así que salida cruda y
estado compuesto coinciden.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from framework import datos as D                        # noqa: E402
from framework.fisica import FisicaNP                   # noqa: E402
from framework.metricas import precision, per_snapshot_mae, original_physics  # noqa: E402
from correr import RATES, MASK_SEEDS                    # noqa: E402


def hour_of(tf):
    h = np.mod(np.arctan2(tf[..., 0], tf[..., 1]) * 24 / (2 * np.pi), 24)
    return np.floor(h + 1e-6).astype(int) % 24


def main():
    data = D.load()
    mu, sg = data["mu"], data["sigma"]
    tr = data["train"] * sg + mu
    va = data["val"] * sg + mu
    te = data["test"] * sg + mu
    fis = FisicaNP(D.FISICA)
    n, T, N, F = te.shape

    # media histórica por nodo × hora (entrenamiento)
    h_tr = hour_of(data["time_train"]).reshape(-1)
    flat = tr.reshape(-1, N, F)
    hist = np.stack([flat[h_tr == h].mean(0) for h in range(24)])          # (24, N, F)
    h_te = hour_of(data["time_test"])                                        # (n, T)
    pred_hist = hist[h_te]                                                   # (n, T, N, F)

    res_root = HERE / "resultados"
    for kind in ("random", "cluster"):
        for rate in RATES:
            for seed in MASK_SEEDS:
                mask = D.load_mask(kind, rate, seed, "test")
                miss = mask[:, 0, :, 0] > 0                                  # (n, N) medidor caído en la ventana
                # LOCF e interpolación: recorrido cronológico de las ventanas de test
                last = np.repeat(va[-1, -1][None], 1, 0)[0].copy()          # (N, F) última lectura conocida
                locf = np.empty_like(te)
                prev_val = np.zeros((n, N, F)); prev_dist = np.zeros((n, N))
                age = np.zeros(N)
                for w in range(n):
                    locf[w] = last[None]
                    prev_val[w] = last; prev_dist[w] = age + 1
                    obs = ~miss[w]
                    last[obs] = te[w, -1, obs]
                    age = np.where(obs, 0, age + T)
                nxt = np.zeros((n, N, F)); nxt_ok = np.zeros((n, N), bool); nxt_dist = np.zeros((n, N))
                fut = te[-1, -1].copy(); ok = np.zeros(N, bool); dist = np.zeros(N)
                for w in range(n - 1, -1, -1):
                    nxt[w] = fut; nxt_ok[w] = ok; nxt_dist[w] = dist + 1
                    obs = ~miss[w]
                    fut[obs] = te[w, 0, obs]; ok = ok | obs
                    dist = np.where(obs, 0, dist + T)
                interp = np.empty_like(te)
                for t in range(T):
                    a = (prev_dist + t) / (prev_dist + T - 1 + nxt_dist)              # fracción del tramo
                    a = np.where(nxt_ok, a, 0.0)[..., None]
                    interp[:, t] = (1 - a) * prev_val + a * nxt
                for name, pred_full in (("hist_mean", pred_hist), ("locf", locf), ("interp", interp)):
                    pred = np.where(mask > 0, pred_full, te)
                    out = res_root / f"baseline_{name}"
                    out.mkdir(parents=True, exist_ok=True)
                    path = out / "rows.jsonl"
                    if kind == "random" and rate == RATES[0] and seed == MASK_SEEDS[0]:
                        path.unlink(missing_ok=True)
                        extras = {}
                    prec = precision(pred, te, mask, data["phase_idx"], data["node_type"])
                    cons = fis.consistency(pred, te, mask, data["q_test"])
                    row = {"kind": kind, "rate": rate, "seed": seed}
                    for k, v in prec.items():
                        for mk, mv in v.items():
                            row[f"{k}.{mk}"] = mv
                    for law in ("ohm", "kcl"):
                        for mk, mv in cons[law].items():
                            if mk != "per_element":
                                row[f"{law}.{mk}"] = mv
                    if kind == "random" and seed == 42:
                        for mk, mv in original_physics(pred, data["incidence"], data["edge_index"],
                                                       data["edge_attr"]).items():
                            row[f"orig_raw.{mk}"] = mv; row[f"orig_comp.{mk}"] = mv
                        g, pv = per_snapshot_mae(pred, te, mask)
                        np.savez_compressed(out / f"snap_r{int(rate*100)}.npz", g=g, pv=pv)
                    with open(path, "a") as fh:
                        fh.write(json.dumps(row) + "\n")
            print(f"✓ {kind} {int(rate*100)} %")
    for name in ("hist_mean", "locf", "interp"):
        out = res_root / f"baseline_{name}"
        rows = [json.loads(l) for l in open(out / "rows.jsonl")]
        json.dump({"info": {"model": name, "block": "A2", "n_params": 0}, "rows": rows},
                  open(out / "metricas.json", "w"))
        r = [x for x in rows if x["kind"] == "random" and x["seed"] == 42]
        print(f"{name:10s} MAE seed42 = " + " / ".join(f"{x['global.mae']:.4f}" for x in r))


if __name__ == "__main__":
    main()
