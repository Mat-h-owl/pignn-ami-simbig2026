#!/usr/bin/env python3
"""correr.py — Experimentos de la revisión (A1, A2-MLP, A3, A5, A6) para SIMBig #86.

Trabajos (cada uno = un entrenamiento + evaluación completa; reanudable):
  A1  réplicas independientes: GNN y PIGNN (α=0.1), semillas de init 1..5
  A2  MLP sin grafo, semillas 1..5            (las líneas base no entrenables: baselines.py)
  A3  barrido de α: PIGNN α ∈ {0.01, 0.05, 0.5, 1.0}, semillas 1..3
      (α=0 ≡ GNN y α=0.1 ≡ PIGNN de A1, mismas semillas)

Evaluación de cada modelo entrenado (mismo checkpoint, re-inferencia por máscara):
  * fallas aleatorias (máscaras fijas del manuscrito) 10/30/50 % × 5 semillas de máscara
  * fallas agrupadas por concentrador (A6) 10/30/50 % × 5 semillas
  * física corregida (Ohm por rama, KCL por nodo) sobre el estado compuesto
  * métricas físicas ORIGINALES sobre salida cruda y compuesta (semilla 42)
  * MAE por snapshot (tests pareados) y tiempo de inferencia por snapshot (A5)

Uso (venv con torch + scipy, p. ej. ../../modulo_02_stgnn_a_v1/.venv):
    python correr.py                 # todos los trabajos, en orden de prioridad
    python correr.py --only A1       # solo un bloque
    python correr.py --smoke         # prueba rápida
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from framework import datos as D                        # noqa: E402
from framework.dataset import build_node_input          # noqa: E402
from framework.entrenamiento import train               # noqa: E402
from framework.fisica import FisicaNP, FisicaTorch      # noqa: E402
from framework.metricas import precision, per_snapshot_mae, original_physics  # noqa: E402
import models                                           # noqa: E402

RATES = [0.10, 0.30, 0.50]
MASK_SEEDS = [42, 123, 456, 789, 2024]
MAX_EPOCHS, PATIENCE = 100, 20


def jobs():
    J = []
    for s in (1, 2, 3, 4, 5):
        J += [("A2", "mlp", 0.0, s)]
    for s in (1, 2, 3, 4, 5):
        J += [("A1", "gnn", 0.0, s), ("A1", "pignn", 0.1, s)]
    for s in (1, 2, 3):
        for a in (0.01, 0.05, 0.5, 1.0):
            J += [("A3", "pignn", a, s)]
    for s in (4, 5):                     # α = 0.01 (mejor compromiso del barrido) con 5 réplicas
        J += [("A3", "pignn", 0.01, s)]
    return J


def run_id(model, alpha, seed):
    return f"{model}_s{seed}" if model != "pignn" else f"pignn_a{alpha:g}_s{seed}"


@torch.no_grad()
def infer(model, data, graph, mask, dev):
    ds = D.AMIDatasetQ(data["test"], data["time_test"], data["meter_groups"], "test",
                       fixed_mask=mask, qcap=data["q_test"])
    model.eval()
    out, t0 = [], time.time()
    for target, m, xt, _q in DataLoader(ds, batch_size=8, shuffle=False):
        target, m, xt = target.to(dev), m.to(dev), xt.to(dev)
        out.append(model.predict(build_node_input(target, m, graph["phase_id"]), xt, graph).cpu().numpy())
    if dev.type == "mps":
        torch.mps.synchronize()
    return np.concatenate(out, 0), (time.time() - t0) / len(ds)


def evaluate(model, data, graph, fis, dev, seeds=MASK_SEEDS):
    mu, sg = data["mu"], data["sigma"]
    true = data["test"] * sg + mu
    rows, extra = [], {}
    for kind in ("random", "cluster"):
        for rate in RATES:
            for seed in seeds:
                mask = D.load_mask(kind, rate, seed, "test")
                pred_n, t_snap = infer(model, data, graph, mask, dev)
                pred = pred_n * sg + mu
                prec = precision(pred, true, mask, data["phase_idx"], data["node_type"])
                cons = fis.consistency(pred, true, mask, data["q_test"])
                row = {"kind": kind, "rate": rate, "seed": seed, "infer_sec_per_snapshot": t_snap}
                for k, v in prec.items():
                    for mk, mv in v.items():
                        row[f"{k}.{mk}"] = mv
                for law in ("ohm", "kcl"):
                    for mk, mv in cons[law].items():
                        if mk != "per_element":
                            row[f"{law}.{mk}"] = mv
                if kind == "random" and seed == 42:
                    comp = np.where(mask > 0, pred, true)
                    for st_name, st in (("raw", pred), ("comp", comp)):
                        for mk, mv in original_physics(st, data["incidence"], data["edge_index"],
                                                       data["edge_attr"]).items():
                            row[f"orig_{st_name}.{mk}"] = mv
                    g, pv = per_snapshot_mae(pred, true, mask)
                    extra[f"snap_mae_r{int(rate*100)}"] = g
                    extra[f"snap_mae_var_r{int(rate*100)}"] = pv
                    extra[f"ohm_elem_r{int(rate*100)}"] = cons["ohm"]["per_element"]
                    extra[f"kcl_elem_r{int(rate*100)}"] = cons["kcl"]["per_element"]
                rows.append(row)
    return rows, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--res", default="resultados", help="carpeta de resultados")
    ap.add_argument("--principal", action="store_true",
                    help="solo GNN, PIGNN α=0.01 y PIGNN α=0.1 con 5 semillas")
    ap.add_argument("--part", default=None, help="k/n: este proceso corre los trabajos i %% n == k")
    args = ap.parse_args()
    res_root = HERE / ("resultados_smoke" if args.smoke else args.res)
    res_root.mkdir(exist_ok=True)
    logf = open(res_root / "correr.log", "a")

    def log(m):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {m}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data = D.load()
    graph = D.graph_tensors(data, dev)
    fis = FisicaNP(D.FISICA)
    # escala del término físico: |ΔṼ| medio en entrenamiento (ramas de línea)
    _, dv = fis.ohm(data["train"][:200] * data["sigma"] + data["mu"], data["q_train"][:200])
    s_scale = float(np.abs(dv[..., fis.valid]).mean())
    scaler = {"mu": data["mu"], "sigma": data["sigma"]}
    log(f"device={dev} · escala física |ΔṼ|={s_scale:.3e} p.u. · trabajos={len(jobs())} · tope={args.max_epochs} ép")

    J = [j for j in jobs() if args.only is None or j[0] == args.only]
    if args.principal:
        J = [(b, m, a, s) for s in (1, 2, 3, 4, 5)
             for b, m, a in (("A1", "gnn", 0.0), ("A3", "pignn", 0.01), ("A1", "pignn", 0.1))]
    if args.part:
        k, n = map(int, args.part.split("/"))
        J = [j for j in J if not (res_root / run_id(j[1], j[2], j[3]) / "metricas.json").exists()]
        J = [j for i, j in enumerate(J) if i % n == k]
    if args.smoke:
        J = [("A2", "mlp", 0.0, 1), ("A1", "gnn", 0.0, 1), ("A1", "pignn", 0.1, 1)]
    for block, model_name, alpha, seed in J:
        rid = run_id(model_name, alpha, seed)
        out = res_root / rid
        if (out / "metricas.json").exists():
            continue
        log(f"━━ [{block}] {rid}")
        ft = FisicaTorch(D.FISICA, data["mu"], data["sigma"], s_scale).to(dev)
        torch.manual_seed(seed)
        model = models.build(model_name, scaler, fisica_torch=ft, alpha=alpha)
        info = train(model, data, graph, out, dev, init_seed=seed,
                     max_epochs=2 if args.smoke else args.max_epochs, patience=PATIENCE, log=log)
        info.update({"block": block, "model": model_name, "alpha": alpha})
        json.dump(info, open(out / "training_info.json", "w"), indent=2)
        log(f"  entrenado: {info['epochs_run']} ép ({info['stop']}), mejor {info['best_epoch']}, "
            f"val {info['best_val']:.5f}, {info['sec_per_epoch']} s/ép, {info['peak_mem_gb']} GB, "
            f"{info['n_params']:,} parámetros")
        t0 = time.time()
        rows, extra = evaluate(model, data, graph, fis, dev, seeds=[42] if args.smoke else MASK_SEEDS)
        np.savez_compressed(out / "extra.npz", **extra)
        json.dump({"info": info, "rows": rows}, open(out / "metricas.json", "w"))
        r = [x for x in rows if x["kind"] == "random" and x["seed"] == 42]
        log("  evaluado en %.0fs · MAE seed42 = %s" % (time.time() - t0,
            " / ".join(f"{x['global.mae']:.4f}" for x in r)))
        (out / "state.pt").unlink(missing_ok=True)
        if dev.type == "mps":
            torch.mps.empty_cache()
    log("FIN")


if __name__ == "__main__":
    main()
