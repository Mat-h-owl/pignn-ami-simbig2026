#!/usr/bin/env python3
"""seleccion_alpha.py — Selección de α con el conjunto de VALIDACIÓN (no con test).

Para cada α del barrido (semillas 1-3; α = 0 es la GNN) se re-infiere sobre la
máscara fija de validación (30 %, semilla 42) y se calculan el MAE global en
unidades físicas y la desviación del residuo de Ohm respecto al estado real.

Criterio declarado: α* = argmin MAE global de validación entre α > 0 (la métrica
de exactitud principal del paper). El conjunto de prueba no interviene.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from framework import datos as D                       # noqa: E402
from framework.dataset import build_node_input         # noqa: E402
from framework.fisica import FisicaNP, FisicaTorch     # noqa: E402
import models                                          # noqa: E402


@torch.no_grad()
def infer_val(model, data, graph, mask, dev):
    ds = D.AMIDatasetQ(data["val"], data["time_val"], data["meter_groups"], "val",
                       fixed_mask=mask, qcap=data["q_val"])
    model.eval()
    out = []
    for t, m, xt, _q in DataLoader(ds, batch_size=8, shuffle=False):
        t, m, xt = t.to(dev), m.to(dev), xt.to(dev)
        out.append(model.predict(build_node_input(t, m, graph["phase_id"]), xt, graph).cpu().numpy())
    return np.concatenate(out, 0)


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data = D.load(); graph = D.graph_tensors(data, dev)
    fis = FisicaNP(D.FISICA)
    mu, sg = data["mu"], data["sigma"]
    true = data["val"] * sg + mu
    mask = D.load_mask("random", 0.30, 42, "val")
    m = mask == 1
    res = {}
    for d in sorted((HERE / os.environ.get("SIMBIG_RES", "resultados")).glob("*_s[123]")):
        if not (d / "best_model.pt").exists() or d.name.startswith(("mlp", "baseline")):
            continue
        info = json.load(open(d / "training_info.json"))
        alpha = 0.0 if info["model"] == "gnn" else float(info["alpha"])
        ft = FisicaTorch(D.FISICA, mu, sg, 1.0).to(dev)
        model = models.build(info["model"], {"mu": mu, "sigma": sg}, ft, alpha).to(dev)
        model.load_state_dict(torch.load(d / "best_model.pt", map_location=dev, weights_only=False))
        pred = infer_val(model, data, graph, mask, dev) * sg + mu
        mae = float(np.abs(pred - true)[m].mean())
        ohm = fis.consistency(pred, true, mask, data["q_val"])["ohm"]["dev_mean"]
        res.setdefault(f"{alpha:g}", []).append({"run": d.name, "val_mae": mae, "val_ohm_dev": ohm})
        print(f"{d.name:18s} α={alpha:g}  val MAE={mae:.4f}  val Ohm dev={ohm:.2e}", flush=True)
    summ = {a: {"val_mae_mean": float(np.mean([x["val_mae"] for x in v])),
                "val_mae_sd": float(np.std([x["val_mae"] for x in v], ddof=1)),
                "val_ohm_dev_mean": float(np.mean([x["val_ohm_dev"] for x in v])), "n": len(v)}
            for a, v in res.items()}
    cand = {a: s for a, s in summ.items() if float(a) > 0}
    best = min(cand, key=lambda a: cand[a]["val_mae_mean"])
    out = {"criterio": "argmin MAE global de validación (máscara 30 %, semilla 42) entre α > 0",
           "alpha_seleccionado": float(best), "resumen": summ, "detalle": res}
    od = HERE / os.environ.get("SIMBIG_OUT", "analisis")
    od.mkdir(exist_ok=True)
    json.dump(out, open(od / "seleccion_alpha.json", "w"), indent=2)
    print(f"α* (validación) = {best}")
    for a in sorted(summ, key=float):
        s = summ[a]
        print(f"  α={a:>5}: val MAE {s['val_mae_mean']:.4f} ± {s['val_mae_sd']:.4f} · Ohm dev {s['val_ohm_dev_mean']:.2e}")


if __name__ == "__main__":
    main()
