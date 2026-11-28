#!/usr/bin/env python3
"""re_evaluar.py — Re-evalúa los modelos ya entrenados (best_model.pt) sin reentrenar.

Se usa cuando cambia una MÉTRICA (no el entrenamiento). Caso de esta revisión: el
balance de corriente (KCL) excluye ahora los nodos adyacentes a los 8 interruptores
del IEEE 123 (|Z| ≈ 1.7e-7 p.u.), donde Y = Z⁻¹ amplificaba cualquier error de voltaje.
El término físico de entrenamiento (ley de Ohm) no cambia, así que los pesos son válidos.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from framework import datos as D                       # noqa: E402
from framework.fisica import FisicaNP, FisicaTorch     # noqa: E402
from correr import evaluate                            # noqa: E402
import models                                          # noqa: E402


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data = D.load(); graph = D.graph_tensors(data, dev)
    fis = FisicaNP(D.FISICA)
    scaler = {"mu": data["mu"], "sigma": data["sigma"]}
    done = 0
    for mj in sorted((HERE / "resultados").glob("*/metricas.json")):
        d = mj.parent
        if d.name.startswith("baseline_") or not (d / "best_model.pt").exists():
            continue
        j = json.load(open(mj))
        if j.get("reevaluado_kcl_v2"):
            continue
        info = j["info"]
        ft = FisicaTorch(D.FISICA, data["mu"], data["sigma"], 1.0).to(dev)
        model = models.build(info["model"], scaler, ft, info.get("alpha", 0.0)).to(dev)
        model.load_state_dict(torch.load(d / "best_model.pt", map_location=dev, weights_only=False))
        rows, extra = evaluate(model, data, graph, fis, dev)
        np.savez_compressed(d / "extra.npz", **extra)
        json.dump({"info": info, "rows": rows, "reevaluado_kcl_v2": True}, open(mj, "w"))
        done += 1
        r = [x for x in rows if x["kind"] == "random" and x["seed"] == 42 and x["rate"] == 0.3][0]
        print(f"✓ {d.name}: MAE30={r['global.mae']:.4f}  KCL dev={r['kcl.dev_mean']:.4f}  Ohm dev={r['ohm.dev_mean']:.2e}",
              flush=True)
    print(f"re-evaluados: {done}")


if __name__ == "__main__":
    main()
