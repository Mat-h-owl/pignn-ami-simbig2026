#!/usr/bin/env python3
"""benchmark_costo.py — Costo computacional AISLADO (A5, revisores R2 y R4).

Se ejecuta con la máquina sin otros entrenamientos (las corridas de correr.py se
hicieron en dos procesos paralelos, así que su tiempo por época está inflado).
Mide, para MLP, GNN y PIGNN (α = 0.1), con el protocolo del paper:
  * parámetros entrenables;
  * tiempo por época (media de 3 épocas completas tras 1 de calentamiento);
  * memoria máxima asignada por el driver MPS (muestreada cada 25 lotes);
  * tiempo de inferencia por snapshot (219 snapshots de test, lote 8).
El tiempo total de entrenamiento = tiempo por época × épocas hasta la parada
temprana (media de las réplicas, de training_info.json).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from framework import datos as D                                  # noqa: E402
from framework.dataset import build_node_input                    # noqa: E402
from framework.entrenamiento import AUG_SEEDS, TRAIN_RATES, peak_mem_gb  # noqa: E402
from framework.fisica import FisicaNP, FisicaTorch                # noqa: E402
from correr import infer                                          # noqa: E402
import models                                                     # noqa: E402


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data = D.load(); graph = D.graph_tensors(data, dev)
    fis = FisicaNP(D.FISICA)
    _, dv = fis.ohm(data["train"][:200] * data["sigma"] + data["mu"], data["q_train"][:200])
    s_scale = float(np.abs(dv[..., fis.valid]).mean())
    out = {}
    for m, alpha in (("mlp", 0.0), ("gnn", 0.0), ("pignn", 0.1)):
        torch.manual_seed(0)
        if dev.type == "mps":
            torch.mps.empty_cache()
        ft = FisicaTorch(D.FISICA, data["mu"], data["sigma"], s_scale).to(dev)
        model = models.build(m, {"mu": data["mu"], "sigma": data["sigma"]}, ft, alpha).to(dev)
        tr = D.AMIDatasetQ(data["train"], data["time_train"], data["meter_groups"], "train",
                           missing_rate=TRAIN_RATES, aug_seeds=AUG_SEEDS, qcap=data["q_train"])
        tl = DataLoader(tr, batch_size=8, shuffle=True)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
        times, peak = [], 0.0
        for ep in range(4):
            tr.epoch = ep + 1
            model.train(); t0 = time.time()
            for bi, (target, mask, xt, q) in enumerate(tl):
                target, mask, xt, q = target.to(dev), mask.to(dev), xt.to(dev), q.to(dev)
                o = model(build_node_input(target, mask, graph["phase_id"]), xt, graph)
                loss = model.data_loss(o, target, mask)
                if alpha > 0:
                    loss = loss + alpha * model.physics_loss(o, target, mask, q)
                opt.zero_grad(); loss.backward(); opt.step()
                if bi % 25 == 0:
                    peak = max(peak, peak_mem_gb(dev))
            if dev.type == "mps":
                torch.mps.synchronize()
            times.append(time.time() - t0)
        _, t_inf = infer(model, data, graph, D.load_mask("random", 0.30, 42), dev)
        out[m] = {"n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                  "sec_per_epoch": float(np.mean(times[1:])), "peak_mem_gb": peak,
                  "infer_ms_per_snapshot": 1000 * t_inf}
        print(m, out[m], flush=True)
        del model, opt
    (HERE / "analisis").mkdir(exist_ok=True)
    json.dump(out, open(HERE / "analisis" / "benchmark_costo.json", "w"), indent=2)


if __name__ == "__main__":
    main()
