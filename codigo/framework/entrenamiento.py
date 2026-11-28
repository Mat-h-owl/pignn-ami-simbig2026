"""entrenamiento.py — Protocolo del manuscrito con las correcciones de la revisión.

Igual que el manuscrito: AdamW (lr 3e-3, wd 1e-5) + coseno, lote 8, grad-clip 1.0,
amplificación ×5 con las semillas {42, 123, 456, 789, 2024}, pool de severidad
{0.1, 0.3, 0.5}, parada temprana con paciencia 20 sobre la máscara fija de
validación (30 %, semilla 42).

Cambios de la revisión:
  * A1 — la semilla de INICIALIZACIÓN (pesos y orden de los lotes) es independiente
    de las semillas de amplificación → réplicas independientes.
  * A5/H4 — la parada temprana se aplica a TODOS los modelos con el mismo tope de
    épocas; se registra tiempo por época y memoria pico.
  * El estado completo (modelo, optimizador, scheduler, RNG) se guarda cada época:
    una interrupción no altera la trayectoria.
"""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import build_node_input
from .datos import AMIDatasetQ, load_mask

AUG_SEEDS = [42, 123, 456, 789, 2024]
TRAIN_RATES = [0.10, 0.30, 0.50]


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def peak_mem_gb(dev):
    if dev.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    return float("nan")


def _batch(b, dev, graph):
    target, mask, x_time, qcap = (t.to(dev) for t in b)
    return target, mask, x_time, qcap, build_node_input(target, mask, graph["phase_id"])


@torch.no_grad()
def val_loss(model, loader, graph, dev):
    model.eval()
    tot, nb = 0.0, 0
    for b in loader:
        target, mask, x_time, qcap, x = _batch(b, dev, graph)
        tot += float(model.data_loss(model(x, x_time, graph), target, mask))
        nb += 1
    return tot / max(nb, 1)


def train(model, data, graph, out: Path, dev, init_seed, max_epochs=100, patience=20,
          lr=3e-3, wd=1e-5, batch=8, clip=1.0, log=print):
    out.mkdir(parents=True, exist_ok=True)
    st_p, best_p, log_p = out / "state.pt", out / "best_model.pt", out / "train_log.csv"
    seed_all(init_seed)
    model = model.to(dev)
    tr = AMIDatasetQ(data["train"], data["time_train"], data["meter_groups"], "train",
                     missing_rate=TRAIN_RATES, aug_seeds=AUG_SEEDS, qcap=data["q_train"])
    va = AMIDatasetQ(data["val"], data["time_val"], data["meter_groups"], "val",
                     fixed_mask=load_mask("random", 0.30, 42, "val"), qcap=data["q_val"])
    gen = torch.Generator().manual_seed(init_seed)
    tl = DataLoader(tr, batch_size=batch, shuffle=True, generator=gen)
    vl = DataLoader(va, batch_size=batch, shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    start, best, best_ep, bad, peak = 1, float("inf"), -1, 0, 0.0
    if st_p.exists():
        s = torch.load(st_p, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"])
        gen.set_state(s["gen"]); torch.set_rng_state(s["rng"])
        start, best, best_ep, bad, peak = s["epoch"] + 1, s["best"], s["best_ep"], s["bad"], s["peak"]
        keep = list(csv.reader(open(log_p)))[: s["epoch"] + 1]
        with open(log_p, "w", newline="") as fh:
            csv.writer(fh).writerows(keep)
        if s["done"]:
            start = max_epochs + 1
        else:
            log(f"    ↻ reanudando desde la época {start}")
    with open(log_p, "a" if start > 1 else "w", newline="") as fh:
        w = csv.writer(fh)
        if start == 1:
            w.writerow(["epoch", "train_loss", "train_data", "train_phys", "val_loss", "seconds"])
        for ep in range(start, max_epochs + 1):
            tr.epoch = ep
            model.train()
            t0, tot, dat, phy, nb = time.time(), 0.0, 0.0, 0.0, 0
            for b in tl:
                target, mask, x_time, qcap, x = _batch(b, dev, graph)
                o = model(x, x_time, graph)
                d = model.data_loss(o, target, mask)
                loss = d
                if getattr(model, "physics_alpha", 0) > 0 and hasattr(model, "physics_loss"):
                    p = model.physics_loss(o, target, mask, qcap)
                    loss = d + model.physics_alpha * p
                    phy += float(p.detach())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
                tot += float(loss.detach()); dat += float(d.detach()); nb += 1
            sch.step()
            if dev.type == "mps":
                torch.mps.synchronize()
            peak = max(peak, peak_mem_gb(dev))
            v = val_loss(model, vl, graph, dev)
            secs = round(time.time() - t0, 2)
            w.writerow([ep, tot / nb, dat / nb, phy / nb, v, secs]); fh.flush()
            if v < best - 1e-6:
                best, best_ep, bad = v, ep, 0
                torch.save(model.state_dict(), best_p)
            else:
                bad += 1
            done = bad >= patience or ep == max_epochs
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                        "gen": gen.get_state(), "rng": torch.get_rng_state(), "epoch": ep,
                        "best": best, "best_ep": best_ep, "bad": bad, "peak": peak, "done": done}, st_p)
            if ep == 1 or ep % 10 == 0 or done:
                log(f"    ép {ep:3d}  train {tot/nb:.5f}  val {v:.5f}  best {best:.5f}@{best_ep}  ({secs}s)")
            if done:
                break
    rows = list(csv.DictReader(open(log_p)))
    secs = [float(r["seconds"]) for r in rows]
    info = {"init_seed": init_seed, "epochs_run": len(rows), "best_epoch": best_ep,
            "best_val": best, "stop": "paciencia" if bad >= patience else "tope",
            "train_sec": round(sum(secs), 1), "sec_per_epoch": round(float(np.mean(secs)), 2),
            "peak_mem_gb": round(peak, 2),
            "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "max_epochs": max_epochs, "patience": patience}
    json.dump(info, open(out / "training_info.json", "w"), indent=2)
    model.load_state_dict(torch.load(best_p, map_location=dev, weights_only=False))
    return info
