#!/usr/bin/env python3
"""comparar_epocas.py — Tabla de decisión con tope de 100 frente a 200 épocas.

Lee resultados/ (tope 100) y resultados_200ep/ (tope 200) con las mismas
convenciones de analisis.py:
  * fallas aleatorias: máscara fija semilla 42 (como la Tabla global del paper)
  * fallas agrupadas: media de las 5 máscaras
  * media ± sd sobre las 5 semillas de inicialización
Las líneas base no se entrenan: se leen de resultados/.

Salida: analisis_200ep/tabla_decision.md y resumen_200ep.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analisis import val, val_maskavg  # noqa: E402

R100, R200, OUT = HERE / "resultados", HERE / "resultados_200ep", HERE / "analisis_200ep"
RATES = [0.10, 0.30, 0.50]
MODELS = [("gnn", 0.0, "GNN"), ("pignn", 0.01, "PIGNN α=0,01"), ("pignn", 0.1, "PIGNN α=0,1")]
VARS = [("P_kW", "P"), ("Q_kVAR", "Q"), ("V_pu", "V"), ("theta_deg", "θ (°)")]


def load(root, model, alpha):
    out = []
    for s in (1, 2, 3, 4, 5):
        rid = f"{model}_s{s}" if model != "pignn" else f"pignn_a{alpha:g}_s{s}"
        f = root / rid / "metricas.json"
        if f.exists():
            j = json.load(open(f))
            ex = root / rid / "extra.npz"
            out.append({"rows": j["rows"], "info": j["info"],
                        "extra": dict(np.load(ex)) if ex.exists() else {}})
    return out


def hist():
    j = json.load(open(R100 / "baseline_hist_mean" / "metricas.json"))
    return [{"rows": j["rows"], "info": j["info"], "extra": {}}]


def m(runs, f):
    v = [f(r) for r in runs]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) if v else (np.nan, 0.0)


def c(x, d=3):
    return "--" if np.isnan(x[0]) else f"{x[0]:.{d}f}".replace(".", ",")


def main():
    OUT.mkdir(exist_ok=True)
    H = hist()
    G = {(lab, ep): load(root, mo, a) for mo, a, lab in MODELS for ep, root in ((100, R100), (200, R200))}
    labs = [lab for _, _, lab in MODELS]
    md, res = [], {}

    # 1) tabla de decisión ------------------------------------------------- #
    md += ["## 1. Tabla de decisión: MAE global (menor es mejor)", "",
           "| Escenario | Media histórica | " + " | ".join(f"{l} (100 → 200)" for l in labs) + " | Mejor (200 ép) |",
           "|---" * (len(labs) + 3) + "|"]
    for kind, nombre in (("random", "Fallas aleatorias"), ("cluster", "Concentrador caído")):
        for rate in RATES:
            f = (lambda r: val(r, "global.mae", rate=rate)) if kind == "random" else \
                (lambda r: val_maskavg(r, "global.mae", "cluster", rate))
            h = m(H, f)
            cells, best = [], {"Media histórica": h[0]}
            for l in labs:
                a, b = m(G[(l, 100)], f), m(G[(l, 200)], f)
                cells.append(f"{c(a)} → **{c(b)}**")
                best[l] = b[0]
                res.setdefault("decision", {}).setdefault(f"{kind}_{int(rate*100)}", {})[l] = {"100": a, "200": b}
            res["decision"][f"{kind}_{int(rate*100)}"]["hist_mean"] = h
            ganador = min((v, k) for k, v in best.items() if not np.isnan(v))[1]
            md.append(f"| {nombre}, {int(rate*100)} % | {c(h)} | " + " | ".join(cells) + f" | {ganador} |")

    # 2) variables (30 %) --------------------------------------------------- #
    md += ["", "## 2. MAE por variable, fallas aleatorias 30 %", "",
           "| Variable | Media histórica | " + " | ".join(f"{l} (100 → 200)" for l in labs) + " |",
           "|---" * (len(labs) + 2) + "|"]
    for k, nombre in VARS:
        d = 5 if k == "V_pu" else 3
        f = lambda r: val(r, f"{k}.mae", rate=0.30)
        md.append(f"| {nombre} | {c(m(H, f), d)} | " + " | ".join(
            f"{c(m(G[(l, 100)], f), d)} → **{c(m(G[(l, 200)], f), d)}**" for l in labs) + " |")

    # 3) física (30 %) ------------------------------------------------------ #
    md += ["", "## 3. Consistencia física del estado reconstruido, fallas aleatorias 30 %", "",
           "| Residuo | Media histórica | " + " | ".join(f"{l} (100 → 200)" for l in labs) + " |",
           "|---" * (len(labs) + 2) + "|"]
    for k, nombre, esc in (("ohm.res_mean", "Ohm medio (×10⁻⁴ p.u.)", 1e4), ("ohm.res_p95", "Ohm p95 (×10⁻⁴ p.u.)", 1e4),
                           ("kcl.res_mean", "KCL medio (×10⁻² p.u.)", 100.0), ("kcl.res_p95", "KCL p95 (×10⁻² p.u.)", 100.0)):
        f = lambda r: esc * val(r, k, rate=0.30)
        md.append(f"| {nombre} | {c(m(H, f), 2)} | " + " | ".join(
            f"{c(m(G[(l, 100)], f), 2)} → **{c(m(G[(l, 200)], f), 2)}**" for l in labs) + " |")

    # 4) épocas ------------------------------------------------------------- #
    md += ["", "## 4. Épocas de entrenamiento (tope 200, paciencia 20)", "",
           "| Modelo | Épocas por semilla | Mejor época por semilla | Llegaron al tope | Tiempo total (h) |",
           "|---|---|---|---|---|"]
    for l in labs:
        R = G[(l, 200)]
        ep = [r["info"]["epochs_run"] for r in R]
        be = [r["info"]["best_epoch"] for r in R]
        h = sum(r["info"]["train_sec"] for r in R) / 3600
        md.append(f"| {l} | {', '.join(map(str, ep))} | {', '.join(map(str, be))} | "
                  f"{sum(e >= 200 for e in ep)}/{len(ep)} | {h:.1f} |")
        res.setdefault("epocas", {})[l] = {"epochs": ep, "best": be}

    # 5) pruebas PIGNN 0,01 vs GNN ----------------------------------------- #
    md += ["", "## 5. PIGNN α=0,01 frente a GNN (200 épocas)", "",
           "| DLR | Δ MAE | Welch p (semillas) | Wilcoxon p (219 ventanas) | Ventanas donde gana la PIGNN |",
           "|---|---|---|---|---|"]
    A, B = G[("PIGNN α=0,01", 200)], G[("GNN", 200)]
    for rate in RATES:
        if not A or not B:
            break
        ga = [val(r, "global.mae", rate=rate) for r in A]
        gb = [val(r, "global.mae", rate=rate) for r in B]
        key = f"snap_mae_r{int(rate*100)}"
        sa, sb = np.mean([r["extra"][key] for r in A], 0), np.mean([r["extra"][key] for r in B], 0)
        pw = stats.ttest_ind(ga, gb, equal_var=False).pvalue if len(ga) > 1 and len(gb) > 1 else np.nan
        pwil = stats.wilcoxon(sa, sb).pvalue
        d = 100 * (np.mean(ga) - np.mean(gb)) / np.mean(gb)
        md.append(f"| {int(rate*100)} % | {d:+.1f} % | {pw:.2g} | {pwil:.2g} | {100*(sa < sb).mean():.1f} % |")
        res.setdefault("pruebas", {})[str(rate)] = {"delta_pct": d, "welch_p": pw, "wilcoxon_p": float(pwil)}

    (OUT / "tabla_decision.md").write_text("\n".join(md) + "\n")
    json.dump(res, open(OUT / "resumen_200ep.json", "w"), indent=2, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
