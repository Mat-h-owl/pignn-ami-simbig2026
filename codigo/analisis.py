#!/usr/bin/env python3
"""analisis.py — Tablas, pruebas estadísticas y figuras de la revisión (A1–A6).

Lee resultados/*/metricas.json y escribe en ./analisis/:
  tablas/*.md, tablas/*.tex      (tablas LaTeX listas para \\input en el paper)
  figuras/*.pdf|png              (figuras del paper)
  resumen.json                   (cifras clave para el texto y la carta de respuesta)

Convenciones: media ± desviación estándar sobre las semillas de inicialización
(5 en A1/A2, 3 en A3). Máscaras fijas del manuscrito (semilla 42) para las tablas
principales; las otras 4 semillas de máscara y las fallas agrupadas, para robustez.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# SIMBIG_RES / SIMBIG_OUT permiten analizar otra corrida (p. ej. tope de 200 épocas)
RES = HERE / os.environ.get("SIMBIG_RES", "resultados")
OUT = HERE / os.environ.get("SIMBIG_OUT", "analisis")
TAB, FIG = OUT / "tablas", OUT / "figuras"
ORIG = HERE / "data" / "manuscrito_original"
RATES = [0.10, 0.30, 0.50]
DLR = {0.10: "10\\%", 0.30: "30\\%", 0.50: "50\\%"}
VARS = [("P_kW", "$P$"), ("Q_kVAR", "$Q$"), ("V_pu", "$V$"), ("theta_deg", "$\\theta$")]
NAMES = {"hist_mean": "Historical mean", "locf": "Last observation",
         "interp": "Temporal interp.", "mlp": "MLP (no graph)", "gnn": "GNN",
         "pignn": "PIGNN ($\\alpha=0.1$)", "pignn001": "PIGNN ($\\alpha=0.01$)"}


# --------------------------------------------------------------------------- #
def load_runs():
    runs = []
    for d in sorted(RES.glob("*/metricas.json")):
        j = json.load(open(d))
        info = j["info"]
        name = d.parent.name
        if name.startswith("baseline_"):
            model, alpha, seed = name.replace("baseline_", ""), 0.0, 0
        else:
            model, alpha, seed = info["model"], float(info.get("alpha", 0.0)), int(info["init_seed"])
        extra = d.parent / "extra.npz"
        runs.append({"name": name, "model": model, "alpha": alpha, "seed": seed, "info": info,
                     "rows": j["rows"], "dir": d.parent,
                     "extra": dict(np.load(extra)) if extra.exists() else {}})
    return runs


def sel(runs, model, alpha=None):
    out = [r for r in runs if r["model"] == model]
    if alpha is not None:
        out = [r for r in out if abs(r["alpha"] - alpha) < 1e-12]
    return out


def grp(runs, key):
    """Grupos de réplicas: pignn = α 0.1 (valor del manuscrito); pignn001 = α 0.01
    (seleccionado por validación, ver seleccion_alpha.py)."""
    if key == "pignn":
        return sel(runs, "pignn", 0.1)
    if key == "pignn001":
        return sel(runs, "pignn", 0.01)
    return sel(runs, key)


def val(run, key, kind="random", rate=0.30, seed=42):
    for x in run["rows"]:
        if x["kind"] == kind and abs(x["rate"] - rate) < 1e-9 and x["seed"] == seed:
            return x.get(key, float("nan"))
    return float("nan")


def val_maskavg(run, key, kind, rate):
    v = [x.get(key, np.nan) for x in run["rows"] if x["kind"] == kind and abs(x["rate"] - rate) < 1e-9]
    return float(np.nanmean(v)) if v else float("nan")


def ms(vals):
    v = np.asarray([x for x in vals if not (isinstance(x, float) and math.isnan(x))], float)
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0), len(v)


def fmt(m, s, d=4, sd=True):
    if math.isnan(m):
        return "--"
    if not sd or s == 0:
        return f"{m:.{d}f}"
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def sig(x, n=3):
    if math.isnan(x):
        return "--"
    if x == 0:
        return "0"
    return f"{x:.{n}g}" if abs(x) < 1e-2 or abs(x) >= 1e3 else f"{x:.{n}f}".rstrip("0").rstrip(".")


def write(name, md, tex):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.md").write_text(md)
    (TAB / f"{name}.tex").write_text(tex)


def bold_min(cells, idxs):
    """Pone en negrita la menor media entre las celdas indicadas (texto 'm $\\pm$ s')."""
    def mean_of(c):
        try:
            return float(re.split(r"\s", c.replace("\\textbf{", ""))[0])
        except ValueError:
            return float("inf")
    b = min(idxs, key=lambda i: mean_of(cells[i]))
    cells[b] = f"\\textbf{{{cells[b]}}}"
    return cells


# --------------------------------------------------------------------------- #
def tabla_global(runs, R):
    """Tabla 2: exactitud global por DLR, con líneas base y réplicas."""
    order = ["hist_mean", "locf", "interp", "mlp", "gnn", "pignn001", "pignn"]
    lines, md = [], ["| Model | DLR | MAE | RMSE | sMAPE |", "|---|---|---|---|---|"]
    for m in order:
        rs = grp(runs, m)
        if not rs:
            continue
        for i, rate in enumerate(RATES):
            cells = []
            for k in ("global.mae", "global.rmse", "global.smape"):
                mu_, sd_, n = ms([val(r, k, rate=rate) for r in rs])
                cells.append(fmt(mu_, sd_, 4 if k != "global.rmse" else 4, sd=n > 1))
                R.setdefault("global", {}).setdefault(m, {}).setdefault(str(rate), {})[k] = [mu_, sd_, n]
            label = (f"\\multirow{{3}}{{*}}{{{NAMES[m]}}}" if i == 0 else "")
            lines.append(f"{label} & {DLR[rate]} & " + " & ".join(cells) + " \\\\")
            md.append(f"| {NAMES[m]} | {int(rate*100)}% | " + " | ".join(c.replace('$\\pm$', '±') for c in cells) + " |")
        lines.append("\\midrule")
    lines = lines[:-1]
    tex = ("\\begin{tabular}{llccc}\n\\toprule\nModel & DLR & MAE & RMSE & sMAPE \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_global", "\n".join(md) + "\n", tex)


def pruebas(runs, R):
    """A1: significancia GNN vs PIGNN y GNN vs MLP (Welch entre semillas; Wilcoxon por snapshot)."""
    md = ["| Comparison | DLR | Δ MAE | Welch p (seeds) | Wilcoxon p (219 snapshots) | effect r |", "|---|---|---|---|---|---|"]
    tex_rows = []
    for a_m, b_m, lab in (("pignn001", "gnn", "PIGNN ($\\alpha$=0.01) vs GNN"),
                          ("pignn", "gnn", "PIGNN ($\\alpha$=0.1) vs GNN"), ("gnn", "mlp", "GNN vs MLP"),
                          ("gnn", "hist_mean", "GNN vs hist. mean"),
                          ("pignn001", "hist_mean", "PIGNN ($\\alpha$=0.01) vs hist. mean")):
        A = grp(runs, a_m)
        B = grp(runs, b_m)
        if not A or not B:
            continue
        for rate in RATES:
            key = f"snap_mae_r{int(rate*100)}"
            ga = [val(r, "global.mae", rate=rate) for r in A]
            gb = [val(r, "global.mae", rate=rate) for r in B]
            d = 100 * (np.mean(ga) - np.mean(gb)) / np.mean(gb)
            p_w = stats.ttest_ind(ga, gb, equal_var=False).pvalue if len(ga) > 1 and len(gb) > 1 else float("nan")
            sa = np.mean([r["extra"][key] for r in A if key in r["extra"]], 0) if A[0]["extra"] else None
            if b_m.startswith(("hist", "locf", "interp")):
                sb = np.load(RES / f"baseline_{b_m}" / f"snap_r{int(rate*100)}.npz")["g"]
            else:
                sb = np.mean([r["extra"][key] for r in B if key in r["extra"]], 0)
            diff = sa - sb
            wt = stats.wilcoxon(sa, sb)
            rk = stats.rankdata(np.abs(diff))
            r_rb = float((rk[diff > 0].sum() - rk[diff < 0].sum()) / rk.sum())
            R.setdefault("tests", {}).setdefault(lab, {})[str(rate)] = {
                "delta_pct": d, "welch_p": p_w, "wilcoxon_p": float(wt.pvalue), "rank_biserial": r_rb,
                "frac_snapshots_a_better": float((diff < 0).mean())}
            md.append(f"| {lab} | {int(rate*100)}% | {d:+.1f}% | {p_w:.2g} | {wt.pvalue:.2g} | {r_rb:+.2f} |")
            tex_rows.append(f"{lab} & {DLR[rate]} & ${d:+.1f}\\%$ & {sig(p_w, 2)} & {sig(float(wt.pvalue), 2)} & ${r_rb:+.2f}$ \\\\")
    tex = ("\\begin{tabular}{llcccc}\n\\toprule\nComparison & DLR & $\\Delta$MAE & $p$ (Welch, seeds) & "
           "$p$ (Wilcoxon, snapshots) & $r_{rb}$ \\\\\n\\midrule\n" + "\n".join(tex_rows)
           + "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_pruebas", "\n".join(md) + "\n", tex)


def tabla_variables(runs, R):
    """Tabla 3: MAE y sMAPE por variable (media ± sd)."""
    md = ["| Model | Metric | DLR | P | Q | V | θ |", "|---|---|---|---|---|---|---|"]
    tex = []
    for metric in ("mae", "smape"):
        for m in ("hist_mean", "gnn", "pignn001", "pignn"):
            rs = grp(runs, m)
            if not rs:
                continue
            for i, rate in enumerate(RATES):
                cells = []
                for v, _ in VARS:
                    mu_, sd_, n = ms([val(r, f"{v}.{metric}", rate=rate) for r in rs])
                    R.setdefault("vars", {}).setdefault(m, {}).setdefault(metric, {}).setdefault(str(rate), {})[v] = [mu_, sd_]
                    d = 5 if v == "V_pu" and metric == "mae" else (4 if metric == "smape" or v == "theta_deg" else 3)
                    cells.append(fmt(mu_, sd_, d, sd=n > 1))
                lab = f"\\multirow{{3}}{{*}}{{{NAMES[m]}}}" if i == 0 else ""
                mlab = metric.upper().replace("SMAPE", "sMAPE") if i == 0 else ""
                tex.append(f"{lab} & {mlab} & {DLR[rate]} & " + " & ".join(cells) + " \\\\")
                md.append(f"| {NAMES[m]} | {metric} | {int(rate*100)}% | " + " | ".join(c.replace('$\\pm$', '±') for c in cells) + " |")
            tex.append("\\midrule")
    tex = tex[:-1]
    write("tab_variables", "\n".join(md) + "\n",
          "\\begin{tabular}{lllcccc}\n\\toprule\nModel & Metric & DLR & $P$ (kW) & $Q$ (kVAR) & $V$ (p.u.) & $\\theta$ ($^\\circ$) \\\\\n\\midrule\n"
          + "\n".join(tex) + "\n\\bottomrule\n\\end{tabular}\n")


def tabla_fases(runs, R):
    cols = [("phase_A.mae", "A"), ("phase_B.mae", "B"), ("phase_C.mae", "C"),
            ("meter_mono.mae", "Single"), ("meter_bi.mae", "Two-ph."), ("meter_tri.mae", "Three-ph.")]
    md = ["| Model | DLR | " + " | ".join(c for _, c in cols) + " |", "|" + "---|" * (len(cols) + 2)]
    tex = []
    for m in ("gnn", "pignn001", "pignn"):
        rs = grp(runs, m)
        if not rs:
            continue
        for i, rate in enumerate(RATES):
            cells = [fmt(*ms([val(r, k, rate=rate) for r in rs])[:2], 3) for k, _ in cols]
            lab = f"\\multirow{{3}}{{*}}{{{NAMES[m]}}}" if i == 0 else ""
            tex.append(f"{lab} & {DLR[rate]} & " + " & ".join(cells) + " \\\\")
            md.append(f"| {NAMES[m]} | {int(rate*100)}% | " + " | ".join(c.replace('$\\pm$', '±') for c in cells) + " |")
        tex.append("\\midrule")
    tex = tex[:-1]
    write("tab_fases", "\n".join(md) + "\n",
          "\\begin{tabular}{llcccccc}\n\\toprule\nModel & DLR & A & B & C & Single & Two-ph. & Three-ph. \\\\\n\\midrule\n"
          + "\n".join(tex) + "\n\\bottomrule\n\\end{tabular}\n")


def tabla_fisica(runs, R):
    """Tabla 5 (A4): residuos corregidos en el estado compuesto: media, mediana, p95, máx."""
    md = ["| Law | Model | DLR | mean | median | p95 | max | mean dev. from real |", "|---|---|---|---|---|---|---|---|"]
    tex = []
    for law, lname in (("ohm", "Ohm (branch)"), ("kcl", "KCL (node)")):
        scale = 1e4 if law == "ohm" else 1e2
        for m in ("real", "hist_mean", "gnn", "pignn001", "pignn"):
            src = "gnn" if m == "real" else m
            rs = grp(runs, src)
            if not rs:
                continue
            for i, rate in enumerate(RATES):
                if m == "real":
                    vals = [[val(r, f"{law}.real_mean", rate=rate) * scale for r in rs]]
                    cells = [fmt(np.mean(vals[0]), 0, 2, False), "--", "--", "--", "--"]
                else:
                    cells = []
                    for k in ("res_mean", "res_median", "res_p95", "res_max", "dev_mean"):
                        mu_, sd_, n = ms([val(r, f"{law}.{k}", rate=rate) * scale for r in rs])
                        R.setdefault("fisica", {}).setdefault(law, {}).setdefault(m, {}).setdefault(str(rate), {})[k] = [mu_ / scale, sd_ / scale]
                        cells.append(fmt(mu_, sd_, 2, sd=n > 1))
                lab = f"\\multirow{{3}}{{*}}{{{'Real state' if m == 'real' else NAMES[m]}}}" if i == 0 else ""
                llab = f"\\multirow{{15}}{{*}}{{\\rotatebox{{90}}{{{lname}}}}}" if (i == 0 and m == "real") else ""
                tex.append(f"{llab} & {lab} & {DLR[rate]} & " + " & ".join(cells) + " \\\\")
                md.append(f"| {lname} | {m} | {int(rate*100)}% | " + " | ".join(c.replace('$\\pm$', '±') for c in cells) + " |")
            tex.append("\\cmidrule(lr){2-8}")
        tex[-1] = "\\midrule"
    tex = tex[:-1]
    write("tab_fisica", "\n".join(md) + "\n",
          "\\begin{tabular}{lllccccc}\n\\toprule\n& Model & DLR & mean & median & p95 & max & dev. \\\\\n\\midrule\n"
          + "\n".join(tex) + "\n\\bottomrule\n\\end{tabular}\n")


def tabla_artefacto(runs, R):
    """Métricas físicas ORIGINALES: salida cruda (como en el manuscrito) vs estado compuesto."""
    from framework import datos as D
    from framework.metricas import original_physics
    data = D.load()
    mu, sg = data["mu"], data["sigma"]
    true = data["test"] * sg + mu
    ref = original_physics(true, data["incidence"], data["edge_index"], data["edge_attr"])
    md = ["| Source | Model | DLR | KCL raw | KCL composed | KVL raw | KVL composed |", "|---|---|---|---|---|---|---|"]
    tex = []
    R["artefacto"] = {"real": ref}
    for src, m in (("manuscript", "paper_gnn"), ("manuscript", "paper_pinn"), ("revision", "gnn"),
                   ("revision", "pignn001"), ("revision", "pignn")):
        for i, rate in enumerate(RATES):
            if src == "manuscript":
                p = np.load(ORIG / f"{m}_rate{int(rate*100)}" / "predictions_test.npz")["pred_norm"] * sg + mu
                mask = D.load_mask("random", rate, 42, "test")
                raw = original_physics(p, data["incidence"], data["edge_index"], data["edge_attr"])
                comp = original_physics(np.where(mask > 0, p, true), data["incidence"], data["edge_index"], data["edge_attr"])
                vals = [raw["kcl_mean"], comp["kcl_mean"], raw["kvl_mean"], comp["kvl_mean"]]
                lab_m = "GNN" if m == "paper_gnn" else "PIGNN (original $r_{ij}$)"
            else:
                rs = grp(runs, m)
                if not rs:
                    continue
                vals = [np.mean([val(r, k, rate=rate) for r in rs]) for k in
                        ("orig_raw.kcl_mean", "orig_comp.kcl_mean", "orig_raw.kvl_mean", "orig_comp.kvl_mean")]
                lab_m = NAMES[m] + (" corr. $r_{ij}$" if m.startswith("pignn") else "")
            R["artefacto"].setdefault(f"{src}:{m}", {})[str(rate)] = vals
            lab = f"\\multirow{{3}}{{*}}{{{lab_m}}}" if i == 0 else ""
            slab = f"\\multirow{{{6 if src == 'manuscript' else 9}}}{{*}}{{{src.capitalize()}}}" if (i == 0 and m in ("paper_gnn", "gnn")) else ""
            tex.append(f"{slab} & {lab} & {DLR[rate]} & " + " & ".join(f"{v:.2f}" for v in vals) + " \\\\")
            md.append(f"| {src} | {m} | {int(rate*100)}% | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
        if m in ("paper_pinn", "pignn"):
            tex.append("\\midrule")
    tex.append(f"\\multicolumn{{3}}{{l}}{{Real state (reference)}} & {ref['kcl_mean']:.2f} & {ref['kcl_mean']:.2f} & "
               f"{ref['kvl_mean']:.2f} & {ref['kvl_mean']:.2f} \\\\")
    write("tab_artefacto", "\n".join(md) + "\n",
          "\\begin{tabular}{lllcccc}\n\\toprule\n& Model & DLR & KCL raw & KCL comp. & KVL raw & KVL comp. \\\\\n\\midrule\n"
          + "\n".join(tex) + "\n\\bottomrule\n\\end{tabular}\n")


def tabla_costo(runs, R):
    bench = OUT / "benchmark_costo.json"
    b = json.load(open(bench)) if bench.exists() else {}
    md = ["| Model | Params | s/epoch | epochs (ES) | train time (min) | peak mem (GB) | inference (ms/snapshot) |", "|---|---|---|---|---|---|---|"]
    tex = []
    for m in ("mlp", "gnn", "pignn001", "pignn"):
        rs = grp(runs, m)
        if not rs:
            continue
        ep = ms([r["info"]["epochs_run"] for r in rs])
        bb = b.get("pignn" if m.startswith("pignn") else m, {})
        spe = bb.get("sec_per_epoch", float("nan"))
        tt = spe * ep[0] / 60 if not math.isnan(spe) else float("nan")
        cells = [f"{rs[0]['info']['n_params']:,}".replace(",", "\\,"), sig(spe, 3),
                 fmt(ep[0], ep[1], 1), sig(tt, 3), sig(bb.get("peak_mem_gb", float("nan")), 2),
                 sig(bb.get("infer_ms_per_snapshot", float("nan")), 3)]
        R.setdefault("costo", {})[m] = {"n_params": rs[0]["info"]["n_params"], "sec_per_epoch": spe,
                                        "epochs_mean": ep[0], "epochs_sd": ep[1], "train_min": tt,
                                        "peak_mem_gb": bb.get("peak_mem_gb"), "infer_ms": bb.get("infer_ms_per_snapshot"),
                                        "best_epoch": ms([r["info"]["best_epoch"] for r in rs])[:2]}
        tex.append(f"{NAMES[m]} & " + " & ".join(cells) + " \\\\")
        md.append(f"| {NAMES[m]} | " + " | ".join(c.replace('$\\pm$', '±').replace('\\,', ',') for c in cells) + " |")
    write("tab_costo", "\n".join(md) + "\n",
          "\\begin{tabular}{lcccccc}\n\\toprule\nModel & Params & s/epoch & Epochs & Train (min) & Peak mem. (GB) & Infer. (ms/snap.) \\\\\n\\midrule\n"
          + "\n".join(tex) + "\n\\bottomrule\n\\end{tabular}\n")


def tabla_agrupadas(runs, R):
    """A6: fallas agrupadas por concentrador vs aleatorias (promedio de 5 máscaras)."""
    md = ["| Model | DLR | random MAE | clustered MAE | ratio |", "|---|---|---|---|---|"]
    tex = []
    for m in ("hist_mean", "interp", "mlp", "gnn", "pignn001", "pignn"):
        rs = grp(runs, m)
        if not rs:
            continue
        for i, rate in enumerate(RATES):
            a = ms([val_maskavg(r, "global.mae", "random", rate) for r in rs])
            c = ms([val_maskavg(r, "global.mae", "cluster", rate) for r in rs])
            R.setdefault("agrupadas", {}).setdefault(m, {})[str(rate)] = [a[0], c[0]]
            lab = f"\\multirow{{3}}{{*}}{{{NAMES[m]}}}" if i == 0 else ""
            tex.append(f"{lab} & {DLR[rate]} & {fmt(a[0], a[1], 3, a[2] > 1)} & {fmt(c[0], c[1], 3, c[2] > 1)} & {c[0]/a[0]:.2f} \\\\")
            md.append(f"| {NAMES[m]} | {int(rate*100)}% | {a[0]:.4f} | {c[0]:.4f} | {c[0]/a[0]:.2f} |")
        tex.append("\\midrule")
    tex = tex[:-1]
    write("tab_agrupadas", "\n".join(md) + "\n",
          "\\begin{tabular}{llccc}\n\\toprule\nModel & DLR & Random & Clustered & Ratio \\\\\n\\midrule\n"
          + "\n".join(tex) + "\n\\bottomrule\n\\end{tabular}\n")


def barrido_alpha(runs, R):
    alphas = sorted({r["alpha"] for r in sel(runs, "pignn")} | {0.0})
    keys = [("theta_deg.mae", "MAE $\\theta$ ($^\\circ$)"), ("P_kW.mae", "MAE $P$ (kW)"),
            ("Q_kVAR.mae", "MAE $Q$ (kVAR)"), ("V_pu.mae", "MAE $V$ (p.u.)"),
            ("ohm.dev_mean", "Ohm dev. (p.u.)"), ("kcl.dev_mean", "KCL dev. (p.u.)"),
            ("global.mae", "MAE global"), ("global.smape", "sMAPE global")]
    table = {}
    for a in alphas:
        rs = [r for r in sel(runs, "gnn") if r["seed"] <= 3] if a == 0 else \
             [r for r in sel(runs, "pignn", a) if r["seed"] <= 3]
        if not rs:
            continue
        table[a] = {k: ms([val(r, k, rate=0.30) for r in rs]) for k, _ in keys}
    R["alpha"] = {str(a): {k: v[:2] for k, v in d.items()} for a, d in table.items()}
    md = ["| α | " + " | ".join(lbl for _, lbl in keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for a, d in table.items():
        md.append(f"| {a:g} | " + " | ".join(f"{d[k][0]:.4g} ± {d[k][1]:.2g}" for k, _ in keys) + " |")
    (TAB).mkdir(parents=True, exist_ok=True)
    (TAB / "tab_alpha.md").write_text("\n".join(md) + "\n")
    return table, keys


# --------------------------------------------------------------------------- #
def figuras(runs, table, keys, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "axes.edgecolor": "#8a8984"})
    C_GNN, C_PIGNN = "#2a78d6", "#eb6834"

    # Fig. 1 — curvas (media ± sd sobre 5 semillas); pérdida de DATOS en train y val
    import csv as _csv
    fig, axes = plt.subplots(1, 3, figsize=(5.8, 2.3), sharey=True)
    for ax, (m, col, title) in zip(axes, (("gnn", C_GNN, "GNN"), ("pignn001", "#1baf7a", "PIGNN ($\\alpha=0.01$)"),
                                          ("pignn", C_PIGNN, "PIGNN ($\\alpha=0.1$)"))):
        rs = grp(runs, m)
        for key, ls, lab in (("train_data", "-", "train (data term)"), ("val_loss", "--", "validation")):
            curves = []
            for r in rs:
                rows = list(_csv.DictReader(open(r["dir"] / "train_log.csv")))
                curves.append([float(x[key]) for x in rows])
            L = max(len(c) for c in curves)
            M = np.full((len(curves), L), np.nan)
            for i, c in enumerate(curves):
                M[i, :len(c)] = c
            mu_, sd_ = np.nanmean(M, 0), np.nanstd(M, 0)
            x = np.arange(1, L + 1)
            ax.plot(x, mu_, ls, color=col, lw=1.5, label=lab)
            ax.fill_between(x, mu_ - sd_, mu_ + sd_, color=col, alpha=0.18, lw=0)
        bests = [r["info"]["best_epoch"] for r in rs]
        ax.set_title(f"{title}\nbest epoch {np.mean(bests):.0f} $\\pm$ {np.std(bests, ddof=1):.0f}", fontsize=7.5, loc="left")
        ax.set_yscale("log"); ax.set_xlabel("epoch")
    axes[0].legend(frameon=False, fontsize=6.5)
    axes[0].set_ylabel("masked MSE (normalized)")
    fig.tight_layout(); fig.savefig(FIG / "fig_curvas.pdf"); fig.savefig(FIG / "fig_curvas.png", dpi=200); plt.close(fig)

    # Fig. alfa — 6 paneles frente a α (eje symlog; α=0 es la GNN)
    if len(table) > 2:
        sub = [k for k in keys if k[0] in ("theta_deg.mae", "P_kW.mae", "Q_kVAR.mae", "V_pu.mae",
                                           "ohm.dev_mean", "kcl.dev_mean")]
        fig, axes = plt.subplots(2, 3, figsize=(5.8, 3.5))
        al = np.array(sorted(table))
        for ax, (k, lbl) in zip(axes.ravel(), sub):
            m_ = np.array([table[a][k][0] for a in al]); s_ = np.array([table[a][k][1] for a in al])
            ax.errorbar(al, m_, yerr=s_, color=C_PIGNN, marker="o", ms=4, lw=1.5, capsize=2)
            ax.axhline(table[0.0][k][0], color=C_GNN, ls="--", lw=1, label="GNN ($\\alpha=0$)")
            ax.set_xscale("symlog", linthresh=0.01); ax.set_xlim(-0.002, 1.3)
            ax.set_title(lbl, fontsize=8, loc="left"); ax.set_xlabel("$\\alpha$")
        axes[0, 0].legend(frameon=False, fontsize=7, loc="center right")
        fig.tight_layout(); fig.savefig(FIG / "fig_alpha.pdf"); fig.savefig(FIG / "fig_alpha.png", dpi=200); plt.close(fig)

    # Fig. residuos — localización en el alimentador (desviación media respecto al real)
    loc = localizar(runs, R)
    if loc is not None:
        xy, edges, dev_g, dev_p, worst = loc
        fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.5))
        vmax = float(np.nanpercentile(np.array(list(dev_g.values()) + list(dev_p.values()), float), 98))
        for ax, dev, title in zip(axes, (dev_g, dev_p), ("GNN", "PIGNN ($\\alpha=0.01$)")):
            for (a, b) in edges:
                ax.plot([xy[a][0], xy[b][0]], [xy[a][1], xy[b][1]], color="#c9c8c2", lw=0.6, zorder=1)
            pts = [(xy[b][0], xy[b][1], v) for b, v in dev.items() if b in xy and not np.isnan(v)]
            sc = ax.scatter([p[0] for p in pts], [p[1] for p in pts], c=[p[2] for p in pts], s=10,
                            cmap="viridis", vmin=0, vmax=vmax, zorder=2)
            ax.set_title(title, fontsize=8, loc="left")
            ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal"); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        fig.subplots_adjust(left=0.01, right=0.86, wspace=0.05)
        cax = fig.add_axes([0.88, 0.18, 0.015, 0.64])
        cb = fig.colorbar(sc, cax=cax)
        cb.set_label("mean $|r - r_{\\mathrm{true}}|$ (p.u.)", fontsize=7)
        cb.ax.tick_params(labelsize=6)
        fig.savefig(FIG / "fig_residuos.pdf", bbox_inches="tight"); fig.savefig(FIG / "fig_residuos.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def localizar(runs, R):
    """A4: ramas con mayor desviación del residuo de Ohm y su ubicación topológica."""
    from framework.fisica import FisicaNP
    from framework import datos as D
    fis = FisicaNP(D.FISICA)
    out = {}
    for m in ("gnn", "pignn001", "pignn"):
        rs = grp(runs, m)
        arr = [r["extra"]["ohm_elem_r30"] for r in rs if "ohm_elem_r30" in r["extra"]]
        if not arr:
            return None
        out[m] = np.nanmean(np.stack(arr), 0)
    n_child = fis.child.sum(1)
    def desc(j):
        tags = []
        if n_child[j] == 0:
            tags.append("leaf")
        par = fis.parent[j]
        if par >= 0 and fis.kind[par] == "transformer":
            tags.append("downstream of regulator/transformer")
        if any(fis.kind[c] == "transformer" for c in np.where(fis.child[j] > 0)[0]):
            tags.append("upstream of regulator/transformer")
        return ", ".join(tags) or "internal"
    worst = {}
    for m, d in out.items():
        idx = [int(j) for j in np.argsort(-np.nan_to_num(d, nan=-1))[:10]]
        worst[m] = [{"node": j, "bus": str(fis.bus[j]), "phase": str(fis.phase[j]), "depth": int(fis.depth[j]),
                     "dev_pu": float(d[j]), "where": desc(j)} for j in idx]
    R["peores_ramas"] = worst
    # coordenadas y mapa por barra (máximo entre fases)
    xy = {}
    for line in open(HERE / "data" / "Buscoords.dss"):
        p = line.split()
        if len(p) >= 3:
            try:
                xy[p[0].lower()] = (float(p[1]), float(p[2]))
            except ValueError:
                pass
    topo = json.load(open(HERE / "data" / "topology_context.json"))["topology"]
    for b in [b["name"] for b in topo["buses"]]:
        if b.lower() not in xy:
            root = re.sub(r"(_open|[rs])$", "", b.lower())
            xy[b.lower()] = xy.get(root, xy.get("61", (0, 0)))
    edges = [(br["from_bus"].lower(), br["to_bus"].lower()) for br in topo["lines"] + topo["transformers"]]
    def per_bus(d):
        res = defaultdict(list)
        for j in range(len(d)):
            if not np.isnan(d[j]):
                res[str(fis.bus[j]).lower()].append(d[j])
        return {b: max(v) for b, v in res.items()}
    md = ["| Model | rank | bus.phase | depth | dev (p.u.) | location |", "|---|---|---|---|---|---|"]
    for m, lst in worst.items():
        for i, w in enumerate(lst):
            md.append(f"| {m} | {i+1} | {w['bus']}.{w['phase']} | {w['depth']} | {w['dev_pu']:.2e} | {w['where']} |")
    (TAB / "tab_peores_ramas.md").write_text("\n".join(md) + "\n")
    return xy, edges, per_bus(out["gnn"]), per_bus(out["pignn001"]), worst


def main():
    runs = load_runs()
    print(f"{len(runs)} corridas: " + ", ".join(sorted({r['name'] for r in runs})))
    R = {"n_runs": len(runs)}
    for f in (tabla_global, pruebas, tabla_variables, tabla_fases, tabla_fisica, tabla_artefacto,
              tabla_costo, tabla_agrupadas):
        try:
            f(runs, R)
        except Exception as e:                          # tolera resultados parciales
            print(f"  (omitida {f.__name__}: {type(e).__name__}: {e})")
    table, keys = barrido_alpha(runs, R)
    try:
        figuras(runs, table, keys, R)
    except Exception as e:
        print(f"  (figuras incompletas: {type(e).__name__}: {e})")
    json.dump(R, open(OUT / "resumen.json", "w"), indent=2, default=float)
    print(f"✓ análisis → {OUT}")


if __name__ == "__main__":
    main()
