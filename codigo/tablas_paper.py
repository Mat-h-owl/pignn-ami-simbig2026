#!/usr/bin/env python3
"""tablas_paper.py — Tablas LaTeX compactas para el manuscrito revisado (formato LNCS).

Escribe en ../overleaf_revisado/tables/*.tex y las figuras en ../overleaf_revisado/figures/.
Las tablas completas (todas las tasas, todas las estadísticas) quedan en
codigo/analisis/tablas/ y se citan como material reproducible.
"""
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analisis import load_runs, grp, val, val_maskavg, ms, RES, OUT   # noqa: E402

OVL = HERE.parent / os.environ.get("SIMBIG_OVL", "overleaf_revisado")
TAB, FIGD = OVL / "tables", OVL / "figures"
N = {"hist_mean": "Historical mean", "locf": "Last observation", "interp": "Temporal interp.",
     "mlp": "MLP (no graph)", "gnn": "GNN", "pignn001": "PIGNN$_{0.01}$",
     "pignn": "PIGNN$_{0.1}$"}


def pm(m, s, d=3):
    if s == 0 or np.isnan(s):
        return f"{m:.{d}f}"
    return f"{m:.{d}f}\\,$\\pm$\\,{s:.{d}f}"


def bold_col(rows, col, lower=True):
    vals = []
    for r in rows:
        try:
            vals.append(float(re.match(r"\s*([-+0-9.eE]+)", r[col]).group(1)))
        except (AttributeError, ValueError, IndexError):
            vals.append(np.inf if lower else -np.inf)
    i = int(np.argmin(vals) if lower else np.argmax(vals))
    rows[i][col] = f"\\textbf{{{rows[i][col]}}}"


def tab(name, spec, header, rows, mids=()):
    lines = ["\\begin{tabular}{" + spec + "}", "\\toprule", header + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        lines.append(" & ".join(r) + " \\\\")
        if i in mids:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


def main():
    runs = load_runs()
    R = {}
    order = ["hist_mean", "locf", "interp", "mlp", "gnn", "pignn001", "pignn"]

    # ---- Tabla: exactitud global ------------------------------------------------
    rows = []
    for m in order:
        rs = grp(runs, m)
        r = [N[m]]
        for rate in (0.1, 0.3, 0.5):
            r.append(pm(*ms([val(x, "global.mae", rate=rate) for x in rs])[:2]))
        r.append(pm(*ms([val(x, "global.rmse", rate=0.3) for x in rs])[:2]))
        r.append(pm(*ms([val(x, "global.smape", rate=0.3) for x in rs])[:2]))
        rows.append(r)
    for c in range(1, 6):
        bold_col(rows, c)
    tab("global", "lccccc", "Model & MAE 10\\% & MAE 30\\% & MAE 50\\% & RMSE 30\\% & sMAPE 30\\%", rows, mids=(2, 3))

    # ---- Tabla: pruebas estadísticas -------------------------------------------
    comps = [("pignn001", "gnn"), ("pignn", "gnn"), ("gnn", "mlp"), ("gnn", "hist_mean"), ("pignn001", "hist_mean")]
    rows = []
    for a, b in comps:
        A, B = grp(runs, a), grp(runs, b)
        r = [f"{N[a]} vs {N[b]}".replace("Historical mean", "hist. mean")]
        for rate in (0.1, 0.3, 0.5):
            key = f"snap_mae_r{int(rate*100)}"
            ga = np.mean([val(x, "global.mae", rate=rate) for x in A])
            gb = np.mean([val(x, "global.mae", rate=rate) for x in B])
            sa = np.mean([x["extra"][key] for x in A], 0)
            sb = (np.load(RES / f"baseline_{b}" / f"snap_r{int(rate*100)}.npz")["g"] if b == "hist_mean"
                  else np.mean([x["extra"][key] for x in B], 0))
            p = stats.wilcoxon(sa, sb).pvalue
            ps = "$<$10$^{-3}$" if p < 1e-3 else f"{p:.3f}"
            r.append(f"${100*(ga-gb)/gb:+.1f}\\%$ ({ps})")
            R.setdefault("tests", {}).setdefault(f"{a}_vs_{b}", {})[str(rate)] = {
                "delta_pct": 100 * (ga - gb) / gb, "wilcoxon_p": float(p),
                "frac_better": float(((sa - sb) < 0).mean())}
        rows.append(r)
    tab("pruebas", "lccc", "Comparison & DLR 10\\% & DLR 30\\% & DLR 50\\%", rows)

    # ---- Tabla: por variable (30 %) ---------------------------------------------
    rows = []
    var = [("P_kW", 3), ("Q_kVAR", 3), ("V_pu", 5), ("theta_deg", 3)]
    for metric in ("mae", "smape"):
        block = []
        for m in ("hist_mean", "gnn", "pignn001", "pignn"):
            rs = grp(runs, m)
            r = [N[m] if True else "", "MAE" if metric == "mae" else "sMAPE"]
            for v, d in var:
                dd = d if metric == "mae" else 3
                r.append(pm(*ms([val(x, f"{v}.{metric}", rate=0.3) for x in rs])[:2], dd))
            block.append(r)
        for c in range(2, 6):
            bold_col(block, c)
        rows += block
    tab("variables", "llcccc", "Model & Metric & $P$ (kW) & $Q$ (kVAR) & $V$ (p.u.) & $\\theta$ ($^\\circ$)", rows, mids=(3,))

    # ---- Tabla: fases y tipo de medidor (30 %), transpuesta -------------------
    cols = [("phase_A.mae", "Phase A"), ("phase_B.mae", "Phase B"), ("phase_C.mae", "Phase C"),
            ("meter_mono.mae", "Single-phase meter"), ("meter_bi.mae", "Two-phase meter"),
            ("meter_tri.mae", "Three-phase meter")]
    ms_ = ("gnn", "pignn001", "pignn")
    rows = []
    for k, lab in cols:
        cells = [pm(*ms([val(x, k, rate=0.3) for x in grp(runs, m)])[:2]) for m in ms_]
        rows.append([lab] + cells)
    for r in rows:
        vals = [float(c.split("\\")[0]) for c in r[1:]]
        i = 1 + int(np.argmin(vals)); r[i] = f"\\textbf{{{r[i]}}}"
    tab("fases", "lccc", "Group & " + " & ".join(N[m] for m in ms_), rows, mids=(2,))

    # ---- Tabla: consistencia física (30 %): bloques Ohm y KCL ------------------
    rows, gnn = [], grp(runs, "gnn")
    for law, sc, unit in (("ohm", 1e4, "Ohm"), ("kcl", 1e2, "KCL")):
        realv = np.mean([val(x, f"{law}.real_mean", rate=0.3) for x in gnn]) * sc
        block = [[f"\\multirow{{5}}{{*}}{{{unit}}}", "Real state", f"{realv:.2f}", "--", "--", "--"]]
        for m in ("hist_mean", "gnn", "pignn001", "pignn"):
            rs = grp(runs, m)
            r = ["", N[m]]
            for k in ("res_mean", "res_median", "res_p95", "res_max"):
                mu_, sd_, _ = ms([val(x, f"{law}.{k}", rate=0.3) * sc for x in rs])
                r.append(pm(mu_, sd_, 2 if k in ("res_mean", "res_median") else 1))
                R.setdefault("fisica30", {}).setdefault(m, {})[f"{law}.{k}"] = [mu_ / sc, sd_ / sc]
            block.append(r)
        for c in range(2, 6):
            bold_col(block[1:], c)
        rows += block
    tab("fisica", "llcccc", "Law & Model & mean & median & p95 & max", rows, mids=(4,))

    # ---- Tabla: artefacto de la métrica original (30 %) --------------------------
    a = json.load(open(OUT / "resumen.json"))["artefacto"]
    rows = []
    for key, lab in (("manuscript:paper_gnn", "GNN, submitted"), ("manuscript:paper_pinn", "PIGNN, submitted"),
                     ("revision:gnn", "GNN, revised"), ("revision:pignn001", "PIGNN$_{0.01}$, revised")):
        v = a[key]["0.3"]
        rows.append([lab] + [f"{x:.2f}" for x in v])
    ref = a["real"]
    rows.append(["Real state", f"{ref['kcl_mean']:.2f}", f"{ref['kcl_mean']:.2f}", f"{ref['kvl_mean']:.2f}", f"{ref['kvl_mean']:.2f}"])
    tab("artefacto", "lcccc", "& \\multicolumn{2}{c}{KCL} & \\multicolumn{2}{c}{KVL} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nModel & raw & reconstr. & raw & reconstr.", rows, mids=(3,))

    # ---- Tabla: costo computacional -------------------------------------------
    b = json.load(open(OUT / "benchmark_costo.json"))
    rows = []
    for m in ("mlp", "gnn", "pignn001", "pignn"):
        rs = grp(runs, m)
        bb = b["pignn" if m.startswith("pignn") else m]
        ep = ms([x["info"]["epochs_run"] for x in rs])
        rows.append([N[m], f"{rs[0]['info']['n_params']:,}".replace(",", "\\,"), f"{bb['sec_per_epoch']:.1f}",
                     pm(ep[0], ep[1], 0), f"{bb['sec_per_epoch'] * ep[0] / 60:.0f}",
                     f"{bb['peak_mem_gb']:.2f}", f"{bb['infer_ms_per_snapshot']:.2f}"])
        R.setdefault("costo", {})[m] = {"s_epoch": bb["sec_per_epoch"], "epochs": ep[:2],
                                        "train_min": bb["sec_per_epoch"] * ep[0] / 60}
    tab("costo", "lrcccccc".replace("lrcccccc", "lrccccc"),
        "Model & Params. & s/epoch & Epochs & Train (min) & Mem. (GB) & Infer. (ms)", rows)

    # ---- Tabla: fallas agrupadas (A6) ------------------------------------------
    rows = []
    for m in ("hist_mean", "interp", "gnn", "pignn001", "pignn"):
        rs = grp(runs, m)
        r = [N[m]]
        for rate in (0.1, 0.3, 0.5):
            ra = np.mean([val_maskavg(x, "global.mae", "random", rate) for x in rs])
            cl = np.mean([val_maskavg(x, "global.mae", "cluster", rate) for x in rs])
            r.append(f"{cl:.3f} ($\\times${cl/ra:.2f})")
            R.setdefault("cluster", {}).setdefault(m, {})[str(rate)] = [ra, cl]
        rows.append(r)
    for c in (1, 2, 3):
        bold_col(rows, c)
    tab("agrupadas", "lccc", "Model & DLR 10\\% & DLR 30\\% & DLR 50\\%", rows)

    # ---- figuras ---------------------------------------------------------------
    FIGD.mkdir(parents=True, exist_ok=True)
    for f in ("fig_curvas.pdf", "fig_alpha.pdf", "fig_residuos.pdf"):
        if (OUT / "figuras" / f).exists():
            shutil.copy(OUT / "figuras" / f, FIGD / f)
    json.dump(R, open(OUT / "resumen_paper.json", "w"), indent=2, default=float)
    print(f"✓ tablas → {TAB} · figuras → {FIGD}")


if __name__ == "__main__":
    main()
