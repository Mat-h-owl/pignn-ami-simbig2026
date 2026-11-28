"""fisica.py — Leyes de Ohm (KVL por rama) y de corrientes (KCL por nodo), CORREGIDAS.

Notación (p.u.: S_base = 1 MVA por fase, V_base = kV fase-neutro):
  Ṽ_k = V_k ∠ (θ_k + θ_nom,k)        fasor de voltaje (θ referido a la misma fase
                                       de la subestación; θ_nom = 0, −120°, +120°)
  S_k = (P_k + j(Q_k + Q_cap,k)) / S_base     potencia compleja consumida en k
  F_j = Σ_{k ∈ subárbol(j)} S_k                 flujo complejo de la rama padre(j)→j
  I_j = conj(F_j / Ṽ_j)                         corriente de RAMA (corrige H2)
  r_j = (Ṽ_padre(j) − Ṽ_j) − Σ_k Z_jk I_k        residuo de Ohm (k: fases de la misma línea)
  KCL_j = I_j − Σ_{c hijo de j} I_c^Y − conj(S_j/Ṽ_j),  con I^Y = Y·ΔṼ (corriente implicada
          por las caídas de voltaje; Y = Z⁻¹ por línea)

Validado contra el estado real del QSTS: error relativo 13 % (Ohm) y 19 % (KCL),
frente a 86 % con la corriente nodal del manuscrito original.
"""
from __future__ import annotations

import numpy as np
import torch


class FisicaNP:
    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        self.parent = d["parent"]; self.has_parent = self.parent >= 0
        self.par0 = np.where(self.has_parent, self.parent, 0)
        self.valid = d["valid"].astype(bool); self.kcl_valid = d["kcl_valid"].astype(bool)
        self.subtree = d["subtree"]; self.child = d["child"]
        self.Z = d["Z_re"] + 1j * d["Z_im"]; self.Y = d["Y_re"] + 1j * d["Y_im"]
        self.theta_nom = d["theta_nom"]; self.qcap_all = d["qcap"]
        self.kind, self.bus, self.phase = d["kind"], d["bus"], d["phase"]
        self.s_base = float(d["s_base_kva"])
        self.depth = d["depth"]
        self.qcap = None

    def split_qcap(self, n_train, n_val):
        q = self.qcap_all
        return q[:n_train], q[n_train:n_train + n_val], q[n_train + n_val:]

    # ------------------------------------------------------------------ #
    def phasor(self, st):
        return st[..., 2] * np.exp(1j * np.deg2rad(st[..., 3] + self.theta_nom))

    def ohm(self, st, qcap, acople=True, nodal=False):
        """st (…, N, 4) en unidades físicas → residuo complejo por rama y ΔṼ."""
        Vc = self.phasor(st)
        S = (st[..., 0] + 1j * (st[..., 1] + qcap)) / self.s_base
        if nodal:          # formulación del manuscrito original: corriente nodal del extremo emisor
            I = np.conj(S[..., self.par0] / Vc[..., self.par0])
        else:
            I = np.conj((S @ self.subtree.T) / Vc)
        dv = (Vc[..., self.par0] - Vc) * self.has_parent
        Z = self.Z if acople else np.diag(np.diag(self.Z))
        return (dv - I @ Z.T) * self.valid, dv * self.valid

    def kcl(self, st, qcap):
        Vc = self.phasor(st)
        S = (st[..., 0] + 1j * (st[..., 1] + qcap)) / self.s_base
        dv = (Vc[..., self.par0] - Vc) * self.has_parent
        Ibr = (dv @ self.Y.T) * self.valid
        bal = Ibr - Ibr @ self.child.T - np.conj(S / Vc)
        return bal * self.kcl_valid, Ibr

    # ------------------------------------------------------------------ #
    def affected_branch(self, miss):
        """Ramas cuyo residuo depende de alguna celda imputada. miss (…, N) bool."""
        m = miss.astype(float)
        down = m @ self.subtree.T
        par_m = m[..., self.par0] * self.has_parent
        return ((down + par_m) > 0) & self.valid

    def affected_node(self, miss):
        m = miss.astype(float)
        par_m = m[..., self.par0] * self.has_parent
        ch = m @ self.child.T
        return ((m + par_m + ch) > 0) & self.kcl_valid

    def consistency(self, pred, true, mask, qcap):
        """Métricas físicas sobre el estado COMPUESTO (real donde hay medición,
        predicción donde falta). Devuelve estadísticos de |r| y de |r − r_real|."""
        comp = np.where(mask > 0, pred, true)
        miss = mask[..., 0] > 0
        out = {}
        for law in ("ohm", "kcl"):
            if law == "ohm":
                rp, _ = self.ohm(comp, qcap); rt, _ = self.ohm(true, qcap)
                aff = self.affected_branch(miss)
            else:
                rp, _ = self.kcl(comp, qcap); rt, _ = self.kcl(true, qcap)
                aff = self.affected_node(miss)
            a, d = np.abs(rp)[aff], np.abs(rp - rt)[aff]
            out[law] = {"res_mean": float(a.mean()), "res_median": float(np.median(a)),
                        "res_p95": float(np.percentile(a, 95)), "res_max": float(a.max()),
                        "real_mean": float(np.abs(rt)[aff].mean()),
                        "dev_mean": float(d.mean()), "dev_median": float(np.median(d)),
                        "dev_p95": float(np.percentile(d, 95)), "dev_max": float(d.max())}
            # desviación media por rama/nodo (para localizar los peores elementos)
            dev_full = np.where(aff, np.abs(rp - rt), np.nan)
            with np.errstate(invalid="ignore"):
                out[law]["per_element"] = np.nanmean(dev_full.reshape(-1, dev_full.shape[-1]), axis=0)
        return out


class FisicaTorch(torch.nn.Module):
    """Término físico de entrenamiento: |r_Ohm| medio en ramas afectadas, estado compuesto."""

    def __init__(self, path, mu, sigma, s_scale):
        super().__init__()
        d = np.load(path, allow_pickle=True)
        par = d["parent"]
        self.register_buffer("par0", torch.as_tensor(np.where(par >= 0, par, 0), dtype=torch.long))
        self.register_buffer("has_par", torch.as_tensor((par >= 0).astype(np.float32)))
        self.register_buffer("valid", torch.as_tensor(d["valid"].astype(np.float32)))
        self.register_buffer("subT", torch.as_tensor(d["subtree"].T.astype(np.float32)))
        self.register_buffer("ZreT", torch.as_tensor(d["Z_re"].T.astype(np.float32)))
        self.register_buffer("ZimT", torch.as_tensor(d["Z_im"].T.astype(np.float32)))
        self.register_buffer("thn", torch.as_tensor(np.deg2rad(d["theta_nom"]).astype(np.float32)))
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sigma", torch.as_tensor(sigma, dtype=torch.float32))
        self.s_base = float(d["s_base_kva"]); self.s_scale = float(s_scale)

    def forward(self, pred_norm, target_norm, mask, qcap):
        comp = pred_norm * mask + target_norm * (1.0 - mask)
        st = comp * self.sigma + self.mu
        P, Q, V = st[..., 0], st[..., 1] + qcap, st[..., 2]
        th = torch.deg2rad(st[..., 3]) + self.thn
        a, b = V * torch.cos(th), V * torch.sin(th)                   # Re/Im de Ṽ
        Fp, Fq = (P / self.s_base) @ self.subT, (Q / self.s_base) @ self.subT
        V2 = (a * a + b * b).clamp_min(1e-6)
        # I = conj(F/Ṽ) = ((Fp·a + Fq·b) + j(Fp·b − Fq·a)) / |Ṽ|²
        Ire, Iim = (Fp * a + Fq * b) / V2, (Fp * b - Fq * a) / V2
        dre = (a.index_select(-1, self.par0) - a) * self.has_par
        dim = (b.index_select(-1, self.par0) - b) * self.has_par
        rre = dre - (Ire @ self.ZreT - Iim @ self.ZimT)
        rim = dim - (Ire @ self.ZimT + Iim @ self.ZreT)
        r = torch.sqrt(rre * rre + rim * rim + 1e-14) * self.valid
        miss = mask[..., 0]
        aff = (((miss @ self.subT) + miss.index_select(-1, self.par0) * self.has_par) > 0).float() * self.valid
        return (r * aff).sum() / aff.sum().clamp_min(1.0) / self.s_scale
