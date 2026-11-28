"""PIGNN con el residuo de Ohm CORREGIDO (revisión SIMBig #86, hallazgos H1/H2/A7).

Misma red y misma pérdida de datos que la GNN (``PaperGNNImputer``, sin cambios).
Solo cambia el término físico respecto al manuscrito original:

  original : r_ij = Ṽ_i − Ṽ_j − Z_ij·conj(S_i/Ṽ_i) sobre las 550 aristas tipo 0
             (ambos sentidos), corriente NODAL, R/X por unidad de longitud, P en kW
             sin p.u., aplicado a la salida completa de la red (incluye nodos
             observados que la pérdida de datos no supervisa).
  corregido: r_j = (Ṽ_padre − Ṽ_j) − Σ_k Z_jk·I_k, una rama por nodo orientada desde
             la subestación, corriente de RAMA I = conj(F/Ṽ) con F el flujo aguas
             abajo, impedancia total en p.u., acoplamiento trifásico, Q de
             capacitores, y evaluado sobre el estado COMPUESTO (real donde hay
             medición, predicción donde falta).

  L = L_data + α · mean_{ramas afectadas} |r_j| / s,   s = |ΔṼ| medio en entrenamiento.
"""
from .paper_gnn import PaperGNNImputer


class PIGNNCorregida(PaperGNNImputer):
    def __init__(self, *args, physics_alpha=0.1, fisica=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.physics_alpha = float(physics_alpha)
        self.fisica = fisica                    # framework.fisica.FisicaTorch

    def physics_loss(self, out, target, mask, qcap):
        return self.fisica(out["pred_norm"], target, mask, qcap)

    def loss(self, out, target, mask, graph=None, qcap=None):
        d = self.data_loss(out, target, mask)
        if self.physics_alpha <= 0:
            return d
        return d + self.physics_alpha * self.physics_loss(out, target, mask, qcap)
