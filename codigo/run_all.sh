#!/bin/bash
# Revisión SIMBig #86: corrida completa y reanudable.
set -euo pipefail
cd "$(dirname "$0")"
PY="../../modulo_02_stgnn_a_v1/.venv/bin/python -W ignore"

[ -f data/fisica.npz ] || $PY preparar_datos.py
caffeinate -i $PY correr.py              # A1, A2-MLP, A3 (incluye α=0.01 con 5 semillas)
$PY baselines.py                         # A2 sin entrenamiento
$PY seleccion_alpha.py                   # α con validación
$PY benchmark_costo.py                   # A5 (ejecutar con la máquina libre)
$PY analisis.py
$PY tablas_paper.py
echo "✓ listo: ver analisis/ y ../overleaf_revisado/"
