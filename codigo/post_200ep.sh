#!/bin/bash
# Tras las corridas con tope de 200 épocas: selección de α, análisis, tablas y figuras.
set -euo pipefail
cd "$(dirname "$0")"
PY=../../modulo_02_stgnn_a_v1/.venv/bin/python
export SIMBIG_RES=resultados_200ep SIMBIG_OUT=analisis_200ep SIMBIG_OVL=overleaf_revisado_200ep
$PY -W ignore seleccion_alpha.py
$PY -W ignore analisis.py
$PY -W ignore tablas_paper.py
$PY -W ignore comparar_epocas.py > /dev/null
echo PIPELINE_OK
