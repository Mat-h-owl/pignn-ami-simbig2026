# PIGNN para imputación de datos AMI en redes de distribución trifásicas

Código para imputar mediciones faltantes de medidores inteligentes (AMI) en el
alimentador IEEE 123 barras, modelado por fase (278 nodos-fase), con redes
neuronales de grafos (GNN) y su variante informada por la física (PIGNN).

## Estructura

| Archivo / carpeta | Función |
|---|---|
| `codigo/preparar_datos.py` | Construye los artefactos físicos (`data/fisica.npz`) y las máscaras de fallas a partir del conjunto de datos |
| `codigo/correr.py` | Entrena y evalúa los modelos (GNN, PIGNN, MLP) con varias semillas y valores de α |
| `codigo/baselines.py` | Líneas base sin entrenamiento: media histórica, última observación e interpolación temporal |
| `codigo/seleccion_alpha.py` | Elige el peso del término físico α con el conjunto de validación |
| `codigo/benchmark_costo.py` | Mide tiempo por época, memoria e inferencia |
| `codigo/analisis.py` | Tablas, pruebas estadísticas y figuras |
| `codigo/tablas_paper.py` | Tablas LaTeX compactas |
| `codigo/comparar_epocas.py` | Compara resultados entre topes de épocas |
| `codigo/re_evaluar.py` | Reevalúa checkpoints guardados con las métricas actuales |
| `codigo/run_all.sh`, `codigo/post_200ep.sh` | Ejecutan la cadena completa |
| `codigo/framework/` | Carga de datos, entrenamiento, física (leyes de Ohm y Kirchhoff) y métricas |
| `codigo/models/` | Modelos: GNN (NNConv), PIGNN y MLP sin grafo |
| `codigo/data/` | Datos de entrada: series por nodo-fase normalizadas, grafo, máscaras y física |

## Modelos

- **GNN**: paso de mensajes condicionado por arista (NNConv) con atributos eléctricos de línea.
- **PIGNN**: la misma GNN con un término de pérdida físico (ley de Ohm por rama) ponderado por α.
- **MLP**: modelo sin grafo, como referencia.

## Uso

Requiere Python con PyTorch, SciPy y matplotlib (probado con MPS en Apple Silicon).

```bash
cd codigo
python preparar_datos.py                     # si falta data/fisica.npz
python correr.py --max-epochs 200 --res resultados_200ep
python baselines.py
python seleccion_alpha.py
python analisis.py
```

Opciones de `correr.py`: `--smoke` (prueba rápida), `--only <modelo>`,
`--max-epochs N`, `--res <carpeta>` y `--part k/n` (reparte los trabajos entre procesos).
