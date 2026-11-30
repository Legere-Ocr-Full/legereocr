# Por qué Legere no escalaba con procesos

Medido el 3-nov-2026, servidor quieto (reposo 1.5-2.4 %), 12 CPU lógicas (0x555555), perfil `equilibrado` ORT, W procesos de
1 hilo (`--hilos 1`), 8 páginas por proceso, mediana de 3 rondas ABAB (2 en el micro). Herramientas no publicadas
(arnés sobre `correr_recursos.celda`, muestreo de hilos con psutil).

## Hipótesis (CPU/pág y s/pág de pared por proceso; throughput = 1/(páginas/s) del conjunto)

| Variante | W=1 CPU/pág | W=1 pared | W=8 CPU/pág | W=8 pared | W=8 throughput s/pág |
|---|---|---|---|---|---|
| base | 2.09 | 1.25 | 6.78 | 4.62 | 0.673 |
| OPENBLAS_NUM_THREADS=1 (H1) | 2.10 | 1.24 | 6.82 | 4.58 | 0.670 |
| sin spinning (H2) | 2.06 | 1.23 | 6.79 | 4.63 | 0.675 |
| cv2 a 1 hilo (H3) | 2.02 | 1.28 | 6.55 | 4.50 | 0.659 |
| las tres juntas | 2.05 | 1.29 | 6.60 | 4.56 | 0.668 |

H1-H3 refutadas: no cambian nada. numpy sí crea ~24 hilos de OpenBLAS al importar, pero duermen. H5 (SMT/producción) no:
la carga ajena en reposo es 2 % y las máscaras usan un hilo por núcleo físico.

## Causa: H4, lotes del reconocedor que no caben en caché

Todas las etapas se inflan a la vez con 8 procesos (det 4.7x, rec 3.4x, pre 2.7x), el tiempo extra es CPU de usuario (no
kernel, no esperas). Microprueba ORT pura, 1 hilo, 8 procesos fijados a 8 núcleos físicos distintos, rec latin, tiempo por
línea (W=8 / W=1): lote 1 = 1.5x, lote 2 = 1.7x, lote 4 = 3.5x, lote 8 = 5.2x. El rendimiento total del rec se satura en ~15
lotes/s sin importar W. El tope de píxeles por lote (`PX_LOTE_MAX = 3200`) estaba medido con 8 hilos de UN proceso.

## Arreglo

`legereocr/motores/reconocimiento.py`: el tope de píxeles del lote pasa a `min(3200, 400 × intra_op)` (con 8 hilos igual que
antes; con 1 hilo, una línea por lote). `LEGERE_REC_PX_LOTE` sigue mandando. Los lienzos por línea no cambian, solo cuántas
se calculan juntas: las 172 páginas del banco GT dan el texto idéntico (0 páginas distintas), por tanto el CER es idéntico.
Prueba: `tests/test_recorte.py::test_tope_px_lote_escala_con_los_hilos_de_la_sesion`. No toca el entorno global ni ORT.

## Curva W (s/pág de rendimiento, y CPU/pág por proceso), antes (tope 3200) / después

| W | antes s/pág | después s/pág | antes CPU/pág | después CPU/pág |
|---|---|---|---|---|
| 1 | 1.185 | 1.075 | 2.12 | 1.91 |
| 2 | 0.767 | 0.627 | 2.41 | 1.93 |
| 4 | 0.621 | 0.456 | 3.41 | 2.52 |
| 8 | 0.702 | 0.440 | 6.66 | 3.78 |
| 12 | 0.629 | 0.405 | 6.24 | 3.69 |

Escalado 1 a 8: de 1.7x a 2.4x. Por etapa a W=8 (ms, antes/después): det 1070/739, rec 2765/1240.

## Pool propio (`analizar_lote`, 64 páginas, 8 núcleos físicos), s/pág antes / después

workers 8 × intra 1: 0.671 / 0.439 (-35 %); 4 × 2: 0.564 / 0.506; 3 × 3 (defecto del servidor): 0.559 / 0.480 (-14 %).
