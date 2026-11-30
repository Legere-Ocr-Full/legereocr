# Tablas dentro de la página (OmniDocBench) — 20-oct-2026

**Cubre:** (1) descomposición: hecha. (2) compuerta de bandas: hecha, adoptada por
defecto. (3) otras ideas: probadas hermanas (opt-in), consenso apagado (lead) y SLANeXt (refutado); sin probar los
márgenes del recorte ni unir/partir detecciones. (4) vigilancia: cell-F1 sin cambio, páginas sin tablas intactas.

Banco: OmniDocBench inglés local, 58 tablas de verdad (ajuste 15, prueba 43), perfil `maximo` con el defecto actual
(V3 + estructura `auto`). TEDS del evaluador oficial sin plazos. Comparaciones pareadas por tabla, bootstrap de 4000
remuestras, ambas particiones juntas. Los tiempos se midieron con la máquina cargada (solo relativos).

## 1. Descomposición del error (base: bandas apagadas, 64.8 TEDS en las 58 tablas)

| Fuente | Puntos perdidos de 100 | Detalle |
|---|---|---|
| Detección | 10.8 | 4 no detectadas (6.7), 3 mal recortadas (4.0) |
| Estructura (tablas bien recortadas) | 15.3 | filas fundidas o truncadas, columnas |
| Contenido de celda | 9.2 | TEDS-estructura menos TEDS |

Oráculo de región (la caja de la verdad en lugar del detector, `oraculo_banco.py`): 69.9 (ajuste 67.6, prueba 70.7),
+5.2 sobre la base (IC95 +1.0 a +10.0). Todo el margen es de prueba (ajuste no gana nada). Dentro de la detección:

- Una página de periódico con 6 tablas en rejilla: 2 candidatas exactas (confianza 0.25 y 0.37, IoU 0.97-0.98) las
  descarta el triple filtro de provisionales; una tercera no la encuentra el layout.
- El consenso con las líneas reales encoge dos regiones bien detectadas (IoU 0.97 a 0.45 y 0.99 a 0.42).
- V3 frente a S ya está medido (38.1 a 63.8, `docs/COMPARATIVA-PADDLEOCR.md`); el umbral no es el problema: el banco
  guarda todo desde 0.2 y el recorte se pierde en la aceptación, no en la detección.

**Por qué mueve bandas.** SLANet-plus reduce el recorte a 488 px y su salida se corta cerca de 500 fichas
(celdas + 2 por fila): una tabla de 82 filas se lee como 8; una de 45 filas x 14 columnas se trunca en 33. Las
bandas por huecos entre renglones devuelven 82 y 47. Pierden cuando una banda no ve su encabezado y SLANet produce
menos columnas (41 filas de 11 columnas: 424 a 366 celdas, -11.7 pts) o cuando una celda de varias líneas se toma por
filas (8 filas verdaderas a 9).

## 2. Compuerta de bandas (elegida en ajuste, medida en prueba)

Rasgos probados como compuerta de ENTRADA (renglones, filas leídas, fichas gastadas, altura de fila a 488 px, forma
h/w): ninguno separa a la tabla que gana (28 filas x 18 columnas, +26.8) de la que pierde (41 x 11, -11.7): ambas
gastan ~500 fichas y leyeron 93 % de sus renglones. Lo que sí las separa es mirar el RESULTADO: celdas por fila.

Regla elegida (en ajuste la única tabla que pierde de verdad, -11.7, tiene densidad 0.82; la que gana, +5.1, 0.98):
partir si hay >= 22 renglones y SLANet leyó menos filas que renglones; aceptar las bandas solo si conservan >= 0.9 de
las celdas por fila de la lectura entera y no dan más de 1.1 x renglones filas. Bandas de 14 renglones.

| Variante (real, 58 tablas) | Ajuste | Prueba | vs base (IC95) |
|---|---|---|---|
| base (bandas apagadas) | 67.5 | 63.8 | |
| bandas sin compuerta | 66.9 | 67.8 | +2.77 (+0.17 a +6.32) |
| compuerta antigua (filas leídas < 0.5 x renglones) | 67.4 | 65.4 | +1.14 (-0.12 a +3.53) |
| + exigir salida truncada (>= 480 fichas) y razón 0.9 | 67.5 | 64.3 | +0.38 (0.00 a +1.13) |
| + exigir truncada, sin tope de razón | 66.7 | 64.9 | +0.64 (-0.40 a +2.05) |
| **densidad >= 0.9 (adoptada)** | **67.9** | **67.7** | **+3.01 (+0.44 a +6.51)** |
| densidad con banda adaptativa al presupuesto de fichas | 67.1 | 66.5 | +1.92 (-0.09 a +5.01) |

Sin la tabla cuya ganancia (+52) viene de un emparejamiento del evaluador con una tabla sin detectar: +2.15
(+0.12 a +5.19), n=57. Con la caja de la verdad (oráculo) la ganancia es +0.83 (-1.06 a +2.99), no significativa:
mandan otras tablas, y la densidad no frenaba la sobrepartición de una tabla de una columna (ahora la frena el tope de
filas) ni la de una tabla de 8 filas con celdas de varias líneas (-0.10). Costo: solo pagan bandas las tablas con >= 22
renglones y filas por leer (0.6 s/pág de tablas con carga, igual que la base).

**Veredicto: DEFECTO con compuerta** (`LEGERE_TABLAS_BANDAS=0` apaga; `_MIN`, `_RAZON` y `_DENSIDAD` en
`docs/CONFIGURACION.md`). La mejora es significativa, pero descansa en 4 tablas de 58: el IC es ancho y debe leerse así.

## 3. Otras ideas (pareado sobre la base con bandas por defecto de entonces, salvo SLANeXt)

| Idea | Resultado | Veredicto |
|---|---|---|
| `LEGERE_TABLAS_HERMANAS=1`: rescatar la candidata débil con la huella (ancho y franja) de una tabla aceptada | +1.55 (0.00 a +3.89); 2 tablas de una página; falsas tablas igual (1) | opt-in |
| Consenso con líneas apagado (`LEGERE_TABLAS_CONSENSO=0`) | ajuste 77.9 frente a 67.4, prueba 60.5 frente a 65.4; total -0.91 (-6.49 a +4.52) | refutado como cambio global; **lead** |
| Elegir por tabla entre consenso y SLANet (oráculo) | 69.5 frente a 65.9: techo +3.6 si se acertara la elección | pendiente: falta una señal |
| SLANeXt (`LEGERE_TABLAS_ESTRUCTURA=xl`) en todas | -8.03 (-12.67 a -3.46) | refutado en página completa |
| Estructura `auto` (defecto vigente) | 67.5 / 63.8 (antes de integrar la mejora 67.2 / 63.8) | sin cambio |
| Márgenes del recorte, unir/partir detecciones | no probado | pendiente |

El consenso es el lead más grande: apagarlo rescata 4 tablas de ajuste (+44 a +78 pts cada una: SLANet leyó bien la
estructura y las líneas la rompieron a 2-3 filas) y rompe 5 de prueba (periódicos y tablas rotuladas). Una señal para
elegir (p. ej. filas del consenso muy por debajo de los renglones de texto mientras SLANet los cubre) no se probó.

## 4. Sin pérdida

- `benchmark/tablas/medir.py` (cell-F1 sintético): global 0.9939 con y sin bandas (con borde simple 1.0, sin borde
  simple 0.989, fusionadas 0.991), idéntico: esas tablas tienen menos de 22 renglones.
- Páginas sin tabla de verdad: 1 falsa tabla en prueba y 1 en ajuste, igual que la base. Las bandas viven dentro de la
  extracción de una tabla ya detectada: una página sin tablas no pasa por ellas (prueba unitaria incluida).
- `pytest -m "not slow"`: 2168 passed, 15 skipped.

## Reproducir

```
# banco intermedio (una vez; OCR + regiones de V3 por página)
python benchmark/tablas_pagina/banco.py preparar --particion ajuste      # y prueba
# variante = variables LEGERE_* del entorno; luego puntuar
LEGERE_TABLAS_BANDAS=0 python benchmark/tablas_pagina/banco.py correr --etiqueta base --particion prueba
python benchmark/tablas_pagina/evaluar.py --etiqueta base --particion prueba
python benchmark/tablas_pagina/oraculo_banco.py --etiqueta o_base --particion prueba   # cajas de la verdad
python benchmark/tablas_pagina/analisis.py desc|comp|mover ...                          # descomposición y pareado
```

Variables de trabajo: `LEGERE_OMNI_BASE`, `LEGERE_TP_BANCO`, `LEGERE_TP_CACHE`, `LEGERE_TP_ENV`,
`LEGERE_OMNIEVAL_SRC`, `LEGERE_OMNIEVAL_PY`. Corridas pesadas bajo `benchmark/con_tope.py --gb 8`.
