# Fórmulas en bloque dentro de página completa (OmniDocBench, 55 páginas) - 20-oct-2026

**Alcance:** descomposición con oráculos; layout V3 adoptado, con
lector, márgenes, umbral, partir filas y compuerta por confianza medidos; el cara a cara con Paddle, solo en
parte: Paddle se midió en 42 de 55 páginas (las 13 que faltan son las de más fórmulas); ver §3.

Todo con el evaluador oficial de OmniDocBench (copia propia, `quick_match`, solo Edit_dist, sin CDM), las 40
páginas con fórmula en bloque para la métrica de fórmula y las 55 para texto y orden. Menor es mejor. IC95 por
bootstrap pareado de páginas (10 000 remuestreos). Máquina cargada al 100 % de CPU por otros procesos: los
tiempos son «con carga», solo valen como razón.

## 1. Descomposición del error (fórmula ED sobre las 40 páginas)

| Qué se pone | Fórmula | Texto | Orden |
|---|---|---|---|
| Sin módulo de fórmulas | 0.853 | 0.178 | 0.301 |
| **Hoy:** layout S 0.5 + Pix2Text | 0.390 | 0.160 | 0.219 |
| Oráculo: cajas del GT + LaTeX del GT | **0.039** (piso del evaluador/emparejado) | - | - |
| Oráculo: cajas de S 0.5 + LaTeX del GT | 0.305 | - | - |
| Oráculo: cajas de V3 0.4 + LaTeX del GT | 0.194 | - | - |
| Cajas del GT + Pix2Text (error solo del lector) | 0.212 | 0.151 | 0.108 |
| Cajas del GT + FormulaNet plus-M (idem) | 0.148 | 0.151 | 0.105 |

Lectura: del 0.390 de hoy, **~0.09 es detección** (S frente a V3 con lector perfecto: 0.305 contra 0.194) y
**~0.17 es el lector** (Pix2Text con cajas perfectas 0.212 contra el piso 0.039). La cobertura de las 240
fórmulas del GT (una caja propia que contiene >= 50 % de su área): S 0.5 cubre 201 con 260 cajas (159 útiles);
V3 0.4 cubre 220 con 210 cajas (180 útiles); V3 0.15 cubre 232; V3 0.1, 234. Las 20 no cubiertas por V3 son
sobre todo 9 matrices de UNA página que la orientación giró 270 grados (V3 las ve como `table`), 5 fórmulas
con score bajo y varias partidas en dos cajas. Con FormulaNet, V3 (0.156) ya iguala a las cajas perfectas
(0.148): la detección queda resuelta y lo que falta es el lector y el emparejado (36 de 323 filas de GT quedan
sin predicción: matrices de la página girada y líneas de ecuaciones alineadas que el GT anota por separado).

## 2. Ideas probadas (cada fila contra la anterior que se indica; IC95 de B-A)

| # | Idea | Fórmula | Texto | Orden | IC95 fórmula (B-A) | Veredicto |
|---|---|---|---|---|---|---|
| a | Layout S 0.5 -> **V3 `display_formula` 0.4** (Pix2Text) | 0.390 -> **0.278** | 0.160 -> 0.153 | 0.219 -> **0.147** | -0.112 [-0.202, -0.037] | **Adoptado por defecto** (con compuerta, abajo) |
| b | Lector Pix2Text -> FormulaNet plus-M (cajas V3) | 0.278 -> **0.156** | 0.153 -> 0.152 | 0.147 -> 0.122 | -0.122 [-0.193, -0.055]; orden n.s. | **Opt-in** (`LEGERE_FORMULAS_MODELO=formulanet_m`): 10x tiempo, ~2.7 GB (docs previos) y exige exportar el modelo |
| b2 | Lector FormulaNet con layout S 0.5 | 0.279 | 0.159 | 0.176 | -0.112 vs Pix2Text+S | confirma que ambas mejoras suman |
| c | Compuerta por confianza: FormulaNet solo si Pix2Text < 0.99 (39 % de las fórmulas) | 0.182 | 0.152 | 0.120 | vs Pix2Text -0.096 [-0.160, -0.037]; vs todo FormulaNet +0.026 [-0.002, +0.060] n.s. | **Recomendado a evaluar** como modo `auto` del lector (no implementado; pide cargar ambos). Con < 0.97 (17 %): 0.209 |
| d | Margen del recorte 0 / 0.03 (hoy) / 0.08 / 0.15 | 0.279 / 0.278 / 0.274 / 0.327 | ~0.153 | 0.149 / 0.147 / 0.148 / 0.160 | 0.08: -0.004 [-0.014, +0.004] | **Refutado** (el margen no es palanca; 0.15 empeora) |
| e | Umbral V3 0.4 -> 0.15 | 0.278 -> 0.258 | 0.153 | 0.147 -> 0.153 | -0.020 [-0.049, 0.000] | No significativo; se queda 0.4 |
| f | Partir cada fila de `aligned`/`array` en su propia fórmula (el GT anota cada línea) | FormulaNet 0.156 -> 0.154; Pix2Text 0.278 -> 0.263 | 0.153 | **0.122 -> 0.175** | -0.002 n.s.; orden +0.052 [+0.027, +0.081] | **Refutado**: no gana y empeora el orden |

Costos (con carga, relativos): V3 2.4 s/página frente a 0.14 s de S; por eso el código usa S como compuerta
(si S no ve ninguna `formula` >= 0.1 no corre V3: detecta 39 de las 40 páginas con fórmula y activa V3 en 3 de
15 páginas sin ellas). La inferencia de V3 se comparte por página con el orden y el Markdown (si ya corrió, es
gratis). Lector, por fórmula: Pix2Text 1.1 s, FormulaNet plus-M 11.5 s.

## 3. Paddle (PP-StructureV3 con PP-FormulaNet_plus-L, mismo evaluador) - PARCIAL

Pipeline: todo en ONNX Runtime salvo la fórmula, que corre en Paddle (no hay ONNX oficial de FormulaNet). Bajo
8 GB: una página por proceso (`paddle_e2e.py --desde N --hasta N`), 2-4 hilos; pico por proceso 4.4 GB. La
corrida original murió con 7.99 GB porque acumulaba memoria entre páginas. **Medidas 42 de 55 páginas**: faltan
24 y 26-39 (exámenes con 40-80 fórmulas; una sola página llegó a tardar 8 494 s, otras 1 300-1 600 s, en un
máquina al 100 % de CPU: Paddle en CPU es del orden de 100 s por fórmula aquí). El comando es reanudable (salta
las páginas con Markdown escrito). Comparación sobre las páginas que Paddle sí terminó (26 con fórmula, 41 en
total; son las más fáciles, por eso sus ED bajan en las dos columnas):

| Sobre las mismas páginas | Fórmula | Texto | Orden |
|---|---|---|---|
| Paddle | 0.115 | **0.036** | 0.067 |
| Legere hoy (S + Pix2Text) | 0.385 | 0.145 | 0.156 |
| Legere V3 + Pix2Text | 0.232 | 0.140 | 0.076 |
| Legere V3 + FormulaNet plus-M | **0.123** | 0.140 | 0.076 |

Con V3 + FormulaNet plus-M, la diferencia con Paddle en fórmula es +0.007 [-0.087, +0.104]: **empate** (n = 26);
con Pix2Text, Paddle gana (+0.117 [+0.001, +0.232]). En texto Paddle gana por mucho (0.036 contra 0.14, +0.103
[+0.047, +0.171]) en estas páginas; no es del tema de fórmulas (OCR/ensamblado de texto de OmniDocBench) y se
anota aparte. **No es una fila completa:** con las 13 páginas pesadas la cifra de Paddle cambiaría.

## 4. Cambios de código

- `legereocr/formulas/__init__.py`: `layout=` / `LEGERE_FORMULAS_LAYOUT` (`auto` | `v3` | `s`); `auto` = S de
  compuerta + V3 (`display_formula` >= 0.4) si el modelo V3 está, si no S como antes. `extraer_formulas(clase=)`.
  `Legere` pasa su perfil para compartir la sesión V3. Tests nuevos en `tests/test_formulas.py`; suite rápida
  2162 passed, 15 skipped.
- `docs/CONFIGURACION.md`: la variable nueva.
- Herramientas: `descomponer.py` (etapas `ocr`, `detectar`, `leer`, `armar`, `evaluar`, `filas`, `mezclar`,
  `partir`, `comparar`; cachés por etapa) y `paddle_e2e.py`. Las rutas salen de variables de entorno sin valor
  por defecto: `LEGERE_OMNIDOC`, `LEGERE_FORM_TMP`, `LEGERE_MODELOS`, `LEGERE_OMNI_EVAL`, `LEGERE_PY_OMNI`,
  `LEGERE_FORMULA_PADDLE`, `PADDLE_PDX_CACHE_HOME`.

## 5. Sin hacer

- Terminar Paddle en las 13 páginas que faltan (con la máquina quieta y 8 hilos; ver comando abajo).
- Decidir el modo `auto` del lector (idea c): Pix2Text y, solo si su confianza < 0.99, FormulaNet.
- Las ecuaciones alineadas y la página girada a 270 grados (la orientación giró una página vertical de matrices)
  quedan como pérdida conocida: ~36 filas del GT sin predicción.
- No re-corridos GT 172 / XFUND / 13 casos / cell-F1: el módulo de fórmulas es opt-in y no toca el OCR; el
  Markdown solo cambia con `formulas=True`.

## 6. Reproducir

```
set LEGERE_OMNIDOC=<datos de OmniDocBench> LEGERE_FORM_TMP=<carpeta temporal> LEGERE_MODELOS=<modelos>
set LEGERE_OMNI_EVAL=<evaluador oficial> LEGERE_PY_OMNI=<python del evaluador>
benchmark\con_tope.py --gb 8 -- python -I -X utf8 benchmark\formulas\descomponer.py ocr
... descomponer.py detectar
... descomponer.py leer --cajas V30.4 --modelo pix2text --nombre V304_p2t     (o gt, S0.5, formulanet_m)
... descomponer.py armar --nombre V304_p2t --latex V304_p2t        (oraculo:V30.4 | oraculo:gt)
... descomponer.py evaluar V304_p2t --completo   (UN evaluador a la vez: comparten carpeta de resultados)
... descomponer.py comparar S05_p2t V304_p2t     (diferencia pareada con IC95)
Paddle (una página por proceso): paddle_e2e.py --etiqueta f1 --hilos 2 --desde N --hasta N
```
