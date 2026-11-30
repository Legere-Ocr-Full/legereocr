# Compuerta del consenso SLANet + líneas — 20-oct-2026

**Cubre: descomposición, señales con compuerta elegida en ajuste y medida en prueba, sin pérdida.
Veredicto: OPT-IN `LEGERE_TABLAS_CONSENSO_MIN=60`; el defecto no cambia.** No medido: una verdad para documentos reales ruleados
(sin ella no se puede adoptar por defecto) y probar «página nativa» como excepción de la compuerta.

Todo se midió con las salidas de los modelos CACHEADAS una vez (SLANet, líneas, OCR) y re-puntuadas
sin volver a correrlos (`consenso_captura*.py` y `consenso_replay.py`): 5 minutos de captura en vez de una corrida por variante.

## 1. Ingeniería inversa de Paddle v2

`paddlex/.../table_recognition/pipeline_v2.py`: Paddle NO elige entre dos motores. La estructura (filas, columnas, spans) sale
SIEMPRE de SLANeXt; el RT-DETR de celdas solo pone las cajas, y se ajusta a la cuenta de SLANeXt (`cells_det_results_reprocessing`:
si hay más cajas que celdas HTML se quedan las de mayor puntaje; si hay menos se completan con cajas del OCR). Es decir, equivale
a «consenso apagado, con geometría de las líneas». Legere hace lo contrario cuando las dimensiones coinciden (±1): gana la rejilla
de las líneas, también su estructura. La compuerta que sigue decide cuándo vale esa apuesta.

## 2. Descomposición: dónde gana cada camino

OmniDocBench inglés local (58 tablas de verdad; ajuste 15, prueba 43), base = defecto vigente con bandas. El consenso solo toca
**11 de las 58 tablas** (las que tienen pareja SLANet-líneas); en 8 cambia el resultado:

| Tabla (pareja) | SLANet | líneas | con consenso | sin consenso |
|---|---|---|---|---|
| periódico (ajuste) | 9x7 | 3x4 | 0.14 | 0.91 |
| formulario alto (ajuste) | 35x14 | 2x12 | 0.01 | 0.47 |
| tabla científica (ajuste) | 9x12 | 2x2 | 0.02 | 0.46 |
| tabla grande (ajuste) | 36x14 | 35x13 | 0.99 | 0.87 |
| tabla de documento (prueba) | 33x4 | 34x3 | 0.96 | 0.76 |
| periódico, 2 tablas (prueba) | 18x10 | 9x9 | 1.00 / 1.00 | 0.45 / 0.32 |
| tabla grande (prueba) | 46x13 | 47x13 | 0.99 | 0.77 |
| tabla rotulada (prueba) | 4x4 | 5x4 | 0.50 | 0.93 |

Regla visible: el consenso gana cuando la rejilla de líneas es DENSA (>= 71 celdas físicas) y pierde cuando es chica (4 a 18
celdas). En TabRecSet (fotos, 90 tablas; el consenso actúa en 16) pierde en 13 de 16 y la rejilla de líneas siempre tiene < 55
celdas (5 a 53); en FinTabNet, PubTabNet y el escaneo simulado las líneas nunca forman pareja (0 de 270). Sintético (cell-F1, 12
tablas, 6 con pareja de 12 a 55 celdas): sin diferencia salvo una (54 celdas, +0.028 con consenso).

## 3. Señales sin la verdad (pareja SLANet-líneas; 27 parejas con diferencia posible: 11 OmniDocBench + 16 TabRecSet)

Ganancia = lo que se evita perder al apagar el consenso donde la señal dice «no», sumando la diferencia de TEDS por tabla
(sobre «consenso siempre»; OmniDocBench / bancos):

| Señal | OmniDoc | Bancos | Total |
|---|---|---|---|
| **celdas de la rejilla de líneas >= 50** | +1.68 | +3.37 | **+5.05** (con >= 53: +5.23) |
| renglones de texto >= 12 | +1.21 | +3.37 | +4.58 |
| acuerdo y celdas >= 20 | +0.45 | +3.29 | +3.74 |
| dimensiones idénticas | -0.09 | +3.16 | +3.06 |
| palabras fuera de toda celda de SLANet >= 0.3 | +0.88 | +1.95 | +2.83 |
| fondo no blanco apaga (el `auto` anterior) | 0 | +2.62 | +2.62 |
| acuerdo de dimensiones (±1) | +0.02 | +1.78 | +1.80 |
| calidad de SLANet < 0.5 | 0 | +1.42 | +1.42 |
| SLANet marcada dudosa | 0 | +1.16 | +1.16 |
| calidad de las líneas >= 0.9 | -1.00 | +2.00 | +1.00 |
| aritmética de totales | sin relaciones en ninguna pareja: no discrimina | | |

Otras señales probadas y sin poder: texto que cruza bordes (fracción de palabras repartidas entre dos celdas de cada rejilla),
celdas vacías, regularidad de la rejilla, confianza de SLANet y razón de filas líneas/SLANet: todas separan 1 o 2 parejas, nunca
las dos poblaciones. La búsqueda de pares de umbrales (OR) no mejora a la sola cuenta de celdas (best = cuenta >= 53 más
cualquier cosa que no cambie nada). Con 27 parejas no hay datos para un árbol: el tamaño gana porque explica LAS DOS causas a la
vez (en fotos las líneas chuecas reparten mal pocas celdas; en tablas grandes SLANet se trunca hacia 500 fichas y las líneas, con
cientos de celdas, rinden más).

## 4. Compuerta elegida y medida

Elegida mirando solo ajuste/desarrollo (OmniDocBench ajuste + TabRecSet desarrollo): cualquier umbral entre 19 y 450 celdas
separa sus pérdidas de su única ganancia. Medida en prueba, la meseta es 20 a 70 celdas (a 80 se pierde la tabla de 71 celdas, a
90 también las dos de 81). Se recomienda **60** (entre la pérdida de 52 celdas de TabRecSet y la ganancia de 71 de
OmniDocBench). Código: `consenso_min_celdas()` en `legereocr/tablas/consenso.py`; solo afecta a las parejas donde ambos motores
son «opinión» (calidad >= 0.2); el rescate `solo_lineas` no cambia.

**OmniDocBench (TEDS del evaluador oficial, 58 tablas, pareado, 4000 remuestras; replay exacto con el código):**

| Variante | Ajuste | Prueba | Todas | vs consenso siempre (IC95) |
|---|---|---|---|---|
| consenso siempre (defecto) | 67.9 | 67.7 | 67.8 | |
| consenso nunca | 78.3 | 62.8 | 66.8 | -0.93 (-6.51 a +4.51) |
| **`CONSENSO_MIN=60`** | **79.1** | **68.7** | **71.4** | **+3.65 (+0.74 a +7.84), significativo** |
| oráculo por tabla (max de las dos) | 79.1 | 68.7 | 71.4 | +3.6 |

La compuerta alcanza el oráculo. Mejoran 4 tablas (+77.7, +46.8, +44.0, +43.2) y ninguna empeora; el IC es ancho y descansa en
esas 4. Contra «nunca»: +4.58 (+1.14 a +8.91).

**Bancos recortados** (TEDS, `LEGERE_TABLAS_ESTRUCTURA=auto`, 30 desarrollo + 60 prueba por banco): con 60 la compuerta apaga el
consenso en todas las parejas de los bancos (todas tienen < 60 celdas), así que = «nunca»: TabRecSet prueba **+0.057 (+0.018 a
+0.100)**, desarrollo +0.005, 90 tablas +0.039 (+0.014 a +0.070); FinTabNet, PubTabNet y escaneo: 0 (sin parejas). Las 360
tablas: +0.010 (+0.003 a +0.018). Ningún banco pierde.

**Cell-F1 sintético:** idéntico (las parejas de menos de 54 celdas dan 1.000 con y sin consenso; la de 54 conserva el consenso).

## 5. Por qué NO es defecto: documentos reales

Conteos (sin verdad, sin contenido), 65 pliegos x 8 páginas (520 páginas, perfil auto): 191 parejas (131 `ambos`, 42
`discrepancia`, 18 SLANet solo) y 72 candidatas solo-líneas (intactas). Con `MIN=60` se apagan **185 de 191 (97 %)**: la salida
cambia mucho (TEDS entre la versión con y sin consenso: media 0.77; 88 con < 0.8; 77 con dimensiones distintas) y las tablas
`dudosa` pasan de 52 a 130. En las 17 páginas escaneadas del corpus: 30 de 32 parejas, TEDS medio 0.67, dudosas 10 a 24. La
aritmética de totales no se puede usar de juez (0 relaciones). La documentación previa (comparativa C.1, piloto de agosto) dice
que en ruleados reales el consenso gana, pero lo midió en dudosas y rescates, no contra una verdad; contradecirlo sin verdad no
es posible, y el tamaño de la rejilla de líneas mezcla «foto torcida» con «tabla chica bien ruleada».

**Veredicto: opt-in.** `LEGERE_TABLAS_CONSENSO_MIN=60` (0 = sin compuerta, defecto) en `docs/CONFIGURACION.md`. Recomendable
para entrada de imágenes (fotos, escaneos, periódicos y tablas dentro de página de datasets). Para adoptarlo por defecto hace
falta una verdad en ruleados reales chicos (p. ej. 30 tablas de formularios escaneados anotadas a mano) o una excepción que deje
fuera el caso real, p. ej. «página nativa» (texto vectorial: la rejilla de líneas sale del dibujo exacto; el 65 % de las parejas
de pliegos). No se probó: `origen_texto` no llega a `ExtractorTablas.extraer` y la fracción de confianza 1.0 no sirve (el OCR
calibrado también la satura, 0.4 a 0.8 de las palabras).

## 6. Reproducir

```
# captura una vez (bajo benchmark/con_tope.py --gb 8; banco de benchmark/tablas_pagina/banco.py preparar)
python benchmark/tablas_pagina/consenso_captura.py --particion ajuste            # y prueba (LEGERE_TP_CAP, LEGERE_TP_BANCO)
python benchmark/tablas/externos/consenso_captura_bancos.py                      # LEGERE_MUESTRAS, LEGERE_TP_CAP2
python benchmark/tablas/consenso_captura_real.py [--lista l.json]                # LEGERE_DIR_PLIEGOS, LEGERE_TP_CAP3   # no publicado
# re-puntuar (sin modelos)
LEGERE_TABLAS_CONSENSO_MIN=60 python benchmark/tablas_pagina/consenso_replay.py --politica on --etiqueta min60 --particion prueba
python benchmark/tablas_pagina/evaluar.py --etiqueta min60 --particion prueba
python benchmark/tablas_pagina/analisis.py comp on min60 off
python benchmark/tablas_pagina/consenso_senales.py on off rasgos.json            # rasgos por tabla de verdad
python benchmark/tablas/externos/consenso_rasgos_bancos.py bancos.json           # bancos recortados
python benchmark/tablas/consenso_f1.py f1.json                                   # cell-F1 sintético (LEGERE_F1_DATOS)
python benchmark/tablas/consenso_politicas_real.py --umbral 60                   # conteos en reales (solo lectura)   # no publicado
```

Costo: ninguno (la compuerta es una comparación; no corre nada nuevo). `pytest -m "not slow"` en el copia de trabajo: 2213 passed, 16 skipped.
