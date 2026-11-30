# Bandas, tercera vuelta — 22-oct-2026

**H1: ADOPTADA por defecto (salida idéntica demostrada y medida). H2: diagnosticada, arreglo
OPT-IN. H3: sin cambio de defecto (ver razones).** La corrida se cortó por un reinicio de la
máquina y se reanudó; los bancos se repitieron completos salvo `sint_largas` (22 de 63 imágenes ya medidas se
conservaron, el resto se completó). Tiempos «con carga» (máquina con carga ajena): costo relativo
intercalado, no cifra publicable.

## H1. Compuerta previa sin cambio de salida

**Demostración en el código** (`bandas.acepta` y `bandas.cortes`; ambos reciben el mismo `n` de renglones desde
`_rejilla_slanet`): `acepta` devuelve `False` si `bandas.n_filas > 1.1 n`, y exige `bandas.n_filas - entera.n_filas >= ganancia`
cuando la entera tiene filas. Si `filas_leidas + ganancia > 1.1 n`, toda rejilla por bandas cumple una de las dos
negaciones: o pasa de `1.1 n` (rechazo por tope) o no llega a `filas_leidas + ganancia` (rechazo por ganancia). Por tanto
partir no puede terminar en aceptación. Caso borde: con `filas_leidas = 0` el camino de `acepta` es otro (`bool(bandas.n_filas)`),
por eso la compuerta exige `filas_leidas` verdadero. Es una implicación exacta, no empírica. Prueba:
`test_previa_es_implicacion_exacta_del_rechazo` (barrido de renglones, filas leídas y ganancias 0/1/5/9).

**Medida** (`benchmark/tablas_pagina/bandas3_previa.py`, mismo proceso, intercalando con/sin compuerta; `LEGERE_TABLAS_BANDAS_PREVIA=0` la apaga):

| Banco | Imágenes | HTML idéntico | Disparos sin/con | Evitados |
|---|---|---|---|---|
| sint_largas | 63 | 63/63 | 53 / 53 | 0 |
| sint | 107 | 107/107 | 37 / 37 | 0 |
| FinTabNet | 59 | 59/59 | 45 / 26 | 19 |
| PubTabNet | 59 | 59/59 | 35 / 21 | 14 |
| PubTabNet escaneo | 39 | 39/39 | 17 / 8 | 9 |
| **Total** | 327 (332 filas, algunas repetidas por la reanudación; se deduplicó) | **todas**; TEDS, dims y `dudosa` idénticos | **187 / 145** | **42 (22 %)** |

Pliegos reales (39 páginas donde la verificación anterior disparó bandas, con y sin compuerta): 39/39 con tablas idénticas
(dims, celdas, `dudosa`, longitud de texto); disparos 40 → 37 (3 evitados, de 40). Bancos con verdad: TEDS idéntico en las 327.

**Segundos ahorrados por disparo evitado** (bancos, 42 casos, con carga): **0.36 s (IC95 0.29 a 0.43)**. Por banco: FinTabNet
0.31, PubTabNet 0.40, escaneo 0.41. Menos que los +0.8 s estimados: ahí se contaba una tabla de ~100 filas con 7 bandas; en
estos bancos las tablas son medias. Por tabla en general (evitada o no) el ahorro es 0.07 a 0.13 s. En las 3 páginas reales
la diferencia de tiempo es ruido (-1.1 s, IC -6.7 a +1.7: páginas enteras con OCR, `n=3`). Veredicto: **defecto**
(`LEGERE_TABLAS_BANDAS_PREVIA=0` para apagar).

## H2. Dos tablas reales pasan a `dudosa` con las mismas dimensiones

Diagnóstico (`bandas3_real_diag.py`, solo conteos) en las 4 páginas reales donde las bandas se aceptan:

| Caso | Entera | Bandas | Líneas | Con bandas | Sin bandas |
|---|---|---|---|---|---|
| 1 | 24x7 dudosa | 30x5 | 22x4 | 22x4 dudosa (discrepancia) | 22x4 dudosa |
| 2 | **6x5** | 20x6 | **6x5** | 6x5 dudosa | 6x5 `ambos`, no dudosa |
| 3 | **3x16** | 22x19 | **3x16** | 3x16 dudosa | 3x16 `ambos`, no dudosa |
| 4 | 1x17 | 10x457 | 3x15 / 1x16 | 9x412 dudosa | 1x17 dudosa |

Los casos 2 y 3 son las «2 tablas». La rejilla final es la de líneas en ambos caminos (mismas dimensiones); lo que cambia
es la marca. La lectura entera de SLANet **coincidía con las líneas** (6x5 y 3x16), pero las bandas la reemplazaron por 20 y 22
filas (celdas de varios renglones de texto: los renglones no son filas), y el consenso vio a SLANet-bandas contra las líneas.
**La marca está justificada por lo que vio el consenso, pero el origen es un falso positivo de la aceptación de bandas**, no
del consenso: aquí la entera era la buena. En el caso 4 las bandas dieron 457 columnas (ruido) y la tabla sigue dudosa en ambos caminos.

**Arreglo (opt-in, `LEGERE_TABLAS_BANDAS_ARBITRO=1`):** si las bandas reemplazaron a la entera y las líneas coinciden (±1) con las
dimensiones de la ENTERA, el consenso lo toma como acuerdo (`ambos`, gana líneas). Se guarda `verificacion["bandas_entera"]`.
Resultado en los 4 casos reales: 2 y 3 vuelven a `ambos` sin dudosa (idéntico a bandas apagadas); 1 y 4 no cambian. En los
bancos con verdad no hay parejas con líneas (FinTabNet, PubTabNet, sintéticas) y no cambia nada. Sin verdad en reales no se puede
declarar mejora de contenido: queda opt-in. Pruebas: `test_arbitro_bandas_*` en `tests/test_consenso_tablas.py`.

## H3. Consenso con líneas por tabla

No se adopta cambio de defecto. Lo ya medido antes (`RESULTADOS-consenso-oct20.md`): la compuerta por celdas
de la rejilla de líneas (`LEGERE_TABLAS_CONSENSO_MIN=60`) YA alcanza el oráculo por tabla (+3.65, IC +0.74 a +7.84, OmniDocBench;
bancos recortados sin pérdida) y quedó opt-in porque en reales (65 pliegos) apaga el consenso en 185 de 191 parejas y no
hay verdad para decidir. Lo nuevo de esta vuelta es una señal por tabla ligada a las bandas (el árbitro de H2), que opera
justo en la elección «bandas+SLANet frente a líneas» cuando coinciden con la entera. Se cumple «sin pérdida en ningún banco»
(nada cambia en bancos con verdad) pero no «gana significativamente» (no hay verdad en las tablas reales afectadas: 2 de 39
páginas). Sin captura nueva del banco OmniDoc/TabRecSet no se re-puntuó una política adicional; el coste ≤1.10× tampoco se
midió (el árbitro no llama a ningún modelo: costo 0). Veredicto: **opt-in** (`ARBITRO=1` y `CONSENSO_MIN=60` siguen sin
defecto). Pendiente: una verdad de tablas reales ruleadas.

## Reproducir

```
# H1 (LEGERE_MODELOS, LEGERE_DESCARGAS; muestras de benchmark/verificacion/bandas-oct21/preparar_datos.py)   # no publicado
python -X utf8 benchmark/tablas_pagina/bandas3_previa.py <muestras> <banco> <salida.jsonl>
python -X utf8 benchmark/tablas_pagina/bandas3_real_previa.py benchmark/verificacion/bandas-oct21/crudos/real_pliegos.json <salida.json>
# H2 (LEGERE_CORPUS_REAL_B)
python -X utf8 benchmark/tablas_pagina/bandas3_real_diag.py benchmark/verificacion/bandas-oct21/crudos/real_pliegos.json <salida.json>
LEGERE_TABLAS_BANDAS_ARBITRO=1 python -X utf8 benchmark/tablas_pagina/bandas3_real_diag.py ... 
```
