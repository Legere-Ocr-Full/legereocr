# Costo de las tablas con layout V3 y del beam (21-oct-2026)

**Alcance: lo medible con la máquina cargada. No medido (requiere la máquina quieta): GT 172 y 13 casos A/B de la cirugía de V3 (tablas ya idénticas en 129 páginas), CER de las variantes de ancho/poda.**
Todos los tiempos son «con carga» (CPU al 90 % por otros procesos): valen
las razones. ORT 1.26 (`.venv`) y 1.31 (`<venv-ort131>`); se decide con 1.31.

## 1. E0 de las tablas: dónde se va el +0.9 s

Reparto por etapa (`benchmark/velocidad/e0_tablas.py`, 15 páginas de OmniDocBench prueba, perfil `equilibrado`, con carga; media
por página, el calentamiento excluido):

| | ORT 1.26 | ORT 1.31 |
|---|---|---|
| páginas CON tabla (9): total | 19.7 s | 15.8 s |
| ... red V3 | 2.76 s | 2.48 s |
| ... región por tabla (SLANet + cruce + rec de celdas) | 1.66 s | 2.54 s |
| ... consenso con líneas reales | 0.27 s | 0.24 s |
| ... resto (det/rec/post de la página) | 15.3 s | 10.8 s |
| páginas SIN tabla (6): total | 6.6 s | 4.7 s |
| ... red V3 | 2.85 s | 2.17 s |

La red V3 es lo que cuesta en las páginas SIN tabla (43-46 % de la página), así que el +0.9 s es V3. ORT 1.31 no cambia V3
(perfil: 1553 ms de kernels con 1.26, 1635 con 1.31): sus fusiones ayudan a los rec, no a este RT-DETR.

Perfil por operador de V3 (`perfil_v3.py`, entrada 800x800, 8 hilos, 1.31, original): Conv 30 %, **Where 19 %**, Add 10 %, Cast 8 %,
Concat 5 %, Expand 3 %. Tres nodos `Where` suman 20 % (Where.1 y Where.2: 9 % cada uno). Son tensores `[1,300,200,200]` (12 M de
elementos, 48 MB) del posproceso que Paddle exportó DENTRO del grafo: el 38 % del tiempo de kernels (1.31) son nodos con salida
de esa forma (Where, Cast, Add, Expand, Mul, Greater...), y su resultado es la salida 0 solo a través de cinco reducciones.

## 2. Tablas H1: cirugía del grafo de V3 (adoptada por defecto)

El bloque: `mascara = logits > 0` `[1,300,200,200]`; después, cinco reducciones de `rejilla * mascara` (ReduceMax), `Where(mascara,
rejilla, 1e8)` (ReduceMin) y `ReduceMax(mascara)`. La rejilla es un inicializador 200x200 constante por filas (x) o por columnas
(y). Como solo varía en un eje, las cinco reducciones salen de «qué columnas (filas) tienen algún logit positivo»:
`ReduceMax(logits, eje) > 0` y vectores de 200. Es **exacto** (mismos valores float; sin cambiar un solo número). Además se descarta
la salida 2 (las máscaras, que nadie lee) y su cono de nodos (`grafo.mascara_a_cajas`, `LEGERE_GRAFO_V3=0` lo apaga, `VERSION_GRAFO`
3 -> 4). El pase solo actúa si el cono tiene exactamente esa forma; si no, deja el modelo intacto.

| prueba | resultado |
|---|---|
| filas usadas (score >= 0.05) de V3, 60 páginas OmniDocBench, ORT 1.26 | 58/60 iguales (clase y orden exactos, geometría <= 0.5 px); las 2 distintas son empates exactos de score |
| ídem, ORT 1.31 | 59/60 iguales |
| referencia ORT SIN optimizar (60 págs.) | discordancias con la referencia: original optimizado **2**, con cirugía **0** (1.26) / **1** (1.31) |
| tablas extremo a extremo (`verif_v3_tablas.py`), 129 págs. de OmniDocBench prueba, 45 tablas, ORT 1.31 | **0 páginas con tablas distintas** (región, rejilla, celdas, texto, `dudosa`): TEDS idéntico por construcción |
| cell-F1 (`benchmark/tablas/medir.py`, 12 tablas sintéticas), 1.31 | salida idéntica con y sin cirugía |
| tiempo de la red V3 (`verif_v3.py`, 60 págs., intercalado A/B) | mediana 1.146 -> 0.589 s (0.51x) en 1.26; 1.137 -> 0.597 s (**0.52x**) en 1.31; mínimos 0.50x / 0.52x |
| tiempo de `ExtractorTablas.extraer` (129 págs., con carga) | 0.90x (la red es una parte; SLANet y consenso no cambian) |

Las discordancias del original contra sí mismo son empates de score (dos detecciones con el mismo score cambian de fila u orden por
ruido de float al fusionar): no es una pérdida de la cirugía. Veredicto: **adoptar por defecto** (0 pérdidas, 0.52x de V3 con 1.31;
el +0.9 s/pág del documento pasaría a ~+0.45 s (extrapolado de la razón; la cifra con la máquina quieta la toma el equipo)).

Lo que queda de V3 tras la cirugía (1.31): Conv 47 % (backbone), Add 8 %, Concat 7 %, MatMul 12 %, GridSample 4 %; el perfil es plano
(el nodo más caro es 3 %). Nada más sale de un reordenamiento de nuestro grafo sin tocar los kernels.

## 3. Tablas H2: V3 solo donde el layout barato ve tabla o hay rejilla (refutada)

Banco: 246 páginas (OmniDocBench 191, tablas sintéticas 12, GT limpia 43); V3 ve tabla (score >= 0.2) en 75 páginas, 145 regiones
(`h2_recolectar.py` + `h2_analizar.py`). S (`layout_s`, 480 px) cuesta ~0.1 s con carga y los rasgos de rejilla 48 ms.

Compuertas con pérdida 0 de páginas con tabla:

| compuerta | páginas donde corre V3 | tablas perdidas | ahorro por página (s, con carga, V3 = 2.28) |
|---|---|---|---|
| S ve tabla >= 0.05 o rejilla (>= 2 líneas horizontales largas) | 87.8 % | 0/145 | +0.13 (menos que S + rasgos) |
| S >= 0.1 o rejilla (2,0) | 84.6 % | 0/145 | +0.21 |
| S >= 0.2 o rejilla (2,0) | 78.9 % | 0/145 | +0.34 |
| geometría del OCR (filas con >= 2 huecos anchos, 191 págs. omni) o nh >= 2 | 81-87 % | 0/38 | — |

Con S >= 0.2 solo se pierde 1/75 (S >= 0.15: 3/75; S >= 0.3: 17/75; S >= 0.5: 28/75). V3 ve tablas que S no ve (28 de 75 páginas con
S >= 0.5 no). Las compuertas sin pérdida saltan el 12-21 % de las páginas; el ahorro es V3 x 0.2 menos el costo de S y de los rasgos:
con V3 a la mitad (cirugía) queda en ~0.03 s por página (extrapolado), dentro del ruido. **Refutada**: no paga. Conviene solo si V3 vuelve a ser
caro (sin la cirugía) y aun así a costa de una probabilidad de perder tablas.

## 4. Tablas H3: V3 a menor resolución (no factible con este ONNX)

El grafo exige `image` de 800x800 (dimensión fija) y lleva constantes de ese tamaño (13125 tokens = 100²+50²+25², rejillas 200x200
de máscara, anclas). 704/640/576/512 fallan al cargar la entrada. Habría que re-exportar el modelo con otra forma y comprobar el
TEDS; no se intenta aquí (el RT-DETR se entrenó a 800).

## 5. Beam

Medido con ORT 1.31, equilibrado, `es-legal`, 40 imágenes GT (con carga).

**E0.** `dudosas` (default con LM) decodifica 21 de 1902 líneas (1.1 %) y cuesta 0.54 s de 215 s: ya es la H1. El +14 % del
brief pertenece al opt-in `LEGERE_BEAM=texto` (toda línea sin cifras: 1403 líneas, 74 %), que midió 18.8 s de 215 s (8.7 %). En
`texto` el 98.7 % de las decodificaciones no cambia nada (703 cambios en 13455 líneas de GT + 240 páginas sintéticas).
cProfile: ~13 ms/línea; `decode_beams` ~10 ms, de ellos `_decode_logits` 5.3 y **`HotwordScorer.build_scorer` 3.5 ms por
llamada** (reconstruye regex y trie de las palabras del dominio en CADA línea).

**H1 (aplicada, por defecto): memoizar el `HotwordScorer`** (`_cachear_scorer_hotwords`, `LEGERE_BEAM_CACHE_HW=0` la apaga).
Salida idéntica (sha256 de los textos de 1186 líneas igual con y sin caché; test en `tests/test_decodificacion.py`).
Tiempo de decodificación alternado en el mismo proceso, 3 pares (s, 1186 líneas, con carga): sin 7.7/6.0/6.2, con 4.7/3.8/5.0
(-40/-36/-19 %, promedio -32 %). Beneficia a todo modo con hotwords.

**H2 (parámetros), re-decodificando 1186 líneas capturadas (`beam_params.py`), líneas cuyo texto difiere de ancho 24 / token_min -5:**

| ancho / token_min | líneas distintas | tiempo vs ref |
|---|---|---|
| 16 / -5 | 17 (1.4 %) | ruido |
| 12 / -5 | 24 (2.0 %) | ~ -0 a -15 % |
| 8 / -5 | 33 (2.8 %) | ~ -15 % |
| 4 / -5 | 68 (5.7 %) | ~ -14 % |
| 24 / -4 | 58 (4.9 %) | ~ -5 % |
| 24 / -3 | 87 (7.3 %) | ~ -26 % |

Cada variante cambia entre 1.4 y 7 % de las líneas por un ahorro de menos del 0.5 % del tiempo de página en `texto`: no es
gratis y su efecto en CER no se midió. **Veredicto: no adoptada; el default (24, -5) se queda** (ya salió de -9 en FASE0).

**Prefiltro de `texto`** (idea: saltar líneas con todas sus palabras en el LM y buen minchar), sobre los rasgos de 13455 líneas
(`beam_lineas.py`): `n_oov==0 y minchar>=0.7` salta 4038 líneas (30 %) y pierde 20 de 703 cambios (2.8 %); con `>=0.9` salta
2694 (20 %) y pierde 6. El signo de esos cambios (mejora/empeora) no se midió, así que queda como **propuesta, no
implementada**; el ahorro total sería ~3 % del tiempo de página en `texto`.

**Veredicto del beam:** caché del scorer adoptada (idéntica, -32 % del beam); `dudosas` ya era barato; `texto` sigue opt-in
y tras la caché cuesta ~6 % de la página (con carga).
