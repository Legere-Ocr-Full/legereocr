# Resultados (18-oct-2026, evaluador oficial OmniDocBench 1.6.0, sin fórmulas/CDM)

Texto y orden: Edit_dist (menor es mejor). TEDS: mayor es mejor. Sin medir tiempos (había otra corrida en curso).

| Conjunto | Motor | Texto | Orden | TEDS | TEDS-estr. |
|---|---|---|---|---|---|
| ajuste (62) | Legere antes | 0.318 | 0.341 | 62.2 | 67.7 |
| ajuste (62) | Legere después | 0.172 | 0.254 | 62.2 | 67.7 |
| ajuste (62) | PP-StructureV3 (ORT) | 0.078 | 0.247 | 69.0 | 82.9 |
| prueba (129) | Legere antes | 0.247 | 0.277 | 38.1 | 43.0 |
| prueba (129) | Legere después | 0.157 | 0.240 | 38.1 | 43.0 |
| prueba (129) | PP-StructureV3 (ORT) | 0.091 | 0.236 | 47.7 | 58.2 |

Ablación en ajuste (texto/orden): párrafos 0.205/0.283; tabla-prosa sola 0.296/0.315; párrafos+prosa 0.172/0.255;
sin márgenes (cabeceras/pies) 0.320/0.343 solo, y peor combinado (0.213 vs 0.205): NO adoptado; folios sueltos: neutro;
huecos de párrafo 0.35/0.55/0.80: 0.171/0.172/0.173 (se deja 0.55); sin pares etiqueta:valor 0.168 (-0.004, no adoptado:
son la función de formularios); rótulos de figura/tabla como párrafo propio: neutro (retirado); títulos por nivel: neutro en
texto, orden -0.001.

Lectura: el orden de lectura queda a la par de Paddle; el texto sigue lejos y no es de Markdown sino de OCR (texto pequeño y denso,
p. ej. avisos de periódico; páginas con chino; página girada). TEDS: Paddle gana en tablas.

## Brecha de texto (18-oct-2026; `brecha.py`, `paddle_lineas.py`, oráculos en `variantes.py`)

Premisa anterior («la brecha es de OCR») REFUTADA: el texto leído es igual o mejor que el de Paddle; lo que se pierde es el ensamblado en bloques.

**Descomposición, prueba (129 págs, 126 con texto; brecha 0.1565 − 0.0909 = 0.0656).** Aporte a la brecha por clase de bloque GT:

| Clase | Legere | Paddle | Brecha | Fracción |
|---|---|---|---|---|
| texto latino sin fórmula | 0.0882 | 0.0581 | +0.0301 | 46 % |
| bloques con fórmula en línea (`$`) | 0.0542 | 0.0240 | +0.0302 | 46 % |
| chino | 0.0070 | 0.0014 | +0.0057 | 9 % |
| texto vertical | 0.0023 | 0.0014 | +0.0009 | 1 % |
| página girada o con deskew | 0.0048 | 0.0060 | −0.0013 | −2 % |

Por tipo de error (suma de clases, mismas unidades): caracteres que SOBRAN en el bloque emparejado +0.0478 (73 %), que FALTAN +0.0186 (28 %), sustituidos −0.0038 (−6 %: Legere reconoce mejor). Concentración: 22 de 126 páginas dan 0.0649; en 34 páginas Legere gana (−0.0319).

**Prueba de que no es lectura:**
- Oráculo de segmentación (recall de 4-gramas de cada bloque GT dentro del texto de la página, 125 págs sin CJK): error Legere 0.0675, Paddle 0.0710 (−0.0035).
- Palabras de las líneas OCR fuera del vocabulario del GT de la página, en regiones de texto: Legere 2 991, Paddle 5 769; caracteres de línea en regiones de texto 373 639 vs 365 229 (sin exceso de lectura; fuera de toda región: 923 vs 72).
- Páginas con peor brecha: longitud de la salida ≈ la del GT (ops de edición: 1 inserción) pero el texto cae en otro párrafo (columnas, tablas grandes con poco texto, 1 106 car. emparejados con un bloque GT de 83).
- Oráculo en ajuste: un párrafo por región de texto del GT con las líneas de Legere dentro: texto 0.172 → **0.089** (Paddle 0.078): el 88 % de la brecha de ajuste (0.094) es ensamblado; queda 0.011 (12 %) de lectura/otros.
- Quitar con el GT las líneas de figura / fórmula / tabla: 0.186 / 0.171 / 0.173 / 0.202 (todas): no es texto de regiones sin texto. Quitar tablas dudosas (texto duplicado): 0.1717, sin cambio.

**Aislamiento de lectura (ajuste, texto):** base `rec_latin` 0.172; `rec_zh_server` (charset completo) 0.188 y `rec_v6_medium` 0.176 (ninguno mejora; TEDS de v6_medium 67.1 vs 62.2). Detector y render no se aislaron aparte: el oráculo de segmentación y el de bloques GT ya muestran que la lectura no es el cuello. Resolución: Paddle recorta a «min 736» y Legere va a ~150 DPI de detección: la misma escala en estas páginas; sin experimento aparte.

**Variante realista (`bloques_l`: un párrafo por región de PP-DocLayout_plus-L, texto de regiones imagen/fórmula/tabla fuera, líneas sin región fuera):** ajuste 0.172 → **0.123**; prueba (una vez) 0.157 → **0.124** (Paddle 0.091): cierra 50 % de la brecha. Orden 0.276 (peor que 0.240; sin ordenar las regiones). Margen fuera (cabeceras/pies): 0.123, sin diferencia. No es defecto todavía: falta integrarla en `markdown.py` junto con tablas, campos y títulos (el arnés la mide solo en texto).

## Markdown por regiones de PP-DocLayoutV3 (18-oct-2026; `salidas/md_regiones.py`, variantes `reg_*` en `variantes.py`, caché `LEGERE_MD_CACHE=_v3`)

`analizar(tablas=True)` deja `pagina.regiones` (la misma pasada de V3 que ya corrieron tablas y orden: sin inferencia extra) y el Markdown arma un bloque por región de texto; el tipo de lista/formulario lo da la geometría. Tablas con V3, así que la columna TEDS es la del arnés actual.

| Conjunto | Variante | Texto | Orden | TEDS |
|---|---|---|---|---|
| ajuste (62) | geometría (control con V3) | 0.1675 | 0.2625 | 67.2 |
| ajuste | regiones, orden de las líneas, figura y fórmula fuera | 0.0897 | 0.2427 | 67.2 |
| ajuste | + texto de fórmula conservado | 0.0830 | 0.2156 | 67.2 |
| ajuste | + figura conservada (**defecto**, orden `auto`) | 0.0830 | 0.2114 | 67.2 |
| ajuste | orden de V3 siempre | 0.0841 | 0.1688 | 67.2 |
| ajuste | oráculo (párrafo por región de la verdad) / Paddle | 0.0889 / 0.078 | 0.178 / 0.247 | 69.0 Paddle |
| **prueba (129)** | geometría (control) | 0.1465 | 0.2393 | 63.8 |
| **prueba** | regiones (**defecto**) | **0.0746** | **0.1899** | 63.8 |
| prueba | Paddle (PP-StructureV3) | 0.0909 | 0.2360 | 47.7 |

Ablación en ajuste (texto/orden; todo con figura y fórmula fuera salvo lo dicho): líneas huérfanas fuera 0.1016/0.2348 (peor; se conservan), texto de tabla fuera 0.0902, márgenes fuera 0.0899, partir líneas que cruzan regiones 0.0896 (neutro; apagado por defecto), figura conservada 0.0901 (neutro; se conserva para no perder texto). Orden `auto` = el de V3 solo si `orden_red.hay_columnas` lo confirma (misma política que el OCR). El orden de V3 siempre gana en OmniDocBench pero en formularios dañó el OCR (`post/orden_red.py`), por eso `auto`. En 51 págs reales (muestra local, solo conteos): 49 con regiones, 9 de 15 678 palabras menos y 53 nuevas respecto de la geometría. Texto con la verdad por debajo del oráculo: el 0.089 era un techo de ensamblado, queda en 0.083 porque conservar el texto de fórmula acierta más que quitarlo.
