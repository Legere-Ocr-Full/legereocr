# Lectura de sellos: tres vías (18-oct-2026)

Corpus sintético `benchmark/sellos/corpus/` (`sintetico_sellos.py --por-celda 10`, semilla 7): 40 páginas, 49 sellos
(circulares, ovalados y rectangulares; tinta azul, roja, violeta y negra; algunos girados; texto en arco arriba y abajo,
centro con fecha o número, rectangulares con líneas rectas; encima de renglones de texto y de una firma; 150 y 300 dpi;
limpios y degradados con desenfoque, ruido y JPEG 45). Contrato `202600000926`. Todo inventado.

Métrica: CER de bolsa de palabras (orden libre; los sellos no hallados cuentan 1.0 en «CER total»), recall (caja con IoU
>= 0.3), radicado y fecha leídos exactos (sobre los sellos que los llevan), segundos por sello (CPU compartida con
otros procesos: orden de magnitud). RAM = pico del proceso bajo `con_tope.py`.

| vía | recall | CER (hallados) | CER total | radicado | fecha | s/sello | pico RAM |
|---|---|---|---|---|---|---|---|
| (a) clásica: localizar por tinta + polares + det/rec propios | 0.98 | **0.284** | **0.293** | 17/34 | 25/39 | 1.8 | 0.85 GB |
| (b) seal_det ONNX propio + rectificador de Paddle + rec propio (sobre nuestras cajas) | 0.98* | 0.851 | 0.853 | 2/34 | 5/39 | 2.0 + 0.4 rectificado | 1.1 GB, +113 MB de modelo |
| (c') sub-pipeline de sellos de Paddle (seal_det + rectificador + rec v5 server) sobre nuestras cajas | 0.98* | 0.813 | 0.816 | 5/34 | 9/39 | 1.3 | 1.2 GB |
| (c) pipeline de sellos de Paddle completo (layout plus-L marca los sellos) | 0.08 | 0.795 | 0.983 | 0/34 | 1/39 | 0.4 (por página) | 1.1 GB |

\* el recall de (b) y (c') es el de nuestro localizador: no localizan solos. En (c) el layout PP-DocLayout_plus-L etiqueta
como `text` o `image` casi todos los sellos sintéticos (4 de 49 como `seal`).

(a) por grupo: limpio 0.150, degradado 0.434; 150 dpi 0.233, 300 dpi 0.333 (más texto pequeño de arco en las mismas
fracciones); circular 0.298, ovalado 0.445, rectangular 0.096; tinta de color 0.21-0.42, negra 0.466; girados 0.224.
Falsos positivos: 0 por página en las 40 páginas (y en pruebas de página sin sello a 150 y 300 dpi).

## Por qué gana la clásica

PP-OCRv4_server_seal_det se entrenó con sellos redondos chinos: sobre texto latino de arco o recto agrupa líneas enteras
en pocos polígonos de 76-84 puntos, el rectificador falla («calibration loss … Using get_rotate_crop_image») y el
reconocedor lee basura (incluso en los rectangulares de texto recto: CER 0.91). Lo que nos hace mejores no es el modelo
sino tres decisiones geométricas: (1) la tinta de color se aísla (el texto negro de la página y sus renglones desaparecen
antes de leer), (2) el anillo se desenrolla EXACTO por polares a la altura media de la corona y se parte en trozos por
huecos de tinta, y (3) cada trozo se lee en los dos sentidos (el arco inferior queda boca abajo en la tira) y gana la
lectura más confiable (confianza^4, sin restos de 1-2 letras). Con la tinta aislada, (c') baja de 0.813 a 0.773: el
aislado ayuda poco a Paddle porque su problema es el detector.

**Adoptada: (a).** (b) y (c) no ganan en nada, así que NO hay registro ni sha256 que preparar para el ONNX convertido
(no se publica).

## Límites medidos

- Sello de tinta NEGRA sobre texto negro: el texto de la página se cuela (CER 0.47, recall 0.89).
- Texto de arco muy pequeño (< 12 px de alto, 150 dpi degradado) y firmas que cruzan el sello (borran letras).
- Rectángulos con texto curvo y sellos de forma libre (estrella, escudo): no se localizan.

## Corpus real (`corpus real A`, solo lectura; solo conteos, primeras 12 páginas por archivo)

33 archivos (2 con error de lectura ajeno a esta función), 128 páginas: 8 páginas con sello, 25 sellos localizados
(11 circulares, 5 ovalados, 9 rectangulares), 16 con texto leído (confianza >= 0.6 y >= 4 caracteres), 0 con fecha.
No hay verdad en el corpus real: la precisión de las 25 localizaciones NO está verificada (riesgo: marcos de color y
logos rectangulares). 469 s en total, pico 2.0 GB (incluye el OCR de las páginas).

## Reproducir

```
.venv\Scripts\python.exe -I benchmark\sellos\sintetico_sellos.py --por-celda 10
.venv\Scripts\python.exe -I benchmark\sellos\medir.py correr --via a ; ... aislar ; ... puntuar a b c2 c2i c
python -I benchmark/con_tope.py --gb 8 -- <venv-paddle>/Scripts/python.exe -X utf8 benchmark/sellos/paddle_sellos.py c2 --seal-det DIR_ONNX
```

## Mejora oct-2026 (logos, parciales, negro-azulada)

Alcance: 4 piezas (filtro de logos, parciales, negro-azulada, validación por lectura); el rectangular con texto cruzado no se tocó más (ya mejoró en una pieza anterior).

**Qué cambió** (`legereocr/sellos.py`, todo opt-in como antes):
1. **Rasgos contra logos.** Cada candidato se mide en un recorte normalizado: `relleno` (fracción de tinta en el 82 % interior) y `trazos` (trozos sueltos = letras). Un sello es tinta fina con letras: se descarta `relleno > 0.60` (logo o bloque sólido). Con `trazos < 4` es «dudoso» (aro sin letras en tinta: sello desvaído o aro de logo): `localizar_sellos(dudosos=True)` lo devuelve y solo vale si la lectura trae >= 10 caracteres y texto de arco >= 5. El tono único no sirvió (la máscara de croma ya es de un tono). Posición (membrete) no se usó: no separó en el banco.
2. **Parciales.** Elipse ajustada solo con los puntos del contorno que no están sobre el borde, anillo exigido en la parte visible (>= 45 % de la elipse), casco = elipse (IoU 0.80). En rectangulares, el borde de la página no cuenta como marco. Si un aro interior queda dentro de otro candidato 1.4 veces mayor, gana el mayor.
3. **Negro-azulada.** Segunda máscara por tono (azul − max(rojo, verde) >= 7 sobre píxel más oscuro que el papel); se anula si cubre > 3 % de la página (tinte del papel).
4. **Rectangulares:** cada lado visible debe tener >= 50 % de tinta (un bloque de texto no tiene marco).
5. **Validación por lectura** (`sellos_de_pagina`, lo que usa `anotar_pagina`): color con letras claras se acepta sin leer (pedir texto legible costaba 12 puntos de recall en sellos desvaídos); tinta oscura debe traer >= 4 caracteres (fotos, barras y tablas dan aros oscuros); los dudosos, lo de arriba.

**Bancos** (`generar_sellos_v3.py`, nuevo: sellos completos/parciales/girados/con firma en azul, rojo, violeta, verde y negro-azulado, más páginas SIN sello con membretes, escudos, anillos con icono o siglas, banners, marcas de agua y enlaces): ajuste semillas 70000+ (120 sellos, 48 páginas sin sello); **confirmación semillas 60000+ (120 sellos, 56 sin sello), medida UNA vez al final, con el código ya congelado**. También el banco de la verificación (48 + 30) y el corpus de 49 sellos. Medidor `medir_localizacion.py` (IC95 por bootstrap pareado sobre páginas/sellos). Función completa (localizar + leer + validar), «antes» = la versión anterior a este cambio.

| banco | recall antes → después (Δ, IC95) | páginas sin sello con falso, antes → después | falsos/pág (Δ, IC95) | CER por sello* (Δ, IC95) |
|---|---|---|---|---|
| ajuste (70000+) | 0.717 → 0.908 (+0.192 [+0.125, +0.267]) | 32/48 → 7/48 | 0.833 → 0.146 (−0.688 [−0.875, −0.500]) | 0.651 → 0.591 (−0.060 [−0.093, −0.028]) |
| verificación (33000+) | 0.646 → 0.833 (+0.188 [+0.042, +0.333]) | 4/30 → 0/30 | 0.133 → 0.000 (−0.133 [−0.267, −0.033]) | 0.692 → 0.676 (−0.016 [−0.065, +0.032], n. s.) |
| **confirmación (60000+)** | **0.675 → 0.892 (+0.217 [+0.142, +0.292])** | **37/56 → 16/56** | **0.821 → 0.304 (−0.518 [−0.696, −0.339])** | 0.669 → 0.627 (−0.042 [−0.075, −0.011]) |
| corpus de 49 sellos | 0.980 → 0.980 (idéntico) | (sin páginas vacías) | — | 0.296 → 0.296 (idéntico) |

\* CER de bolsa de palabras por sello, lo no hallado cuenta 1.0. El CER solo de los hallados sube (confirmación 0.507 → 0.576) porque ahora se hallan sellos más difíciles (desvaídos, parciales, negro-azulados).

Por grupo en la confirmación (hallados/total): parciales 5/30 → 22/30, negro-azulado 6/24 → 19/24, completos 26/30 → 27/30, con firma 25/30 → 30/30, girados 25/30 → 28/30, circulares 26/40 → 39/40, rectangulares 30/40 → 33/40. Falsos por tipo de logo (páginas con falso de 7): disco con texto 7 → 0, escudo 1 → 0, multicolor 5 → 1, anillo con icono 7 → 3, anillo con siglas 7 → 2, **enlaces 5 → 5, marcas de agua 4 → 4, banner 1 → 1**.

**Páginas reales** (`corpus real A`, solo lectura, solo conteos; páginas escaneadas; etiquetado a ojo de TODOS los candidatos del «antes» fuera del repo). Ajuste: 115 páginas (págs. 1-16 de cada archivo): antes 24 candidatos en 9 páginas, **0 sellos reales** (logos, fotos, infografías, códigos de barras); después 4 candidatos y 0 tras la lectura. Confirmación, disjunta: 66 páginas (págs. 17-40): antes 13 candidatos en 9 páginas, **2 sellos reales** (estampas negras redondas con adorno, sin texto legible) y 11 que no (fotos de cédula, barras, QR, escudos oficiales, anillo de color, banner); después 2 candidatos y 1 tras la lectura, **ninguno real**. Precisión real a ojo: antes 2/37 (0.05), después 0/1; los falsos reales bajan 35 → 1, pero **se pierden las 2 estampas negras reales** (relleno 0.62 y 0.73 > 0.60, y su adorno no se lee): el recall real sobre esas estampas pasa de 2/2 a 0/2. Con 2 positivos no hay IC que valga.

**Veredicto.** Verificado en dirección y en magnitud sobre datos nuevos: los falsos con logos bajan de forma significativa (0.82 → 0.30 por página sin sello en la confirmación) y el recall de completos no baja (sube), el de parciales y negro-azulados sube mucho. **No resuelto:** (1) los logos que sí son un aro con letras (enlaces subrayados en azul, marcas de agua grandes y pálidas, aro con icono) pasan la geometría y la lectura, porque tienen texto real; haría falta un rasgo de arco o de posición medido en reales; (2) estampas negras rellenas u ornamentales se pierden (límite del criterio `relleno <= 0.60` en tinta oscura; subirlo devuelve barras de código y fotos); (3) en reales no hay una sola verdad positiva de color: el recall real de sellos de color sigue sin medirse. Suite `-m "not slow"`: 2150 pasan; 3 fallos ajenos (`LEGERE_LOTE_*` de otro proceso en `docs/CONFIGURACION.md` y `test_segmentacion.py`).

Reproducir: `generar_sellos_v3.py --salida DIR --semilla-base 70000 --por-celda 2 --sin-sello 48`; `medir_localizacion.py correr DIR out.json [--repo RAIZ] [--leer]` y `puntuar DIR antes.json despues.json`; reales con `real_candidatos.py cache|candidatos|hojas|contar`.
