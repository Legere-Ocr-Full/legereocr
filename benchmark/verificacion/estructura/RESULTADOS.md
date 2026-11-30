# Verificación independiente del grupo Estructura (18-oct-2026, base: fix de títulos)

Datos propios (`generar.py`: 98 documentos, 254 páginas, semillas 9000-9097, 10 fuentes, página 1240x1754, flujo tipo procesador
de texto con verdad derivada del flujo; 1 de cada 3 degradado con giro, desenfoque y ruido). Nada de `benchmark/union|titulos|pdf_indice|tablas_pagina`.
Verdad: 24 saltos de tabla, 37 de párrafo, 28 fronteras de tablas distintas, 62 de párrafos distintos, 279 títulos, 737 cortes con guion, 100 compuestos cortados.

| Función | Reportado | Re-medido (datos propios) | Chequeo real | E2E CLI | Veredicto |
|---|---|---|---|---|---|
| Markdown por regiones, orden `auto` (OmniDocBench prueba, 129) | texto 0.075, orden 0.190, TEDS 63.8 | texto 0.0746, orden 0.1899 (exactos, dos cachés); una tercera corrida no terminó a tiempo | 9 de 15 678 palabras perdidas: en 46 fronteras reales de 8 documentos, 203 perdidas de 16 967 (1.2 %) frente al OCR plano; 0 con ruido de marcas de página | 27 casos hostiles sin traceback | Texto y orden verificados; TEDS no reproducible bajo carga (ver nota) |
| V3 en tablas | TEDS 63.8 vs 47.7; 28 reales: 25 V, 2 F, 1 dudosa | mismo TEDS inestable | 24 págs reales nuevas: V3 33 tablas vs S 26; 8 que solo ve V3: 7 verdaderas, 1 falsa (líneas de texto), 0 dudosas a ojo | tabla vacía sin bordes: sin fallo | Parcial (detección verificada, TEDS no) |
| Unión entre páginas | tablas 1.00/1.00, párrafos 1.00/0.95, 0 falsas | tablas P 1.00 R 0.54 (13/24); párrafos P 1.00 R 1.00 (37/37); 0 falsas en 90 fronteras distintas | 8 docs, 46 fronteras: 1 unión (correcta), 0 falsas; en la hoja revisada (8 fronteras) 3 continuaciones de formulario perdidas | n/a | Parcial: precisión verificada; recall de tablas sin borde vertical ni cabecera repetida NO |
| Niveles de título | 20 de 21 | sonda propia 21/24 (tras el fix; 20/24 antes); con ruido sigma 6 % de la altura, 61 % de las listas completas bien; e2e en el Markdown: 169/269 niveles (63 %), 10 falsos | n/a | n/a | Parcial |
| Párrafos y desguionado | (sin cifra propia) | 737/737 cortes con guion unidos, 0 restos; párrafos: 491/527 exactos, 36 partidos (6.8 %), 0 fundidos; compuestos cortados a fin de renglón: 24 de 100 pierden el guion | n/a | n/a | Verificado con límite (el guion legítimo a fin de renglón es ambiguo) |
| Índice del PDF | P 0.965, R 0.769 | P 71/90 = 0.79, R 71/237 = 0.30, nivel 57/71, página 71/71 (títulos de proporciones 1.05-1.7x, giro y ruido) | solo 3 PDF del corpus traen marcadores y son planos (nivel 1): 7 emparejados de 51, sin valor como verdad | n/a | Parcial: página y nivel bien; el recall cae con títulos poco más grandes que el cuerpo |

## Hallazgos

* **TEDS de OmniDocBench no es reproducible bajo carga**: con el MISMO Markdown (0 de 129 distintos entre cachés), tres corridas dieron 61.3, 47.7 y una tercera corrida no terminó a tiempo (y 63.8 reportado). Texto y orden no se mueven. Hipótesis: tiempos de espera del evaluador con la CPU saturada por los otros procesos. Hay que repetir TEDS con la máquina quieta antes de publicar 63.8.
* **Tabla partida sin bordes verticales** (estilos `horiz` y `zebra`) sin cabecera repetida: 11 de 11 saltos perdidos, todos con `evidencia_insuficiente`. Las de rejilla completa se unen todas.
* **Tabla pegada a un párrafo sin título** (sin espacio): la última línea del párrafo se cuela en la cabecera de la tabla del Markdown (caso visto en v000).
* **Niveles con alturas medidas por OCR**: con las proporciones tipo Word (1.45/1.2/1.08) y sin numeración, los niveles 2 y 3 salen como 1.
* **Bug de CLI (no arreglado, toca `api.py` con cambios ajenos)**: `legere pdf CIFRADO.pdf --password X` falla con `PasswordError: invalid password`; `pdf_buscable` (modo fiel) reabre el origen con `pikepdf.open(origen)` sin contraseña (`salidas/pdf_buscable.py`, líneas ~198 y ~876). `markdown` y `estructura` con contraseña sí funcionan; sin contraseña el error es limpio.
* **Corregido** : títulos numerados en negrita de tamaño de cuerpo («1.», «1.1») salían del mismo nivel; ahora bajan un nivel por profundidad, con prueba.
* Límites de la sonda: «I./A)/1.» y «A./1.» no se distinguen por diseño de `profundidad_numeracion`.

## E2E hostil (`hostil.py`, `legere markdown|estructura|pdf`, 27 corridas)

Página en blanco, 1 px, solo vertical, tabla vacía sin bordes, nombre unicode, girada 90° (sale igual que la de control, 1680 bytes), cifrado sin clave (error limpio, código 1): 0 tracebacks, 0 códigos raros. Única falla: `pdf` con contraseña (arriba).

## Reproducir

```
.venv\Scripts\python.exe -I -X utf8 benchmark\verificacion\estructura\generar.py --n 98   # (no publicado)
python -I benchmark\con_tope.py --gb 8 -- .venv\Scripts\python.exe -I -X utf8 benchmark\verificacion\estructura\medir.py   # (no publicado)
.venv\Scripts\python.exe -I -X utf8 benchmark\verificacion\estructura\sonda_titulos.py   # no publicado
.venv\Scripts\python.exe -I -X utf8 benchmark\verificacion\estructura\hostil.py   # (no publicado)
# reales (solo lectura; evidencia en benchmark/salidas/verificacion/estructura/): tablas_reales.py, indice_real.py, real_union_md.py   # no publicado
# OmniDocBench: LEGERE_MD_CACHE=_ver analizar.py --particion prueba; luego medir.py legere --variante reg_base --particion prueba
```
Con la máquina compartida conviene `LEGERE_INTRA=4 LEGERE_WORKERS=2`: sin ello las corridas avanzaron a una fracción de su velocidad.

## Arreglos (19-oct-2026)

Ajuste = el banco de arriba (semillas 9000-9097). Confirmación = UNA corrida sobre `generar_confirmacion.py` (no publicado; semillas 20000+, fuentes Arial, Calibri, Ebrima y Malgun; 92 compuestos, 689 cortes, 268 títulos, 26 saltos de tabla, 46 de párrafo). Corridas sobre versión final limpio más solo los archivos de este trabajo (con el árbol de trabajo compartido, otros cambios sin confirmar movieron el recall de párrafos y las palabras perdidas; esas cifras se descartaron). `medir.py --salida` separa caché e informe.

| Punto | Ajuste antes → después | Confirmación antes → después | Veredicto |
|---|---|---|---|
| 1. Unión de tablas | recall 13/24 (0.54) → 21/24 (0.875), P 1.00, 0 falsas | 10/26 (0.38) → 19/26 (0.73), P 1.00, 0 falsas | Mejora; se queda (`union_paginas.py`). Párrafos 1.00 en ambos; banco `benchmark/union` ajuste P/R 1.00 sin cambio |
| 2. Niveles de título | 169/269 → 187/269 (63 → 70 %), 10 falsos | 160/268 → 190/268 (60 → 71 %), 11 falsos | Mejora; se queda (`ratio_medido`: la caja del OCR comprime la altura relativa a ≈ 1 + 0.6·(real − 1)). Sonda 20/21 y 21/21 es-legal, sin cambio |
| 3. Índice del PDF | R 71/237, nivel 57 → 58 | R 63/226, nivel 50 → 50 | **Revertido** (sin mejora). Causa: el PDF buscable analiza sin la red de layout ni tablas, y los títulos de tamaño casi de cuerpo no salen como bloque (v005: 12 títulos en el Markdown, 3 en el índice). Pendiente: darle al índice el mismo análisis que al Markdown (toca `api.py`/`pdf_buscable`) |
| 4. Compuestos con guion | 71/100 → 73/100 | 72/92 → 74/92 | **Revertido**: +2 por banco no es significativo (un compuesto que aparece una sola vez no tiene evidencia dentro del documento). Los cortes con guion se siguen uniendo 737/737 (ajuste) y 687/689 (confirmación, igual que antes) |
| 5. Cola del párrafo en la cabecera de la tabla | — | — | **Revertido**: quitar de la cabecera las palabras que están encima. En OmniDocBench prueba subió el texto de 0.0746 a 0.0824 (con la regla estricta de «el renglón entero» también), porque en tablas reales la cabecera repite el pie o título de encima. Sin cambio en 1 de 1 caso sintético del verificador: el arreglo correcto es de geometría (la caja de la región de tabla incluye el renglón) y está pendiente |

OmniDocBench prueba (129 págs, caché `_ver`, `con_tope --gb 8`, evaluador reproducido en la misma máquina): base y estado final, texto 0.0746, orden 0.1899, TEDS 63.8 (TEDS-estructura 75.5), idénticos. Suite `-m "not slow"`: 2076 passed, 1 failed (`test_docs_configuracion`: `LEGERE_PARTIR_HUECOS` sin documentar, de otro cambio en curso), 2 skipped.
Nota para quien repita: `medir.py` inserta su propio `RAIZ` primero en `sys.path`, así que para medir otra copia del código hay que correr el `medir.py` de esa copia, no usar `PYTHONPATH`.

## Segunda verificación (19-oct-2026)

Banco nuevo con otro generador (`segunda/`, fuentes Segoe UI, Georgia, Candara, Corbel y Constantia; semillas 30000+ y 32000+). El «antes» y el «después» corren sobre el MISMO OCR guardado (pickle), con una copia de trabajo de cada versión; IC95 por bootstrap pareado sobre documentos.

| Punto | Antes → después | Veredicto |
|---|---|---|
| 1. Unión de tablas (el cambio) | Ajuste-2 (35 positivos, 31 negativos): recall 8/35 (0.23) → 19/35 (0.54), delta +0.31 IC95 [+0.16, +0.47]; falsas 6/31 → 1/31 (delta −0.16, IC [−0.30, −0.04]). Confirmación-2 (29 pos., 15 neg.): 11/29 → 19/29, delta +0.28 IC [+0.12, +0.44]; falsas 0/15 en ambos | **Verificado en la dirección** (mejora real y precisión 0.95-1.00), pero con recall 0.54-0.66, no 0.73-0.875. La falsa que queda (de 46 negativos) es una tabla con cabecera casi igual y sin rayas |
| 1b. Hueco hallado y cerrado (el cambio) | La cabecera repetida (peso 3) NO se evaluaba cuando el número de columnas difiere: 13 de 17 positivos con cabecera repetida quedaban sin unir. Ahora, solo entre tablas sin rayas, se compara la primera fila entera (parecido ≥ 0.95). Ajuste-2: 19/35 → 28/35, falsas 1/31; confirmación-2 (no usada para el ajuste): 19/29 → 24/29 (delta +0.17, IC [+0.04, +0.32]), falsas 0/15 | Aplicado, 3 pruebas nuevas (`tests/test_union_cabecera_plana.py`) |
| 1c. Páginas reales | 12 documentos (4 de `corpus real A` y 8 de `corpus real B`, páginas 3-16; no los del autor), 162 tablas, 28 fronteras entre tablas de páginas consecutivas: 3 unidas (2 grupos), 8 rechazadas por `evidencia_insuficiente`, el resto por posición o texto intermedio. Cero cambios entre antes, después y arreglo | Sin efecto en real. A ojo, 5 a 7 de las 8 rechazadas son continuaciones reales: tablas con rayas de 2 columnas y solo la señal `reticula` (1.0 < 2.0). Pendiente propuesto: una señal «celdas de texto sin cabecera propia» (cuidado con tablas de definiciones seguidas) |
| 2. Niveles de título (el cambio) | Banco de 48 documentos, 480 títulos (1 a 4 niveles): 269/480 (56 %) → 270/480, delta +0.002 IC95 [−0.092, +0.107]; sin título 12 y falsos 12, iguales. OmniDocBench prueba (129 págs, evaluador propio aislado): texto 0.0746 y orden 0.1899 antes y después | **Parcial / no replicado**: neto cero. Mejora los esquemas de un solo tamaño con numeración (decimal 57→74 de 74; 28→44 de 73) y empeora los de varios tamaños (3 niveles 61→48 de 113; 4 niveles 31→14 de 48; 2 niveles 17→15 de 31). OmniDocBench sí se sostiene |
| 3. Revertidos | `git diff el cambio versión final -- legereocr`: solo `titulos.py`, `markdown.py` y `union_paginas.py` (arreglos 1 y 2) más `api.py`, `recorte.py` y `orden.py` de el cambio (otro trabajo). Ni `indice_pdf.py`, `pdf_buscable.py`, el desguionado ni `tablas/` | **Verificado** (diff vacío en las tres funciones revertidas) |
| 3b. Costo del layout para el índice | 23 páginas: 3.04 → 4.61 s/pág con `tablas=True` (+1.57 s, +52 %, perfil `maximo`, `LEGERE_INTRA=4`). Sin layout el Markdown pierde 105 de 125 títulos; con layout, 6. El índice actual encuentra 32 títulos y acierta el nivel en 25/125; con `tablas=True` da EXACTAMENTE lo mismo | Pasarle solo `tablas=True` a `pdf_buscable` no basta: `indice_pdf` usa `relaciones.de_pagina`, no los bloques de región del Markdown. Propuesta: que el índice tome `markdown._bloques_y_campos` (y su escala) y que `pdf_buscable` corra con layout, con salida limpia si faltan los modelos |
| 4. `legere pdf --password` | Cerrado desde el cambio (el origen se reabre con la contraseña; pruebas en `tests/test_seguridad_salidas_confidencialidad.py`). Comprobado de punta a punta con un PDF de 1 página cifrado: modos fiel, `--presentable` y `--transcrito` salen cifrados y abren con la clave; `--descifrar --pdfa` sale en claro; clave mala falla con `PdfCifradoError` | Ya no está abierto |

Causa del punto 2: la altura de la caja del OCR depende de la tinta del propio título (letras con descendente), con ±0.2 de ruido en la razón; `ratio_medido` divide entre 0.6 y amplifica ese ruido, y con el salto de 1.20 las clases de un documento de varios tamaños se funden en una (títulos h001 y h012 del banco: todos pasan a nivel 1). Arreglar el ruido por título (no por documento) queda como propuesta; no se tocó.
