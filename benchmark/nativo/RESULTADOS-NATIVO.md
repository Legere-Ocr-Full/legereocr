# Legere vs PyMuPDF en paginas PDF nativas (oct 2026)

Pregunta: en paginas con capa de texto propia, ¿Legere entrega texto en orden de lectura, markdown con
tablas y capa relacional (campos/tablas) al menos tan bien como PyMuPDF (`get_text(sort=True)` +
`find_tables()`)? Cifras sin contenido de documentos reales. Reproducir: `benchmark/nativo/medir_nativo.py`
(motores `legere` y `mupdf` en venvs distintos, luego `--comparar`) y `benchmark/nativo/sintetico.py`.

## Antes del cambio: Legere perdia

La capa nativa salia en el orden del content stream (pdfium) y las lineas que compartian renglon salian
pegadas. Banco sintetico con verdad (96 paginas: formularios, tablas con y sin borde, mixtas; emision
natural / barajada / por columnas), PyMuPDF = 1.00 en todo lo ordenable:

| salida Legere (antes) | pares etiqueta-valor contiguos | campos P / R |
|---|---|---|
| texto | 0.36 (natural 1.00, barajado 0.12, columnas 0.00) | - |
| markdown | 0.45 | 0.12 / 0.03 |

## Despues (orden geometrico + reglas vectoriales)

`ingesta/orden_nativo.py`: palabras con caja -> renglones -> segmentos por huecos (> 1.5 alturas) -> XY-cut
del OCR; pagina ya ordenada = byte-identica. `ingesta/reglas_nativas.py`: lineas de tabla leidas del PDF.

Sintetico: pares contiguos 1.00 (texto y markdown), filas de tabla integras 0.996, campos P/R 1.00/1.00,
cell-F1 de tablas con borde 1.00 (PyMuPDF 1.00); en la pagina mixta Legere 0.95 vs 1.00 (celdas de mas: la region incluye texto vecino). Tablas SIN borde: 0 en ambos motores (limite comun).

Corpus real nativo (404 paginas de 93 PDF; 2 PDF cifrados fallan igual en ambos, 0 crashes):

| metrica | Legere texto | Legere markdown | PyMuPDF texto |
|---|---|---|---|
| completitud vs capa pdfium | 1.0000 | 1.0000 | 0.9678 |
| completitud vs palabras PyMuPDF | 0.9952 | 0.9952 | 0.9951 |
| pares horizontales contiguos (126k) | 0.9869 | 0.9559* | 0.9894 |
| pares con etiqueta «:» contiguos (763) | 0.9815 | 0.9484* | 0.9775 |

*el markdown cuenta como «roto» el par de celdas vecinas de una tabla multilinea, que queda dentro de su
celda: es el costo de tabular, no desorden (en paginas sin tabla markdown = texto).

Tablas: Legere 187 en 141 paginas, PyMuPDF 345 en 186. Las que PyMuPDF suma son sobre todo cabeceras,
pies y recuadros de una celda; con tabla densa (>= 3 filas, >= 2 cols, >= 60 % llena) Legere tiene 111
paginas y PyMuPDF 62 (8 solo PyMuPDF: tablas solo con lineas horizontales, sin verticales).
Legere perdia una tabla de rejilla gris fina que PyMuPDF veia (el umbral de Otsu la borraba): resuelto con
las reglas vectoriales. Ademas el markdown descarta una tabla que dejaria fuera palabras nativas
(antes perdia hasta 88 de 152 palabras de una pagina; completitud del markdown 0.9973 -> 1.0000).

## Veredicto

Empate tecnico en texto y pares (Legere +0.0 a -0.25 pp en contiguidad horizontal, +3.2 pp de
completitud, mejor en pares con etiqueta) y ventaja en tablas densas. No hace falta PyMuPDF.
Limites: tablas sin bordes ni solo con lineas horizontales; el orden de columnas lo decide el XY-cut.
