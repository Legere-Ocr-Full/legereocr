# Texto basura leído sobre dibujos (Word y Markdown), oct-2026

No medido: arnés de OCR en 30 páginas con corrida (se confirma por construcción: `Documento` y `Linea` no se tocan, la regla solo decide cómo las salidas representan la línea) y tablas de la lista de recorte sobre banco real fuera de DocLayNet.

## Defecto y oráculo
El OCR lee rayados, sombreados y texturas como letras (caso ancla: un dibujo de motor que salía como «NOTNETENNELELILELIOCE...» en letra grande). El Word no omitía las líneas dudosas (confianza < 0.5); Markdown y layout-texto sí.

Oráculo: DocLayNet (parquet de prueba; texto verdadero por celda en `pdf_cells`). Banco dev 330 páginas, banco fresco 250 (usado para ajustar), banco fresco2 220 (nunca visto antes del cierre), 60 páginas sin figura. Todos disjuntos.
Límite del oráculo: `pdf_cells` no trae el texto rasterizado dentro de las figuras (logos, rótulos de ejes, fórmulas), así que la definición («sin celda verdadera sobre Picture») cuenta como «inventado» mucho texto que sí está bien leído. Etiqueté a ojo 216 líneas dev: 28 % era basura (1-2 caracteres, confianza < 0.7, símbolos). Se reportan las dos medidas.

## Regla E (implementada, `salidas/basura_figuras.py`)
Una línea cuyo centro cae en una región de figura (image, chart, seal, header/footer_image), fuera de tablas y de figuras ya emitidas, se aparta si: (a) el pipeline la marcó dudosa; (b) confianza < 0.60 (H1); (c) texto improbable (H2: >= 80 % letras, n >= 6, proporción de vocales < 0.15 o > 0.75, racha de 6 consonantes o repetición `(..+?)\1{2,}`) con confianza < 0.90; (d) tinta que no es letra (H3, solo con imagen): caja casi en blanco (< 1.2 % de tinta y <= 1 mancha) o una sola mancha de <= 2 caracteres sin alfanuméricos.
En el Word va como recorte con la lectura como texto alternativo (fondo oscuro: recorte opaco). En Markdown se omite. PDF transcrito: la basura vive solo en la capa de texto invisible, no se inventa texto visible: sin cambio (H4 cerrada).

## Resultados (Word, A/B con un solo OCR por página)
| Banco | Inventadas tecleadas antes → después | Diferencia/página IC95 | Líneas apartadas | Verdaderas apartadas | Verdaderas >= 4 car. |
|---|---|---|---|---|---|
| dev (330) | 4466 → 3818 | 1.96 [1.53, 2.44] | 755 en 152 págs | 61/14228 = 0.43 % | 8/12398 = 0.065 % |
| fresco2 (220, limpio) | 3001 → 2498 | 2.29 [1.63, 3.04] | 572 en 107 págs | 21/8790 = 0.24 % | 6/7614 = 0.079 % |
(«tecleadas» excluye las que ya iban bajo una figura emitida.) Se miraron TODAS las verdaderas >= 4 caracteres: rótulos claros sobre fondo oscuro o de baja nitidez (TELECOM, INDEX, nombres de un mapa), una fórmula química; en todos los casos salen como recorte legible, no se pierde contenido.
- Identidad del Word donde no actúa: dev 178/178, fresco2 113/113, sin-figura 49/49 (document.xml y medios idénticos).
- Tiempo (con carga de la máquina, cola de otras corridas): donde actúa 1.006 [0.987, 1.026]; donde no, 1.016 [0.997, 1.036]. Compuerta <= 1.10x cumplida.
- Markdown OmniDocBench `reg_base`: ajuste texto 0.1708 / orden 0.2547 / TEDS 62.2 con y sin la variable; prueba 0.1562 / 0.2380 / 38.1 con y sin: idéntico, no peor.
- Revisión a la vista: 18 páginas dev y 11 fresco2 en paneles (original | antes | después) más las de ajuste. Dibujos de motor y fórmulas químicas quedan como recorte, sin texto inventado; un logo con letras leídas queda como imagen. Residuo: en sombreados densos (patrones de puntos) sigue texto suelto tecleado de confianza alta (recall de la regla sobre basura etiquetada: 0.72, 2 falsos positivos en 216).
- Suite rápida: 4444 passed, 24 skipped, 114 deselected.

## Ideas y su número
- H1 sola (conf < 0.60): mueve 1137 líneas dev, 3 verdaderas >= 4 car.
- H2: aporta muy poco (la basura de alta confianza es rara).
- H3: recupera basura de alta confianza en cajas en blanco o de una mancha. Con polaridad mal puesta movía texto claro sobre fondo oscuro: corregida con |px - mediana| > 25.
- Umbral 0.70: recall 0.77 pero 11 falsos positivos (texto real borroso): descartado.

## Veredicto
Por defecto ACTIVO, variable `LEGERE_BASURA_FIGURA=0` lo apaga. Cumple las compuertas (verdaderas <= 0.5 %, bajada significativa en banco fresco, identidad, costo, Markdown igual).

## Reproducción
`benchmark/banco_salidas/basura_preparar.py` (variable `LEGERE_DESCARGAS`), luego `basura_ocr.py`, `basura_word.py` (A/B), `basura_resultados.py`, `basura_identidad.py`, `basura_paneles.py`. Markdown: `benchmark/markdown/medir.py legere --variante reg_base --particion ajuste|prueba` con `LEGERE_BASURA_FIGURA=0` y `1`.
