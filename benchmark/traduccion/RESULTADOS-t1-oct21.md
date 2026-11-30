# Gancho de traducción — resultados, 21-oct-2026

Alcance: segmentos, reinserción, API, CLI, pruebas e ida y vuelta medida.
Opus-MT (opt-in) no se tocó aquí.

## Qué se construyó

- `legereocr/salidas/traduccion.py`: `segmentos_traducibles(doc)`, `reinsertar(doc, {id: texto})`,
  `verificar_traduccion(doc, {id: texto})` (también en `legereocr.salidas`).
- `Legere.segmentos(ruta)` y `Legere.reinsertar(ruta, traducciones, salida, formato=None)` (`md`, `json`, `docx`, `pdf`).
- CLI: `legere segmentos RUTA [--json SALIDA]` y `legere reinsertar RUTA TRADUCCIONES.json -o SALIDA`.
- Sin modelos, sin variables `LEGERE_*` nuevas. `tipos.py` intacto. El único cambio a una salida existente es en
  `pdf_transcrito._ops_texto`: solo actúa sobre líneas con el atributo dinámico `traducida` (que solo pone el gancho).

Segmento: `id` (`p0.b3` bloque, `p0.t1.f2c0` celda de tabla del nivel 3, `p0.l7` línea suelta), `pagina`, `tipo`
(`parrafo`, `titulo`, `lista`, `campo_formulario`, `tabla`, `celda`, `pie`, `encabezado`, `linea`), `texto`, `caja`,
`no_traducir` (tramos `url`, `correo`, `fecha`, `importe`, `codigo`, `numero`). Pie/encabezado: heurística geométrica
(último 7 % / primer 5 % de la página). Las celdas de tablas del nivel 3 se segmentan por celda y sus líneas no se repiten
como bloque.

Reinserción: copia profunda (no muta); el texto se reparte por palabras entre las líneas originales del segmento en
proporción a su longitud, con una caja por palabra; texto idéntico = no se toca nada; líneas que quedan sin palabras se
quitan; en páginas tocadas se congela la agrupación de bloques y se vuelven a detectar los campos (sin validadores de
dominio); en tablas se reconstruyen encabezados, registros y título. PDF transcrito: si el texto de una línea traducida
no cabe en su caja, baja el tamaño de letra (piso `TAM_MIN_PT`), no se corta. Avisos en
`documento.diagnostico["traduccion"]`: `no_traducir_alterado`, `id_desconocido`, `pdf_no_representable`.

Seguridad: ids y valores validados (tipos, 100 000 caracteres por segmento, 20 M en total); se quitan bidi y controles
C0/C1; el texto vive en `Linea.texto`, así que pasa por los mismos escapes de hOCR, ALTO, CSV, Markdown, Word y PDF
(`tests/test_seguridad_traduccion.py`).

## Resultados

**Pruebas nuevas:** `tests/test_traduccion.py` 24 y `tests/test_seguridad_traduccion.py` 13 (37 en total, sin modelos).
Suite rápida (`-m "not slow"`): 2684 passed, 20 skipped, 100 deselected.

**Ida y vuelta con identidad, sintético** (con y sin tabla, con y sin capa relacional): 0 diferencias en markdown,
estructura (JSON), hOCR, ALTO, Word (`document.xml`) y PDF transcrito (contenido de página).

**Ida y vuelta con identidad, banco GT 172** (1 de cada 4 imágenes por orden alfabético: 43 imágenes, 898 segmentos,
156 celdas en 10 imágenes con tabla; OCR con los modelos reales, pase de `word`/`pdf_transcrito` con figuras):

| Salida | Imágenes con diferencia (de 43) |
|---|---|
| markdown | 0 |
| estructura | 0 |
| hOCR | 0 |
| ALTO | 0 |
| Word | 0 |
| PDF transcrito | 0 |

- Segmentos y ids iguales entre el camino con figuras/imagen nativa (Word) y el sin figuras (`Legere.segmentos`):
  0 distintos en las 11 imágenes comprobadas.
- Con el gancho apagado, ninguna salida cambia (markdown del original idéntico antes y después de usarlo).

**Traducciones simuladas** (mismas 43 imágenes):

| Simulación | Segmentos perdidos | Reinsertados | Avisos «no traducir» | PDF: letra mínima |
|---|---|---|---|---|
| MAYÚSCULAS | 0 | 643 de 898 (el resto ya era mayúscula) | 35 | n/a |
| alargar ~30 % (más palabras) | 0 | 898 | 0 | menor en 29, igual en 14, mayor en 0 |

Los 35 avisos de mayúsculas son correos, URLs y códigos con minúsculas que el cambio alteró: es lo esperado. Los
«igual» del PDF son imágenes sin líneas que desborden su caja.

Reproducir: `python benchmark/con_tope.py --gb 8 -- python benchmark/traduccion/ida_vuelta.py --corpus <carpeta de imágenes GT> --cada 4 --salida r.json`
(con `LEGERE_MODELOS` apuntando a los modelos; ~20 min con carga). Sintético: `pytest tests/test_traduccion.py`.

## Riesgos y límites

- **Alfabeto**: el PDF transcrito usa Helvetica base-14 (cp1252); traducir a chino, árabe, cirílico, etc. sale como «?»
  (aviso `pdf_no_representable`). Markdown, JSON, hOCR, ALTO y Word sí llevan Unicode. Resolverlo es embeber una fuente
  (T2 o antes).
- **Ids**: dependen de la geometría del OCR. Valen para el mismo documento por el mismo camino (`Legere.segmentos` y
  `Legere.reinsertar` comparten pase). Reinsertar sobre un `Documento` de otro camino (p. ej. `analizar(tablas=True)`)
  exige segmentar ese mismo `Documento`. El markdown de `Legere.reinsertar` sale del pase de Word/PDF (sin regiones V3),
  no del de `legere markdown --tablas`.
- **Reparto en líneas**: el texto largo reduce la letra en el PDF, pero en Word/Markdown fluye sin límite de caja. Un
  párrafo traducido a otro orden de ideas conserva el reparto proporcional, no la alineación palabra a palabra.
- **Tablas**: una línea que cruza dos celdas se asigna a la de su centro; el texto de la otra celda se actualiza solo
  en `Celda.texto` (markdown, JSON y Word nivel 3), no en esa línea. Las tablas del PDF transcrito se rehacen desde
  las palabras, por lo que dependen del reparto de líneas.
- **Dominio**: en páginas tocadas los campos se vuelven a detectar sin `tipo`/`valido` (el texto ya no es el del
  documento). Fórmulas (LaTeX) no se traducen.
- **Líneas sueltas**: las que la capa relacional descarta por baja confianza salen como segmentos `linea` al final de la
  página (se pueden ignorar; el PDF las dibuja igual).
- Tramos «no traducir»: la verificación exige que cada tramo del original aparezca igual (con su multiplicidad) en la
  traducción; un cambio legítimo de formato (`1.200` a `1,200`) avisa. Falsos positivos posibles en códigos cortos.
