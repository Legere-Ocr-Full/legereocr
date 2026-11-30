# Fotos de documentos, segunda vuelta: fondo de color por defecto, número y firma de sd_11 (23-oct-2026)

Alcance: H1-H4. Sin resolver: la firma de sd_18/sd_19 (el OCR la lee como letras y la detección de trazos no la ve), y el Word de sd_11 (tecleó la firma y no escribe el número: son `word.py`/`maqueta.py`/`figuras_doc.py`, fuera de este alcance).

## Reproducir
- Tickets: lista de imágenes con verdad (`id`, `img`, `gt`) -> `benchmark/fotos/medir_variantes_env.py --variante base=LEGERE_FOTO_FONDO_COLOR=0 --variante nuevo=` y `benchmark/fotos/puntuar_variantes.py --base base` (CER, delta pareado, IC95 bootstrap de imágenes). Verdad de CORD: líneas por `row_id`; de WildReceipt: anotaciones agrupadas por renglón.
- Paneles: `benchmark/fotos/paneles_foto.py` (original | antes | después, transcrito y Word).
- Banco de salidas: `benchmark/banco_salidas/generar.py` y `medir.py` con `--solo foto_*`, antes = generación previa.

## H1: `FOTO_FONDO_COLOR` por defecto (ADOPTADO; `LEGERE_FOTO_FONDO_COLOR=0` lo apaga)
Detección con la opción apagada y encendida sobre cada banco (la página sigue igual si la bandera no cambia):

| Banco | n | Bandera cambia | Efecto |
|---|---|---|---|
| GT 172 págs | 172 | 0 (6 ya eran foto) | idéntico |
| XFUND | 150 | 0 | idéntico |
| 13 casos | 13 | 0 | idéntico |
| OmniDocBench prueba | 50 | 0 | idéntico |
| UVDoc | 25 | 0 | idéntico |
| SmartDoc-QA | 30 | 8 (22 -> 30 fotos) | CER +0.0010 [-0.0003, +0.0029], 1 mejor / 6 peor sobre 30 (no significativo) |
| Tickets CORD (aj/pr/tr) y WildReceipt | 772 | 55 (7+7+4 CORD, 37 WR) | **CER 0.2062 -> 0.1699, delta -0.0363 [-0.0686, -0.0094], 23 mejor / 12 peor / 20 idénticos** (significativo) |

- Tickets: UVDoc (recorte + desabombado) es lo que ayuda. La variante «solo perspectiva clásica» (`LEGERE_FOTO_CURVATURA=0 LEGERE_FOTO_PERSPECTIVA=1`) da +0.0393 [-0.0041, +0.0825] (12 mejor / 24 peor): peor que el defecto. Tiempo con carga, mediana: 0.66 -> 1.71 s/pág en esos 55 (UVDoc).
- Los 12 que empeoran (hasta +0.18) son sobre todo WildReceipt (11 de 12) y de varios tamaños. Mirados 3 de ellos (imágenes corregidas): el ticket sale enderezado y completo, así que no es el recorte; la causa exacta (relectura tras el desabombado) no se aisló. La verdad de WildReceipt (texto sin espacios, ordenado por renglón) también añade ruido.
- SmartDoc: sd_11 sube 0.029 -> 0.048 solo por «Thomos A Nili» (la firma leída como letras); el resto de esa carta mejora. sd_18 sube 0.026 -> 0.041 por ruido de lectura.
- Banco de techo de las salidas, 5 páginas `foto_*` (n demasiado pequeño para IC95; antes = generación previa): `perdidas` del PDF transcrito sd_11 0.990 -> 0.052 (la carta ya no sale casi vacía), sd_1 0.019 -> 0.023, sd_21 igual; `tinta_iou` baja en sd_1 (0.260 -> 0.192) y sd_11 (0.031 -> 0.024) porque la página ahora sale recortada y enderezada y la verdad está en las coordenadas de la foto; UVDoc ±0.003.
- Paneles: `sdfoto2_vis` (sd_03, sd_11, sd_18, sd_19 y 6 tickets). Sin la opción la tela sale como rectángulos azules; con ella, página limpia.

## H2: el número «80193084» de sd_11 (CORREGIDO en el transcrito)
Cadena: el detector lo encuentra y el reconocimiento lo lee bien (conf 1.0). Era una línea VERTICAL (caja 57 x 255, el número va girado 90 grados respecto al texto) y `pdf_transcrito` omitía toda línea vertical («rótulo vertical: omitir, no basura»). No lo filtraban el recorte ni la confianza. Arreglo: una línea vertical con confianza >= 0.85 se escribe girada -90 grados dentro de su caja (el reconocimiento tumba siempre con `rot90`, así que se lee de arriba abajo); las de menos confianza siguen omitidas. En 71 páginas reales (4 primeras de cada PDF de la carpeta local de datos): 6 verticales ahora escritas, 1 omitida. Efecto lateral: otras cartas SmartDoc (sd_19) recuperan su número de radicado.
Hallazgo extra: una caja SIN texto leída por el detector acotaba a 1 pt la fuente del renglón vecino (sd_18 perdía su pie de página: casi invisible). Ahora una caja vacía no cuenta como vecina.

## H3: firma + lectura OCR encima (CORREGIDO en el transcrito)
`_es_lectura_de_firma`: una línea de confianza < 0.80 cuya caja cubre >= 30 % de una firma incrustada ya no se teclea (su centro caía fuera del trazo, por eso no la quitaba la regla del centro). sd_11: sale la firma como imagen sin «Thomas A Nili». Corpus real, 71 páginas: 2 líneas suprimidas; mirados los recortes: una es la lectura de una rúbrica (conf 0.54) y la otra una caja basura (conf 0.32) que duplicaba dos renglones ya leídos bien. No se pierde texto bueno.
No resuelto: en sd_18 y sd_19 la firma no sale como imagen (el OCR la lee como «)mar» / «Eler Demech» y esa caja borra su tinta antes de buscar trazos): no se teclea menos, pero tampoco se recorta. Idea para después: no borrar las palabras de baja confianza al buscar trazos (riesgo: texto borroso convertido en imagen; medir en GT y corpus real). El Word teclea la firma de sd_11 (maqueta/figuras_doc).

## H4: rayas grises verticales arriba (RESUELTA con la opción)
Salían del camino sin foto detectada (restos de la tela y del borde). Con la opción por defecto, las 30 SmartDoc entran por el camino de foto y en los paneles de sd_03, sd_11, sd_18 y sd_19 no queda ninguna raya. Residuo: una regla vertical corta en el borde inferior derecho de sd_11.
