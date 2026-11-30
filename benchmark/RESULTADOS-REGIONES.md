# Página nativa con OCR de regiones: de la salida binaria a tres salidas

Sigue a `RESULTADOS-HIBRIDA.md`. Esa regla dejaba dos huecos: una página nativa con un diagrama de 20-30 % perdía el
texto de la imagen, y una con imagen grande y tinta (diagrama de 30-40 %, membrete con logo oscuro) iba ENTERA a OCR.
Regla nueva (`_plan_imagenes` en `legereocr/ingesta/pdf.py`; interruptor `LEGERE_OCR_REGIONES=0` = regla binaria de antes):

| Salida | Cuándo |
|---|---|
| Nativa pura | ninguna componente de imagen de `MIN_REGION` (0.10) o más tiene tinta sin explicar (`> TINTA_MAX` 0.008 de su área) |
| Nativa + OCR de regiones | alguna la tiene, y las componentes con tinta cubren menos de `COBERTURA_ESCANEO` (0.50) de la página |
| OCR completo | esas componentes cubren 0.50 o más (un escaneo), la regla binaria de antes ya la mandaba a OCR (salvo `LEGERE_OCR_REGIONES_DESDE_OCR=1`, ver «Verificación independiente»), o la página no se puede medir (rotada, mosaico) y la regla de antes decía OCR |

Región = caja de la tinta sin explicar (percentiles 0.5 y 99.5) más 1.2 % de margen, por componente (máx. 6; con más va
a OCR). `api._con_regiones_ocr` la recorta del render al DPI de trabajo, la lee con `_ocr_nucleo` (el mismo det+rec,
filtro de dudosas y orden de las páginas OCR), descarta las dudosas, pasa las cajas a px de página y descarta las líneas
que solapan texto nativo (>= 30 % de su área: el render trae el texto nativo dibujado sobre la imagen). Las líneas de
región (confianza < 1.0) se insertan en su lugar de lectura; el texto nativo no se toca. Sin geometría nativa, o sin
modelos, la página queda como antes. `Pagina.origen_texto` sigue siendo `"nativo"`; `diagnostico["regiones_ocr"]` lleva
cajas, líneas añadidas, dudosas descartadas y ms. Sin campos nuevos en `tipos.py`.

## Censo (corpus real privado, solo lectura; evidencia local en `benchmark/validacion/regiones/` (no publicado), gitignorada)

130 páginas con capa útil y alguna imagen (28 PDF). Planes con los valores por defecto:

| | Regla de antes | Regla nueva |
|---|---|---|
| Nativa | 78 | 64 |
| Nativa + regiones | 0 | 23 (13 diagramas que perdían texto, 9 que iban a OCR, 1 membrete con logo) |
| OCR completo | 52 | 43 (escaneos: componente mayor 0.98-1.0) |

Las 16 páginas de membrete o marca de agua claras siguen nativas puras: 0 regiones, 0 líneas añadidas.

Elección de los umbrales: `COBERTURA_ESCANEO`: la mayor componente con tinta de una página que pasa a regiones es
0.403 y la menor de las 43 de OCR es 0.98; cualquier valor entre ambos separa el censo, 0.50 deja 1.24x al lado de los
diagramas (equivocarse hacia regiones sigue leyendo la página casi entera). `MIN_REGION`: se midieron 0.10, 0.05 y 0.02.

| `MIN_REGION` | Páginas con regiones | Extra respecto de 0.10 | Texto añadido por las extra |
|---|---|---|---|
| 0.10 | 23 | | |
| 0.05 | 25 | 2 | fotos y un encabezado con logo |
| 0.02 | 30 | 7 | 10 líneas en total (texto de logos y una firma): 4 con confianza < 0.8 (basura: firma y fragmentos); 4 páginas de fotos sin texto leen sin añadir nada |

Se queda 0.10 (el corte de la regla de E1): más bajo cuesta OCR en fotos y añade basura a cambio de poco texto.

## Resultados por página (24 páginas objetivo; OCR completo de la página como referencia)

Recall = palabras del OCR completo situadas en las regiones y fuera del texto nativo, presentes en la salida de la regla.

| Grupo | Recall regla de antes (min / mediana / máx) | Recall regla nueva | Tiempo antes (s) | Tiempo nuevo (s) | OCR completo (s) |
|---|---|---|---|---|---|
| 13 páginas nativas con diagrama | 0.08 / 0.20 / 0.53 | 0.83 / 0.99 / 1.00 | 0 (sin OCR) | 0.26 / 0.77 / 1.72 | 1.02 / 1.64 / 2.50 |
| 9 que iban a OCR completo | 1.00 (es el OCR) | 0.92 / 0.98 / 1.00 | 0.91 / 1.29 / 3.49 (con arranque en frío) | 0.29 / 0.46 / 0.59 | 1.02 / 1.35 / 1.89 |
| 1 membrete con logo (16 % de la página) | 0.80 | 0.90 | 0 | 0.18 | 2.77 |

- 2328 palabras de referencia en total. El costo de la medición en páginas nativas con imagen grande: mediana 13 ms,
  máximo 52 ms (antes 11 y 91; las nativas puras 3 ms).
- Las 9 páginas que pasan de OCR completo a nativa + regiones: mediana 2.8x más rápidas, y el texto de la capa nativa es
  el exacto en vez del de OCR.
- Líneas añadidas por OCR de regiones: 941 en las 23 páginas (598 en las 13 de diagrama); descartadas por dudosas: 70.
  A la vista (diagrama y membrete con logo, con las cajas dibujadas sobre el render): las regiones caen sobre la imagen,
  no hay líneas duplicadas del texto nativo ni texto inventado fuera de ellas. Baja confianza: 27 líneas (2.9 %) con
  confianza < 0.8, y 26 de 73 líneas de 1-2 caracteres con confianza < 0.9 (flechas y viñetas leídas como letras).
- Memoria pico de la corrida: 1.4 GB (con tope de 8 GB).

## Límites

- Regiones = componentes de 10 % o más; el texto en logos pequeños o firmas sueltas no se lee (a 0.02 se leería, con
  basura de firmas).
- Una línea de OCR que mezcla texto de imagen y texto nativo adyacente se descarta entera (solapa).
- Las páginas rotadas o con más de 64 imágenes siguen la regla de antes.
- Validado en un solo documento de diagramas (22 de las 23 páginas con regiones); el resto del corpus aporta escaneos y
  membretes. Un diagrama con texto pequeño o muy fino puede quedar bajo la resolución de trabajo.
- La referencia de recall es el propio OCR: mide cuánto del texto de la imagen recupera la regla, no su exactitud.

## Verificación independiente (olmOCR-bench, 111 PDF que cambian de decisión; 583 pruebas)

Versiones: B = main (regla híbrida sin regiones), C = la primera versión de esta rama, D = esta rama corregida.
Puntuación pareada con el arnés oficial (`solo B / solo el otro` = pruebas que pasa una versión y la otra no).

| Tipo | B | C | D |
|---|---|---|---|
| Total | 308 | 302 (18 / 12) | 308 (0 / 0) |
| order | 85 | 79 (8 / 2) | 85 (0 / 0) |
| absent | 34 | 33 (6 / 5) | 34 (0 / 0) |
| table, present | 58, 20 | 59, 20 | 58, 20 |

- Las 8 caídas de `order` de C venían de 4 PDF (36 PDF en total pasaban de «OCR completo» a «nativa + regiones»). El
  diagnóstico de la mezcla de palabras («T sion out moyens est…») era otro: en esas páginas `regiones_ocr` añadió 0 líneas
  (todas las líneas tenían confianza 1.0). La mezcla está en la propia capa nativa, que tiene líneas de cinco renglones de
  alto con las palabras desordenadas (letra capital, texto que rodea una foto). No es la fusión (H1 y H2 descartadas con
  este dato: no hay líneas de OCR que mezclar) sino H3: la capa nativa de esas páginas no es fiable y la regla binaria las
  mandaba a OCR por eso, aunque fuera de manera indirecta.
- Corrección 1: una página que la regla binaria (`_hibrida_por_imagen`) mandaba a OCR completo SIGUE en OCR completo;
  `LEGERE_OCR_REGIONES_DESDE_OCR=1` reactiva «OCR → regiones». Con esto 143 PDF quedan idénticos a B y 4/4 PDF de
  `order` dan el mismo markdown que B (comprobado byte a byte).
- Corrección 2 (3 pruebas `absent` de «nativa → regiones» que C perdía: el pie con logo y dirección, y una tira lateral con
  un lema, que el arnés cuenta como encabezado/pie): no son regiones las que quedan enteras dentro del 15 % superior o
  inferior de la página con 5 % de área o menos, ni las tiras con lado corto / largo < 0.2. Ajustado con esos dos casos:
  riesgo de sobreajuste; un diagrama pequeño pegado al pie ya no se lee (era el caso de antes de esta rama).
- Resultado D: 67 PDF con regiones, 0 pruebas distintas frente a B en 583 (order 85/85, absent 34/34); 49 markdowns difieren de B
  (texto añadido de gráficos y diagramas: etiquetas de ejes, leyendas; sin mezcla con el texto nativo). Los números de
  ganancia por recuperar texto de imagen no los mide este banco (sus pruebas casi no lo preguntan).
- El texto nativo dibujado sobre una imagen que también trae texto se cubre con una prueba sintética
  (`test_e2e_texto_nativo_dibujado_sobre_la_imagen_no_se_mezcla_con_el_de_la_region`).
- Con `LEGERE_OCR_REGIONES_DESDE_OCR=1` queda sin validar; las 9 páginas de la tabla de arriba que pasaban de OCR a regiones en el censo
  ahora siguen en OCR completo por defecto (la mejora de velocidad 2.8x de esas 9 se pierde).
