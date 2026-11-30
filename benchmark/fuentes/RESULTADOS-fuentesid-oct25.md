# Identificar la fuente exacta contra un paquete de fuentes libres (fase 1: medir)

Alcance: H1 y H2 (H3 no hace falta por ahora, ver abajo). Sin medir: fase 2 (integrar a Word/PDF/SVG), banco con
las 19 fuentes de `benchmark/tipografia/banco.py` (no publicado) y las paginas de GT 172, medir la identificacion por bloque, y 4 fuentes
del sistema que esta máquina no tiene (Century Gothic, Garamond, Bookman Old Style, Book Antiqua).

## Paquete (`legereocr/recursos/fuentes_manifiesto.json`)
152 familias, 645 archivos, 189 MB; NUCLEO (clones metricos + DejaVu + EB Garamond) 24 MB. Licencias por archivo: OFL-1.1 582,
GUST Font License 33 (TeX Gyre), DejaVu/Bitstream Vera 21, UFL 8, Apache-2.0 1. Todo de fuentes oficiales por HTTPS:
`google/fonts` en el commit `e7db6ca603fd` (135 familias pedidas), Liberation 2.1.5 y DejaVu 2.37 (GitHub), Selawik 1.01
(Microsoft, GitHub) y 8 familias TeX Gyre (gust.org.pl). Cada archivo trae URL, sha256, licencia y «clon metrico de»
(Arimo/Liberation Sans = Arial, Tinos/Liberation Serif = Times New Roman, Cousine/Liberation Mono = Courier New, Carlito =
Calibri, Caladea = Cambria, Gelasio = Georgia, Selawik = Segoe UI, Heros/Termes/Cursor/Pagella/Bonum/Schola/Adventor/Chorus =
Helvetica/Times/Courier/Palatino/Bookman/Century Schoolbook/Avant Garde/Zapf Chancery).; los zip/tar
se extrajeron comprobando rutas (zip slip); ningun ejecutable. **No obtenido:** Liberation Sans Narrow (desaparecio de la
serie 2.x; no hay release oficial en GitHub). Las fuentes no se versionan (fuera del repo); se leen con
`cargar_catalogo(raiz)`.

## Banco (`benchmark/fuentes/medir.py`, 204 paginas con verdad)
40 familias del paquete x 4 condiciones (150 dpi + JPEG 70; 200 dpi + desenfoque 0.8 + ruido; 300 dpi + ruido; foto con
perspectiva + desenfoque + JPEG 40) y 11 fuentes del sistema (Arial, Times New Roman, Courier New, Calibri, Cambria, Georgia,
Segoe UI, Verdana, Tahoma, Consolas, Trebuchet; leidas de la carpeta de Windows solo para medir) con verdad = su clon o la
mas parecida, fijada ANTES en `SISTEMA_VERDAD`. Estilo regular en la mitad, negrita/cursiva en el resto; 22 son tickets
(mono, fondo gris). Cajas = tinta con jitter de 1 px y relleno de 1 px. Equivalente = avances que difieren < 0.4 %.
Reproducir: `LEGERE_FUENTES_DIR=<paquete> python benchmark/fuentes/medir.py --salida r.json` y luego `resumen.py r.json`
(salida completa en `resumen-oct25.txt`).

## Resultados (204 paginas)
| | exacta top-1 | top-3 | equiv. top-1 | familia top-1 | clase | estilo |
|---|---|---|---|---|---|---|
| H1 anchos | 0.534 | 0.770 | 0.686 | 0.623 | 0.971 | 0.740 |
| H2 sintesis | 0.667 | 0.770 | 0.760 | 0.681 | 0.966 | 0.941 |
| **H1+H2 fusion (peso 4)** | **0.735** | **0.863** | **0.828** | 0.760 | **0.990** | 0.946 |

Solo fuentes del paquete (160 pag.): fusion 0.869 / 0.963, equiv. 0.919. Fuentes del sistema (44; la verdad es un clon
aproximado, asi que «exacta» no es la medida buena): 0.250 / 0.500, equiv. 0.500, clase 0.977. Tickets (22): 0.636 / 0.727,
equiv. 0.864, clase 1.0. Por condicion (top-1): 150 dpi JPEG 0.667, 200 dpi desenfoque 0.804, 300 dpi 0.843, foto 0.627.
Clase serif/sans/mono: 0.990 contra 0.957 de `tipografia` (bancos distintos: indicativo).

**Error de ancho de renglon** (renglones de >= 8 letras; el em y el relleno de la caja se ajustan por pagina para TODAS las
fuentes, lo que favorece a la de hoy): fuente identificada |err| medio 0.90 % (p90 1.99 %; 3.6 % de renglones se pasan
mas de 2 %); Times/Arial/Courier de hoy con la clase REAL: 1.78 % (p90 3.84 %; 18.0 % se pasan). En fuentes del sistema:
1.18 % contra 1.67 % (1.0 % contra 7.1 % de renglones que se pasan). Con la cara verdadera el error es ~0 (el banco no pone
kerning). Los renglones que se pasan son los que desbordan el Word: bajan de 18 % a 3.6 %.

## Que funciono y que no
- H1 inicial (em constante, dispersion del log-cociente): top-1 0.47. Ajustar tambien el relleno de la caja
  (ancho = em x ancho_en_em + c) lo subio a 0.53 y quito el sesgo del error de renglon (+2.6 % a ~0).
- H2: correlacion de mascaras en gris con desenfoque del modelo elegido por pagina y escala horizontal: 0.67. El termino de
  masa de tinta (lambda 0.35, para la negrita) EMPEORO la familia (0.49) y quedo en 0 (`LAMBDA`).
- Fusion: H1 y H2 fallan en cosas distintas; H2 + 4 x H1 pasa de 0.67 a 0.735. Lo que queda mal son sans humanistas casi
  iguales (Open Sans / Noto Sans / Source Sans, Lato / Carlito) y serifs de texto (Gelasio / Lora / Crimson).
- **H3 (embebido aprendido)** solo serviria para separar familias gemelas en 150 dpi o foto (top-1 0.63-0.67); para la
  maqueta (anchos) no hace falta: el error de ancho ya es 0.9 %.

## Costo (con carga, un hilo)
H1 ~10 ms por pagina. H1 + H2 ~1.6 s (25 candidatas de H1 + otros estilos de las 5 primeras familias, 30 palabras, 3 escalas;
pico 1.2 GB con el catalogo de 482 caras). Las metricas del catalogo tardan 20 s la primera vez y ~2 s con el cache .npz.
Compuerta propuesta (no medida): H2 solo si H1 no es concluyente.

## Paneles (`paneles.py`: original | fuente identificada | fuente de hoy; 10 generados, 3 mirados con detalle)
- Ticket mono en foto (Liberation Mono negrita): identificada Cousine negrita (clon exacto); renglones del largo del original;
  la de hoy (Courier regular) sale mas delgada y corta. Sin texto inventado (se dibuja el texto del OCR).
- Cambria cursiva en foto: identificada PT Serif cursiva (no es Caladea, pero el ancho coincide: los 3 renglones terminan
  donde el original); la de hoy (Times redondo) pierde la cursiva y el 3.er renglon se pasa. El 4.o renglon del original
  esta cortado por el recorte del panel, no por el render.
- Arial negrita cursiva en foto: identificada Liberation Sans BI, mismo ancho; la de hoy (Arial regular) se pasa ~5 %.
Ninguna falla de contenido ni formato falso en estos tres. Los otros 7 paneles (fuera del repo) sin revisar a ojo.

## Propuesta de fase 2
1. Word: nombre de la familia identificada (si es de sistema comun) mas el clon metrico como alternativa; si no, incrustar el
   clon del paquete (OFL, ofuscado) o dejar la clase actual; el ancho de renglon se simula con las metricas del paquete.
2. PDF transcrito: subconjunto TrueType de la cara identificada (fontTools.subset) y anchos de `Tj` desde sus avances.
3. SVG: `@font-face` con el subconjunto en base64. 4. Compuerta por margen entre el puntaje fusionado de la mejor cara y la
   mejor de su clase. 5. Identificar por BLOQUE (titulos): `puntuar(..., grupos)` ya existe, falta medirla. 6. fontTools solo
   en un extra opcional `[fuentes]` para los subconjuntos (el identificador solo usa Pillow, numpy y OpenCV).

## Fase 2 (Word): la fuente identificada NO pasa la compuerta; queda opt-in (`LEGERE_FUENTES=1`)

Alcance: medidas decisivas (banco 74, GT 172, 30 tickets; tres brazos) y 5 paneles. Sin medir: la fase 3 (PDF/SVG) y Omni 14 (su carpeta no estaba disponible).
`benchmark/fuentes/paquete.json` se borró a propósito: lo sustituye `legereocr/recursos/fuentes_manifiesto.json`; la fase 1 (`medir.py`, `paneles.py`) lee `LEGERE_FUENTES_DIR` y no lo pide.

Método: `word_ab.py` genera el Word en tres brazos (hoy / núcleo / completo) y `word_medir.py` los renderiza con LibreOffice (WSL) y mide páginas, texto sobre imágenes y ancho de renglón. Cuidado: la primera pasada no tenía las fuentes del paquete instaladas en el render (LibreOffice caía a DejaVu) y daba 27/45 desbordes en completo; es un artefacto del panel. Cifras válidas = con el paquete instalado en `~/.fonts` del WSL.

| Medida (hoy / núcleo / completo) | banco 74 | GT 172 | tickets 30 |
|---|---|---|---|
| Documentos que desbordan | 6 / 5 / 6 | 9 / 10 / 9 | 9 / 10 / 12 |
| Cajas que pisan una imagen | 83 / 86 / 84 | 89 / 92 / 94 | 14 / 13 / 12 |
| Error de ancho medio (%) | 9.11 / 9.16 / 9.09 | 8.74 / 8.68 / 10.46 | 11.31 / 11.52 / 15.04 |

Fila por fila de la compuerta: menos desbordes NO (igual o peor); menos texto sobre figuras NO (igual); ningún documento empeora a la vista NO (3 tickets pasan de 1 a 2 páginas, ninguno mejora); identidad sin el paquete SÍ (`test_sin_paquete_todo_igual`); suite SÍ (4187 passed, 24 skipped).
Causa: en documentos no tipográficos el identificador elige familias condensadas o de exhibición (Bebas Neue, Heebo, TeX Gyre Heros Cn) que no son la real; el error dominante de ancho (~9 %) viene del reflujo, no de la métrica.
Costo (tickets, mediana sobre `t_hoy`): +0.26 s núcleo (cumple ≤0.3), +0.36 s completo.

Paneles (hoy | completo; mirados):
- wr_165: completo cae a Roboto Mono, desborda a 2 páginas, el total queda en la segunda; peor.
- wr_024: completo usa Bebas Neue, texto apretado y exagerado, sale más ancho/alto y pasa a 2 páginas; peor, fuente inventada.
- wr_029: Anonymous Pro, 2 páginas; letra más pequeña y renglones separados; sin mejora.
- gt_001 leve (TeX Gyre Heros Cn): renglones algo más estrechos, mismo corte de página; neutro.
- gt_001 fuerte (Heebo): sin diferencia visible; las fallas de recorte (palabras perdidas) son iguales en ambos.
No vi texto inventado nuevo; sí formato falso (fuente de exhibición donde el original es sans común).

Veredicto: opt-in (`LEGERE_FUENTES=1`), documentado en `docs/CONFIGURACION.md`. Para adoptarlo haría falta restringir la identificación a clones métricos con confianza alta (núcleo) y re-medir.

## Fase 2b: abstencion + tamano desde el ancho (sigue opt-in)

Alcance: H0, H1 y H2 sobre banco 74 (incluye Omni 14), 20 paginas sinteticas del GT y 30 tickets. Sin medir: GT 172 completo (solo las 20 sinteticas de fuente conocida), H3 (voto por documento: todos los bancos son de UNA pagina, no medible; la identificacion ya es por pagina), umbral m > 0 y los 10 paneles a ojo (no se miraron).

Reproducir: `benchmark/fuentes/word_ab3.py`, `word_medir3.py` y `word_boot3.py` (bootstrap pareado por documento). Ajustes en `fuentes_id.AJUSTES` (`abst`=margen m, `clase`, `h2`, `h2_lim`), solo para medir; `FORZADA` fuerza la familia verdadera.

**H0 (20 paginas del GT con fuente conocida por el manifiesto: Arial, Times, Calibri, Segoe, Cambria).** Error de ancho: hoy 4.82 %, identificada 4.91 %, verdadera forzada 5.30 % (PEOR: Calibri y Cambria quedan 5-6 pts mas estrechas porque el tamano sale de la altura calibrada para Arial), verdadera con H2 4.13 % (-0.92 pts, IC95 -1.50..-0.40), identificada con H2 4.51 %. Desbordes 0 en todos. Conclusion: la fuente verdadera sola NO ayuda; el problema esta en la maqueta (H2), y con H2 la verdadera si ayuda. Queda ~4 % de sesgo comun a todos los brazos (la caja OCR es mas ancha que la tinta).

**Banco 74 / tickets 30** (hoy | fase 2 | fase 2 + H2 | abstencion m=0 + clase + H2):
| | banco | tickets |
|---|---|---|
| desbordan | 6 / 6 / 7 / 6 | 9 / 12 / - / 9 |
| cajas sobre figuras | 83 / 84 / 83 / 83 | 14 / 12 / - / 13 |
| error de ancho | 9.00 / 8.87 / 7.65 / 8.41 | 11.28 / 15.06 / - / 11.34 |
Bootstrap pareado (brazo - hoy): banco fase 2 +1.12 (IC +0.03..+2.21, peor), fase 2 + H2 -0.90 (-1.61..-0.28, mejor pero 7 desbordes), abstencion -0.43 (-1.10..+0.12, no significativo); tickets fase 2 +2.92 (peor, 12 desbordes), abstencion +0.58 (-0.13..+1.91, neutro: casi siempre se abstiene).

H1 (categoria DISPLAY/HANDWRITING de `METADATA.pb` de google/fonts@e7db6ca603fd, 23 familias en `EXCLUIDAS`, mas margen de la sintesis y clase = `familia_de`) elimina el dano en tickets (12 -> 9 desbordes, error 15.06 -> 11.34) y no empeora el banco, pero tampoco mejora de forma significativa. Costo: igual que fase 2 (~0.3 s/pagina con carga; ver tiempos `t_*` en res.json).

**Veredicto:** NO pasa la compuerta (error de ancho sin mejora significativa en banco/GT; paneles sin mirar). H2 solo (tamano desde el ancho) es la unica palanca con mejora significativa (banco -0.90, H0 -0.92 con la verdadera) pero sube un desborde en el banco: queda como variante a afinar (ancho acotado a +-15 %, redondeo a medio punto). Por defecto sigue todo igual (`LEGERE_FUENTES=1` opt-in, ahora con abstencion y H2 solo midiendo via `AJUSTES`; el codigo por defecto no cambia).

## Fase 2c: tamano desde el ancho de las PALABRAS (maqueta, con o sin paquete)

Alcance: H1, H2 y H3 en banco 74 (incluye Omni) y 30 tickets. Sin medir: H4 con margenes solo en banco (m=0.02/0.05/0.1 dan lo mismo que sin margen, 7 desbordes), GT 172 completo (la corrida se cortó por tiempo), paneles 8 de 10 (sin 2 de GT justificado).

Codigo: `maqueta._ratio_palabras` y variante de trabajo de `_escala_de` (ajustes de medicion `pal`, `pal_up`, `pal_lim`, `pal_ink` en `fuentes_id.AJUSTES`; sin cambiar el defecto). Reproducir: `benchmark/fuentes/word_ab3.py` con `LEGERE_FUE3_BRAZOS` (brazos `u*`/`i*`/`h3*` van SIN paquete) y `word_medir3.py`, `word_boot3.py`.

Hallazgo: el Word de hoy sale 7-8 % MAS ESTRECHO que el original (sesgo medio -8.2 %, parte por la holgura de la caja OCR). Solo achicar (H2 literal, `pal_up=0`) EMPEORA: banco +0.78 pts (IC95 +0.51..+1.07). Por eso se probo permitir crecer hasta +x %.

Banco 74 (sin paquete, H3), error de ancho |medio| y bootstrap pareado contra hoy (8.52 %): `pal` por caja de palabra, crecer 20 %: -0.58 (-1.22..+0.04, no signif.), desbordes 6 = hoy; `pal_ink` (tinta del renglon menos huecos) crecer 10 %: -0.52 (-1.02..-0.06), desbordes 6; crecer 20 %: -0.86 (-1.57..-0.26) pero 7 desbordes (hoy 6); crecer 30 %: 7.43 %, 7 desbordes. Con paquete (H4, m 0.02): -0.86, 7 desbordes, igual que sin paquete: el paquete no aporta.
Tickets 30: hoy 11.38 %, desbordan 9; todos los brazos con palabras 11.6-12.5 %, 10-11 desbordes (peor), +0.3..+0.5 pts no signif.
Paneles (Omni 04, 02, foto 25, Omni 11, tickets 035, 222, cord 011, wr 259; en la carpeta de paneles de la corrida, sin versionar): Omni 04 el parrafo llena el ancho del original y no hay texto inventado; wr 222 titulos ("CREDIT SALE", "AUTH AMT") salen mas grandes y se parecen mas al original, pero el ticket sube una pagina; sin texto inventado ni contenido perdido visto.

**Veredicto: NO pasa la compuerta** (tickets: desbordes 11 > 9; con crecimiento que da mejora significativa en banco, 7 > 6 desbordes). H3 NO va por defecto; queda opt-in medido. Suite rapida: 4191 passed, 24 skipped.
Costo: sin diferencia medible (t por Word similar entre brazos).

## Fase 2d: autopsia de los desbordes y crecer solo hasta donde cabe (cierra la linea)

Alcance: la autopsia (paso 1) y H1/H2 (H3 «desbordes de hoy» solo diagnosticado, sin arreglo). Sin medir: GT 172/40 paginas, paneles de las 3 que mas cambian por banco (solo mirados omni_11 y los 4 de la autopsia, en tamano chico).

Codigo: `benchmark/fuentes/autopsia.py` (gen/medir; gancho que cuenta los renglones del original por parrafo y si la simulacion de cortes `_ajustar_renglones` los reproduce), `maqueta._parrafo_de_lineas` con ajuste `fit` (H1: si el corte simulado no reproduce el del original, baja el tamano de medio en medio punto hasta que lo haga; si no, vuelve a la logica de hoy) y `pal_min` (H2: el minimo de los renglones, no la mediana). Solo medicion: por defecto no cambia nada. Reproducir: `autopsia.py gen` con `LEGERE_FUE5_BRAZOS="h1=pal:1,pal_ink:1,pal_up:0.2,fit:1;h1m=...,pal_min:1"`, luego `word_medir3.py` y `word_boot3.py`.

**Autopsia.** Las fuentes NO son la causa de familia: LibreOffice usa Liberation Serif/Sans (Tinos/Arimo/Cousine, metrica compatible con Times/Arial/Courier); el ancho predicho por la maqueta y el real con esas caras coinciden a <0.5 % en prosa. Causas halladas (no todas las filas se pudieron casar con el PDF: texto de formulas y columnas; es una clasificacion de los desbordes que se inspeccionaron, no un conteo exhaustivo):
- (a) sustitucion de glifo: en omni_11 las filas de formulas usan simbolos (∑, ², raices) que Liberation no tiene y LO toma de DejaVu Sans, mas ancho: el segmento real mide +4.5 % sobre la maqueta (184 vs 176 pt) y su ultimo trozo pasa del margen (486 > 483 pt) y se parte. La maqueta no puede preverlo con la tabla de Times.
- (b) la maqueta ya predecia que no cabia: wr_222 (marco de 30 pt, texto de 196 pt, suelo de 4 pt), wr_035 (151 pt en 81), wr_214 (401 en 158, 4 pt). Ademas, `_ajustar_renglones` NO reproduce el corte del original en el 28 % de los parrafos de varios renglones HOY en el banco (85 de 299) y el 23 % en tickets (10 de 44): no es de H3, ya esta en hoy.
- (c) redondeo/tabuladores: en filas con tabulador (omni_11, tickets de columnas: wr_077, wr_202, wr_259, cord_00) el trozo anterior pasa del siguiente tope por 1-4 %; `_proteger_tabulado` acepta hasta 0.985 y el crecimiento de H3 (+0.5 a +3 pt) consume esa holgura.
- (d) en omni_15/16/20 y varios tickets el desborde es de UN renglon al pie de una pagina llena (otra linea partida o un renglon de mas); cualquier partido empuja una linea a la pagina 2, por eso H3 vuelve «mas fragil» al banco aunque el ancho medio mejore.

**Resultados** (hoy | H3 `i20` | H1 `h1` | H1+minimo `h1m`):
| | banco 74 | tickets 30 |
|---|---|---|
| desbordan | 6 / 7 / 7 / 6 | 9 / 11 / 10 / 10 |
| error de ancho | 8.53 / 7.49 / 7.59 / 7.79 | 11.36 / 11.64 / 11.70 / 12.30 |
| boot vs hoy (pts) | -0.86 (-1.50..-0.24) / -0.82 (-1.50..-0.22) / -0.63 (-1.34..-0.01) | +0.33 / +0.40 / +0.92 (-0.00..+1.89) |
Desbordes nuevos contra hoy: i20 omni_11, omni_20, wr_222, wr_035 (quita cord_00); h1 omni_11, omni_20, wr_222; h1m omni_11, wr_222. Ningun ticket sube de pagina por H1 salvo wr_222 (ya lo hacia i20). Costo: tiempo de escritura del Word en la corrida de 104 documentos 354.6 / 365.3 / 356.9 / 348.8 s (con carga): sin diferencia (<= 1.03x).

**Veredicto: NO pasa la compuerta.** H1 y H2 no bajan los desbordes de hoy (banco 7 y 6 contra 6; tickets 10 contra 9) porque el modelo de ajuste de la maqueta es el que falla (b) y los casos (a)/(c) no los ve; mejorar el ancho medio (-0.8 pts) cuesta fragilidad en paginas llenas. Por defecto sigue todo igual; `pal`, `pal_ink`, `fit` y `pal_min` quedan como ajustes de medicion. Linea cerrada. Suite rapida: 4190 passed, 24 skipped, 1 failed (`test_blas_carrera::test_python_m_de_otro_modulo_no_toca_el_entorno`: UnicodeDecodeError al leer la salida de un subproceso en esta consola cp1252, ajeno a la maqueta).

