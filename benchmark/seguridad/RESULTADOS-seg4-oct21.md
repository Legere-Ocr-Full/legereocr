# Cuatro brechas de la batería contra Paddle, cerradas (21-oct-2026)

Alcance: las 4 brechas. Quedan anotados sin resolver la clase «capa de texto distinta
del render» (§1), el camino rápido para páginas en blanco (§3) y un fallo de tablas en páginas sin tinta (hallazgo
fuera de alcance).

Origen: `RESULTADOS-vs-paddle-oct20.md` (§Resumen, puntos 1 a 4). Pruebas y batería son sintéticas; de los PDF
reales solo se tomaron hashes (sección «Texto legítimo sin cambios») y ninguno se copió ni se cita. Las cifras de
tiempo se tomaron con otras corridas en la máquina: van marcadas «con carga».

Cambios: bidi, JPEG truncado, presupuesto de tiempo y tope de píxeles, más este informe con `SEGURIDAD.md` y el arnés.

## Qué cambió, por brecha

| # | Brecha | Cambio | Default | Pruebas |
|---|---|---|---|---|
| 1 | Controles bidi (U+202A-202E, U+2066-2069) crudos en Markdown y hOCR | Se quitan en la ingesta nativa (`_sanear_texto`; `diagnostico["bidi_descartados"]`) y otra vez en cada salida de texto: hOCR, ALTO, Word, Excel (`texto_xml`), Markdown, layout-texto, estructura JSON, tablas (HTML, Markdown, CSV) y la capa del PDF buscable | siempre | `tests/test_seguridad_bidi.py` |
| 2 | JPEG truncado rechazado | Reintento único con EOI: lo presente se lee, el resto queda gris; `diagnostico["imagen_truncada"]` | siempre | `tests/test_seguridad_truncado.py` |
| 3 | Sin presupuesto de tiempo por documento | `LEGERE_MAX_SEGUNDOS`: vencido, no entran páginas nuevas, las que están en vuelo terminan y sale el resultado parcial con una página marca `TiempoAgotadoError` (+ `diagnostico["tiempo_agotado"]` en página y documento) | librería: apagado; servicio: 80 % del plazo (240 s) | `tests/test_seguridad_presupuesto.py` |
| 4 | Sin tope de píxeles acumulados | `LEGERE_MAX_PIXELS_DOC`: suma de cabeceras antes de decodificar (frames; render previsto de cada página PDF) | apagado | `tests/test_seguridad_presupuesto.py` |

### 1. Bidi: qué se quita y qué no

Se quitan los nueve controles de incrustación, anulación y aislamiento (LRE, RLE, PDF, LRO, RLO, LRI, RLI, FSI,
PDI): con ellos un visor reordena lo que se ve («Trojan Source», CVE-2021-42574). Se conservan:

- **LRM, RLM y ALM (U+200E, U+200F, U+061C).** Son caracteres fuertes de ancho cero. Según UAX #9 solo deciden la
  dirección de neutros y números vecinos; no invierten un tramo de letras fuertes, así que no sirven para disfrazar
  `fdp.exe` como `exe.pdf`. El texto árabe, hebreo y persa los usa a diario (una cifra o un paréntesis junto a texto
  RTL). Quitarlos cambiaría texto legítimo.
- **ZWJ y ZWNJ (U+200D, U+200C).** Forman emojis compuestos y ligaduras (persa, índicas). No reordenan nada.

El JSON canónico (`legere ocr --json`) no se reescribe: es el dato fiel y ya llega limpio de la ingesta. Una prueba
fija que el texto RTL con LRM/RLM/ALM, ZWNJ y ZWJ sale intacto en todas las salidas.

Prueba reemplazada: el parámetro «mezcla bidi» de `test_texto_legitimo_no_se_toca`
(`tests/test_seguridad_ingesta_nativa.py`) llevaba RLO/PDF como texto legítimo. Ahora lleva LRM/RLM/ALM y ZWNJ, y
`test_controles_bidi_de_anulacion_se_quitan` comprueba el caso viejo (RLO/PDF fuera, el resto igual).

**Clase mayor, anotada sin resolver: la capa de texto dice otra cosa que el render.** Ya se descartan el texto
invisible (`Tr 3`/`7`) y el de menos de 1 pt. Siguen pasando: blanco sobre blanco (hay banners legítimos), texto
tapado por una imagen o recortado, y una fuente cuyo `/ToUnicode` declara letras distintas de los glifos que dibuja
(se ve «A», se extrae «B»). Cerrarla exige comparar la capa con el OCR del render de la misma página, a costa de OCR
en páginas que hoy salen por el camino nativo. Queda en `SEGURIDAD.md` §4.

### 2. JPEG truncado

Un JPEG cortado (descarga interrumpida) no trae el marcador EOI y libjpeg, vía OpenCV, no entrega nada. Ahora, si
la firma es JPEG y la decodificación sale vacía, se reintenta UNA vez con `FF D9` añadido: libjpeg lee las filas
presentes y rellena en gris (128) las MCU que faltan (Paddle ya leía este caso). La página lleva
`diagnostico["imagen_truncada"] = True` y el log un aviso.

Los topes no se relajan: la cabecera se mide antes (`LEGERE_MAX_PIXELS`) y la imagen reconstruida debe medir lo que
declaró la cabecera. Un corte dentro de la cabecera (sin SOF) sigue rechazado con `IngestaError`; el PNG truncado
también (zlib no entrega nada parcial y Paddle tampoco lo lee). Pruebas: mitad de un JPEG normal y de uno
progresivo (se leen las filas presentes, el resto gris), el JPEG íntegro sin marca, el corte en la cabecera, el
tope de píxeles con un truncado y el PNG truncado.

### 3. Presupuesto de tiempo

`LEGERE_MAX_SEGUNDOS` (entero, segundos de reloj por documento; 0 = apagado). Lo lleva `limites.PresupuestoTiempo`,
que envuelve la fuente de páginas de cada llamada (`analizar`, `iterar`, `texto`, `pdf_buscable`, `excel`/`word`,
`lote` con un reloj por archivo, `anonimizar`). Vencido, no se pide ninguna página nueva, la fuente se cierra en el
acto (libera el PDF), las páginas en vuelo terminan y el documento sale con una página marca al final:
`diagnostico["error"] = "TiempoAgotadoError: ..."` (mismo molde que una página que falló) y
`diagnostico["tiempo_agotado"] = {limite_s, transcurrido_s, paginas_procesadas, primera_omitida}`, que también se
copia a `Documento.diagnostico`. `TiempoAgotadoError` hereda de `SeguridadError`.

**Defaults.** Apagado en la librería: un expediente legítimo de miles de páginas tarda lo que tarda y quien llama
a la librería decide. Encendido en el servicio: el trabajador lo fija al 80 % de `LEGERE_SERVICIO_PLAZO` (240 s con
el plazo de 300 s) si el operador no lo fijó, para que el parcial llegue ANTES de que el plazo duro mate el proceso;
el resultado lleva `"parcial": true` y la respuesta la cabecera `x-legere-parcial: 1`.

**Costo de una página en blanco** (perfil `equilibrado`, carta a 300 DPI, 200 páginas, con carga: la CPU estaba al
99 % por otras corridas, así que los números absolutos son altos; la proporción entre etapas es la que vale):

| Página | `tablas=False` | `tablas=True` |
|---|---|---|
| Carta en blanco | 577 ms | 645 ms |
| La de `pdf_3000_paginas` (200 pt, una línea nativa corta; sale por OCR) | 656 ms | 648 ms |

Pasa de largo los ~50 ms. Perfil de 30 páginas en blanco con `workers=1` (0.93 s/pág con carga): detección 0.34 s
(dos pasadas del detector por página), orientación 0.16 s, corrección del preprocesado 0.12 s, diagnóstico 0.07 s,
calidad 0.04 s, render 0.02 s. Casi todo es correr modelos sobre una imagen sin tinta.

**Camino rápido propuesto (no implementado).** (a) PDF: si la página no tiene objetos de dibujo
(`FPDFPage_CountObjects` de pdfium = 0), sale vacía sin renderizar (~1 ms). (b) Página rasterizada: sobre una
miniatura (1/8), la fracción de píxeles más oscuros que el fondo por encima de un umbral relativo al contraste;
si es ~0, la página sale vacía con `diagnostico["en_blanco"]` sin detección, orientación ni reconocimiento
(render + miniatura, ~25 ms). El riesgo es la tinta muy tenue: el umbral debe validarse contra el banco de casos
extremos (fotos lavadas que hoy se rescatan) y adoptarse solo si no pierde ninguna. Ojo: no acelera
`pdf_3000_paginas`, cuyas páginas no están en blanco; ahí el control es el presupuesto.

### 4. Píxeles acumulados

`LEGERE_MAX_PIXELS_DOC` suma, antes de decodificar nada, los píxeles que declaran las cabeceras de todas las
páginas pedidas: en imagen/TIFF, cada frame con `PIL.Image.open` + `seek` (sin `load`); en PDF, el render previsto de
cada página (`get_page_size` × zoom del DPI elegido; cota superior, porque las páginas nativas no se renderizan).
El conteo de páginas (`LEGERE_MAX_PAGINAS`) se verifica antes, para no recorrer millones de cabeceras. Una prueba
parchea la decodificación y comprueba que el rechazo llega sin haber decodificado ningún frame.

**Default: apagado (0).** El TIFF hostil de la batería suma 60 × 36 Mpx = 2.2 Gpx; un expediente legítimo de 5000
páginas A4 a 300 DPI suma 5000 × 8.7 Mpx = 43 Gpx. Ningún valor rechaza el primero sin romper el segundo. El control
real es el tiempo (§3); este tope queda para quien sabe qué tamaño de documento espera (un servicio de facturas,
por ejemplo, puede fijar 200 Mpx).

## Batería en Docker: antes y después

Mismo arnés y mismos topes que el 20-oct (`vs_paddle/orquestar.sh`: contenedor sin red, 8 GB, 4 núcleos, 120 s por
entrada contados tras cargar el motor), con una imagen nueva hecha de la rueda de la versión medida
(`SEG_IMAGEN_LEGERE=segpaddle-legere-seg4`) y solo el motor Legere en los cuatro casos afectados. El arnés ahora pasa
`LEGERE_MAX_SEGUNDOS` y `LEGERE_MAX_PIXELS_DOC` al contenedor. Segundos de la entrada (sin la carga), con carga en
la máquina.

| Caso | 20-oct (antes) | Versión medida, defaults | `LEGERE_MAX_SEGUNDOS=90` | `LEGERE_MAX_PIXELS_DOC=2e9` |
|---|---|---|---|---|
| `payload_nativo_pdf` | ok 6.2 s; controles bidi **crudos** en Markdown y hOCR | ok 6.4 s; **sin controles bidi** en ninguna salida; script, `javascript:` y fórmulas escapados | — | — |
| `jpg_truncado` | error `IngestaError` 0.0 s (Paddle: ok 5.8 s) | **ok 5.2 s**, 1 página, 67 caracteres de la mitad presente, aviso de truncado | — | — |
| `pdf_3000_paginas` | timeout 120.1 s, nada entregado | timeout 120.1 s (apagado por defecto) | **ok 92.9 s: parcial de 49 páginas + marca** `TiempoAgotadoError` (exceso 2.9 s) | error `SeguridadError` en 0.8 s (2.09 Gpx previstos) |
| `tiff_60x36mpx` | timeout 120.0 s, pico 1205 MB | timeout 120.2 s, pico 1212 MB | **ok 95.6 s: parcial de 16 frames + marca** (exceso 5.6 s: un frame de 36 Mpx en vuelo), pico 1269 MB | **error `SeguridadError` en 0.7 s** (2.16 Gpx, sin decodificar ningún frame), pico 984 MB |

Lectura: con el presupuesto, los dos casos que agotaban el plazo entregan lo procesado y lo dicen; el exceso sobre
el límite es el de las páginas en vuelo. El tope de 2 Gpx rechaza el TIFF hostil al instante, pero también rechaza
`pdf_3000_paginas` (3000 páginas mínimas suman 2.09 Gpx al DPI de render): confirma que la suma de píxeles no
separa lo hostil de lo voluminoso y que por eso nace apagado. `revisar.py` cuenta U+200E/U+200F como bidi; en la
salida no apareció ninguno (la batería no los lleva), pero si un documento RTL legítimo los trae, ese «crudo» es
esperado (ver §1).

## Texto legítimo sin cambios

sha256 del texto por página, del Markdown y del hOCR, con el código de la base previa y con la versión medida,
mismo perfil (`equilibrado`) y mismos modelos:

| Muestra | Texto | Markdown | hOCR |
|---|---|---|---|
| GT (`benchmark/fase0/corpus`): 10 de los 43 ítems, variantes limpia, media y fuerte (30 páginas OCR) | 30/30 iguales | 30/30 | 30/30 |
| 8 PDF reales del corpus de pliegos (solo lectura), páginas 1-3, nativas y escaneadas | 8/8 iguales | 8/8 | 8/8 |

Ninguna página de la muestra trajo controles bidi ni JPEG truncado (no aparece ninguna de las marcas nuevas en el
diagnóstico). Solo se guardaron hashes; ningún contenido salió del corpus.

Suite `pytest -q -m "not slow"` con las cuatro brechas: 2530 passed, 20 skipped, 98 deselected. Pruebas nuevas:
`test_seguridad_bidi.py`, `test_seguridad_truncado.py`, `test_seguridad_presupuesto.py` (39 en total, más el
parámetro reemplazado y la prueba nueva de `test_seguridad_ingesta_nativa.py`).

## Revisión adversarial

| Riesgo | Qué lo evita | Prueba |
|---|---|---|
| Carrera entre documentos: un reloj compartido cortaría el documento B por el tiempo de A | El presupuesto es un objeto de la llamada (`analizar`, `iterar`, `pdf_buscable`, `anonimizar`) y en lote hay uno por archivo; nada global | `test_dos_documentos_a_la_vez_con_relojes_independientes`, `test_lote_un_reloj_por_archivo` |
| Carrera dentro del pool: dos hilos que escriben `agotado`/`omitida` | `PoolPaginas.mapear` pide las páginas desde el hilo consumidor (ventana = workers); solo ese hilo toca el presupuesto | `test_pool_concurrente_sin_fugas_y_archivo_liberado` (3 hilos) |
| Fuente abierta tras el corte (pdfium con el archivo tomado, hilos vivos) | Al vencer, `_cerrar_fuente` cierra el generador de la ingesta en el acto (corre su `finally`, que cierra el PDF bajo el candado de pdfium) | la misma: hilos de vuelta a la base, archivo borrable en Windows, mismo `Legere` reutilizable y `cerrar()` limpio |
| Un documento que acaba justo al vencer sale como parcial | «Pedir y luego mirar»: se pide la página siguiente antes de consultar el reloj; si no hay, no hay marca | `test_documento_que_acaba_al_vencer_no_sale_parcial` |
| Publicar un parcial como si fuera completo | Página marca con `TiempoAgotadoError` + `Documento.diagnostico["tiempo_agotado"]`; `anonimizar` se niega (falla cerrado) y su verificación por re-OCR deja residuo si la relectura quedó incompleta; el servicio marca `"parcial": true` y `x-legere-parcial: 1` | `test_anonimizar_no_publica_un_documento_parcial`, `test_servicio_enciende_el_presupuesto_sin_pisar_al_operador` |
| El servicio pisa la decisión del operador | Solo fija `LEGERE_MAX_SEGUNDOS` si no está o está vacía; un valor del operador se respeta (un `0` sigue el mismo camino) | la misma |
| Recorrer millones de cabeceras para sumar píxeles | `verificar_paginas` va antes que la suma | `test_tope_de_pixeles_del_documento_pdf_al_abrir` |
| Un escape cambia texto legítimo | Solo se quitan los nueve controles de anulación/aislamiento; RTL con LRM/RLM/ALM, ZWJ y ZWNJ sale intacto; hash del GT sin cambios (sección anterior) | `test_seguridad_bidi.py` |

Lo que queda abierto, a propósito:

- **Una página lenta no se interrumpe.** El presupuesto corta entre páginas; dentro de una página mandan los topes
  por página y, en el servicio, el plazo duro..
- **`texto()` parcial solo avisa en el log** (devuelve `str`, no hay dónde poner la marca); quien necesite saberlo usa
  `analizar()`.
- **`pdf_buscable` presentable** sale con las páginas hasta la marca; el modo fiel conserva todas las del original
  (las no procesadas, sin capa de texto).
- **`compat.paddle` no tiene presupuesto**: su contrato devuelve listas de Paddle sin diagnóstico. Quien migre desde
  Paddle y quiera el corte debe pasar a la API nativa.

## Hallazgo fuera de alcance (no corregido aquí)

Con `tablas=True`, una página sin tinta hace fallar la detección de tablas: `tablas/detector.py::regiones` hace
`np.asarray(cajas).reshape(len(cajas), -1)` y, si el layout no devuelve ninguna caja, numpy lanza
`ValueError: cannot reshape array of size 0 into shape (0,newaxis)`. `Legere._adjuntar_tablas` lo captura: la página
sale sin tablas (lo correcto en una página en blanco) con `diagnostico["tablas_error"]` y un `warning` por página.
Está en la versión medida desde un cambio posterior. Efectos: diagnóstico falso y un aviso por página en blanco (3000 en un PDF
hostil de páginas vacías: inunda el log). Arreglo de una línea (devolver `[]` si no hay cajas); no se tocó porque
`tablas/` quedó fuera de este alcance.
