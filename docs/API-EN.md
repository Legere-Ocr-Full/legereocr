# API pública en inglés (Python, CLI, HTTP y MCP)

Todo nombre en español **sigue funcionando para siempre, sin avisos de obsolescencia**: la API en inglés solo
AÑADE sinónimos. Hay consumidores en producción con los nombres actuales y `legereocr/tipos.py` es contrato
congelado. La fuente única de verdad es `legereocr/_ingles.py` (esta página se generó de allí); un test de
completitud (`tests/test_api_ingles_completitud.py`) recorre `Legere` y los tipos por introspección y falla si
algo público no tiene su nombre en inglés.

```python
from legereocr import Legere, Document, to_dict

with Legere(profile="balanced", lang="es") as ocr:          # = Legere(perfil="equilibrado", idioma="es")
    doc = ocr.analyze("scan.pdf", pages=slice(0, 3), tables=True)
    print(doc.pages[0].lines[0].text, doc.pages[0].lines[0].confidence)
    ocr.searchable_pdf("scan.pdf", "out.pdf")
    data = to_dict(doc, keys="en")                           # JSON con claves en inglés (opt-in)
```

## Reglas

- **Métodos de `Legere`**: cada uno en inglés tiene firma explícita (a la vista de IDE y analizadores estáticos),
  docstring en inglés y delega en el método español (`legereocr/_ingles_api.py`). Los métodos españoles no se tocaron:
  el cuerpo vive en `legereocr.api._LegereNucleo` y `Legere` es `class Legere(LegereEn, _LegereNucleo)`.
- **El constructor** no cambia de nombre: además de los parámetros españoles (posicionales, como siempre) acepta
  los ingleses por palabra clave (`Legere(profile=..., lang=..., models_dir=..., domain=...)`). Pasar los DOS
  nombres del mismo parámetro lanza `TypeError`.
- **`docx` y `xlsx`** (en español `word` y `excel`): llevan el nombre del formato, como `markdown`, `hocr` y
  `alto`, y no chocan con la clase `Word`. `word` y `excel` son solo españoles (siguen valiendo, sin cambios).
- **`profile`, `domain` y `lang`** son descriptores de solo lectura SIN datos: una subclase puede asignar
  `self.profile = ...` y la asignación sombrea el alias.
- **`**overrides` del constructor**: los campos de `Perfil` se aceptan con su nombre inglés (tabla abajo); el
  español sigue valiendo y los dos a la vez dan `TypeError`.
- **Perfiles**: `light` = `minimo`, `balanced` = `equilibrado`, `accurate` = `maximo`, más `auto`. Valen en el
  parámetro y en `resolver_perfil`. Lo que se reporta (`Perfil.nombre`) sigue siendo el nombre español.
  `minimo` es el perfil de pocos recursos (equipos con < 6 GB de RAM), no «el rápido»: por eso `light` y no `fast`
  (la velocidad extra es el extra `[rapido]`, OpenVINO, que no es un perfil).
- **Valores de `mode`** de los PDF: `faithful` = `fiel` (`presentable` es igual en los dos idiomas).
- **Tipos**: `Document` es **la misma clase** que `Documento` (no una subclase). Los alias de campo son `property`
  con getter y setter definidas en mixins base (`legereocr/_ingles_tipos.py`, generado por
  `scripts/generar_ingles_tipos.py`) SIN anotaciones de clase: `dataclasses.fields()`, `asdict()`, la igualdad,
  pickle y `copy` dan exactamente lo mismo que antes (test `tests/test_api_ingles_tipos.py`). Los constructores
  siguen recibiendo los nombres españoles. `Block.text()` es método, como `Bloque.texto()`.
- **Excepciones**: alias que son el MISMO objeto clase; `except` funciona con cualquiera de los dos nombres.
- **JSON**: `legereocr.to_dict(obj, keys="en")` traduce las claves de la ESTRUCTURA (campos de los dataclass). Los
  dicts libres (`diagnostico`, `calidad`, `verificacion`, `registros`) conservan sus claves: son datos (p. ej. los
  encabezados de una tabla). `keys="es"` (defecto) equivale exactamente a `dataclasses.asdict`;
  `legereocr._ingles.claves_a_espanol(datos, "Documento")` hace el camino inverso. Por defecto TODO sigue igual.
- **`legereocr.salidas`**: las funciones con `doc` como único parámetro son alias del mismo objeto
  (`structure`, `layout_text`, `translatable_segments`); el resto son envoltorios con parámetros en inglés.
  `from legereocr.salidas import pdf_buscable` da la FUNCIÓN (no el módulo), igual que `searchable_pdf`.

## Métodos y propiedades de `Legere`

| Español | English |
|---|---|
| `analizar` | `analyze` |
| `analizar_lote` | `analyze_batch` |
| `iterar` | `iter_pages` |
| `iterar_lote` | `iter_batch` |
| `texto` | `text` |
| `mejorar` | `enhance` |
| `cerrar` | `close` |
| `pdf_buscable` | `searchable_pdf` |
| `pdf_transcrito` | `transcribed_pdf` |
| `word` | `docx` |
| `svg` | `vector_svg` (`modo` → `mode`, `niveles` → `levels`, `relleno` → `fill`, `calibrar_nivel` → `calibrate_level`, `ruido` → `noise`, `reducir` → `reduce`) |
| `pdf_vectorial` | `vector_pdf` |
| `excel` | `xlsx` |
| `segmentos` | `segments` |
| `reinsertar` | `reinsert` |
| `traducir` | `translate` (`a` → `target_lang`, `de` → `source_lang`, `glosario` → `glossary`, `modelos_traduccion` → `translation_models_dir`). `glossary` takes a `{source: target}` dict or the opt-in string `"domain"` (also `"dominio"`: the domain's glossary, needs `domain=`); the domain glossary never enters on its own |
| `partir_lote` | `split_batch` |
| `comparar` | `compare` |
| `ubicar` | `locate` |
| `ubicar_lote` | `locate_batch` |
| `anonimizar` | `anonymize` |
| `manifiesto` | `manifest` |
| `leer_grafico` | `read_chart` |
| `perfil` | `profile` |
| `dominio` | `domain` |
| `idioma` | `lang` |
| `__enter__` | `__enter__` |
| `__exit__` | `__exit__` |


## Parámetros (un único glosario, igual en todos los métodos)

| Español | English |
|---|---|
| `ruta` | `path` |
| `rutas` | `paths` |
| `salida` | `output` |
| `salidas` | `outputs` |
| `paginas` | `pages` |
| `pagina` | `page` |
| `tablas` | `tables` |
| `umbral` | `threshold` |
| `idioma` | `lang` |
| `perfil` | `profile` |
| `modelos_dir` | `models_dir` |
| `dominio` | `domain` |
| `codigos` | `barcodes` |
| `casillas` | `checkboxes` |
| `sellos` | `stamps` |
| `firmas_visuales` | `visual_signatures` |
| `rotulos_firma` | `signature_labels` |
| `traducciones` | `translations` |
| `documento` | `document` |
| `imagen` | `image` |
| `tipo` | `kind` |
| `password` | `password` |
| `hotwords` | `hotwords` |
| `vlm` | `vlm` |
| `relaciones` | `relations` |
| `formulas` | `formulas` |
| `regiones` | `regions` |
| `graficos` | `charts` |
| `modo` | `mode` |
| `mrc_lite` | `mrc_lite` |
| `pdfa` | `pdfa` |
| `indice` | `bookmarks` |
| `conservar_cifrado` | `keep_encryption` |
| `indice_layout` | `layout_index` |
| `figuras` | `figures` |
| `formato` | `format` |
| `a` | `a` |
| `b` | `b` |
| `password_a` | `password_a` |
| `password_b` | `password_b` |
| `valor` | `value` |
| `extraccion` | `extraction` |
| `valores` | `values` |
| `anclajes` | `anchors` |
| `cajas` | `boxes` |
| `detectores` | `detectors` |
| `reocr` | `reocr` |
| `exigir_verificacion` | `require_verification` |
| `opciones` | `options` |
| `origen` | `source` |
| `destino` | `destination` |
| `parametros` | `parameters` |
| `rutas_absolutas` | `absolute_paths` |
| `clave` | `key` |


## Clases

| Español | English |
|---|---|
| `Documento` | `Document` |
| `Pagina` | `Page` |
| `Linea` | `Line` |
| `Palabra` | `Word` |
| `Bloque` | `Block` |
| `Campo` | `Field` |
| `Formula` | `Formula` |
| `Transformacion` | `Transform` |
| `ResultadoLote` | `BatchResult` |
| `Tabla` | `Table` |
| `Celda` | `Cell` |
| `Figura` | `Figure` |


## Excepciones (mismo objeto clase)

| Español | English |
|---|---|
| `ModelosFaltantesError` | `MissingModelsError` |
| `IngestaError` | `IngestError` |
| `PdfCifradoError` | `EncryptedPdfError` |
| `SeguridadError` | `SecurityError` |
| `LegereCerradoError` | `LegereClosedError` |


## Perfiles

| English | Español |
|---|---|
| `light` | `minimo` |
| `balanced` | `equilibrado` |
| `accurate` | `maximo` |
| `auto` | `auto` |


## Campos de los tipos públicos

Lo que no figura (`latex`, `formulas`, `invertible`, `error`, `rowspan`, `colspan`, `region`, `ok`, `html`, `markdown`, `csv`) se llama igual en los dos idiomas.


### `Palabra` / `Word`

| Español | English |
|---|---|
| `texto` | `text` |
| `caja` | `box` |
| `confianza` | `confidence` |


### `Linea` / `Line`

| Español | English |
|---|---|
| `texto` | `text` |
| `caja` | `box` |
| `confianza` | `confidence` |
| `palabras` | `words` |
| `orden` | `reading_order` |


### `Bloque` / `Block`

| Español | English |
|---|---|
| `tipo` | `kind` |
| `caja` | `box` |
| `lineas` | `lines` |


Método: `texto()` / `text()`


### `Campo` / `Field`

| Español | English |
|---|---|
| `etiqueta` | `label` |
| `valor` | `value` |
| `caja_etiqueta` | `label_box` |
| `caja_valor` | `value_box` |
| `confianza` | `confidence` |
| `tipo` | `kind` |
| `valido` | `valid` |
| `corregido` | `corrected` |
| `valor_original` | `original_value` |


### `Formula` / `Formula`

| Español | English |
|---|---|
| `caja` | `box` |
| `confianza` | `confidence` |
| `origen` | `origin` |


### `Transformacion` / `Transform`

| Español | English |
|---|---|
| `rotacion` | `rotation` |
| `deskew_grados` | `deskew_degrees` |
| `escala` | `scale` |


### `Pagina` / `Page`

| Español | English |
|---|---|
| `indice` | `index` |
| `ancho` | `width` |
| `alto` | `height` |
| `lineas` | `lines` |
| `transformacion` | `transform` |
| `origen_texto` | `text_origin` |
| `diagnostico` | `diagnostics` |
| `tiempo_ms` | `elapsed_ms` |
| `bloques` | `blocks` |
| `campos` | `fields` |
| `calidad` | `quality` |
| `idioma_detectado` | `detected_lang` |


Atributos que el pipeline asigna a la página al pedirlos (no son campos: no entran en `asdict` ni en `to_dict`):
`tablas`/`tables` (`tables=True`), `figuras`/`figures`, `regiones`/`regions` y `graficos`/`charts`. Leerlos sin haberlos
pedido lanza `AttributeError`, igual que en español.


### `Documento` / `Document`

| Español | English |
|---|---|
| `paginas` | `pages` |
| `ruta` | `path` |
| `version_pipeline` | `pipeline_version` |
| `diagnostico` | `diagnostics` |


### `ResultadoLote` / `BatchResult`

| Español | English |
|---|---|
| `ruta` | `path` |
| `documento` | `document` |


### `Celda` / `Cell`

| Español | English |
|---|---|
| `fila` | `row` |
| `columna` | `column` |
| `caja` | `box` |
| `texto` | `text` |
| `confianza` | `confidence` |
| `conf_estructura` | `structure_confidence` |
| `conf_ocr` | `ocr_confidence` |
| `es_encabezado` | `is_header` |


### `Figura` / `Figure`

| Español | English |
|---|---|
| `clase` | `category` |
| `confianza` | `confidence` |
| `caja` | `box` |


### `Tabla` / `Table`

| Español | English |
|---|---|
| `confianza_region` | `region_confidence` |
| `n_filas` | `n_rows` |
| `n_columnas` | `n_columns` |
| `celdas` | `cells` |
| `encabezados` | `headers` |
| `registros` | `records` |
| `dudosa` | `uncertain` |
| `motivo_dudosa` | `uncertain_reason` |
| `verificacion` | `verification` |


## Overrides del constructor (campos de `Perfil`)

| Español | English |
|---|---|
| `nombre` | `name` |
| `det_modelo` | `det_model` |
| `rec_modelo` | `rec_model` |
| `int8` | `int8` |
| `workers` | `workers` |
| `intra_op` | `intra_op` |
| `rec_batch` | `rec_batch` |
| `cv2_hilos` | `cv2_threads` |
| `arena` | `arena` |
| `det_limite_lado` | `det_side_limit` |
| `tiling` | `tiling` |
| `spinning` | `spinning` |
| `rec_conc` | `rec_conc` |
| `arena_rec` | `arena_rec` |
| `umbral_confianza` | `confidence_threshold` |
| `motor` | `engine` |
| `dispositivo` | `device` |
| `det_dpi_min` | `det_min_dpi` |
| `det_score_modo` | `det_score_mode` |
| `det_umbral_caja` | `det_box_threshold` |
| `rec_int8` | `rec_int8` |
| `escalar` | `upscale` |
| `escalar_umbral` | `upscale_threshold` |
| `escalar_eleccion` | `upscale_choice` |
| `escalar_modo` | `upscale_mode` |
| `escalar_compuerta` | `upscale_gate` |
| `escalar_solape` | `upscale_overlap` |
| `escalar_banda` | `upscale_band` |
| `det_int8` | `det_int8` |
| `reocr` | `reocr` |
| `nivel2` | `level2` |
| `beam` | `beam` |
| `lm_ruta` | `lm_path` |
| `lm_unigramas` | `lm_unigrams` |


## Funciones de `legereocr.salidas`

| Español | English |
|---|---|
| `alto` | `alto` |
| `documento_a_word` | `document_to_docx` |
| `escribir_libro` | `write_workbook` |
| `estructura` | `structure` |
| `hocr` | `hocr` |
| `layout_texto` | `layout_text` |
| `markdown` | `markdown` |
| `pdf_buscable` | `searchable_pdf` |
| `pdf_transcrito` | `transcribed_pdf` |
| `reinsertar` | `reinsert` |
| `segmentos_traducibles` | `translatable_segments` |
| `tablas_a_excel` | `tables_to_excel` |
| `verificar_traduccion` | `verify_translation` |


## CLI, servicio HTTP y MCP

Misma regla que en Python: las **entradas** (subcomandos, opciones, rutas, parámetros, campos de cuerpo,
herramientas y argumentos MCP) valen en los dos idiomas para siempre; las **salidas visibles por máquinas** (claves
de JSON, nombres de herramientas MCP) siguen en español por defecto y el inglés es opt-in. Solo se traducen CLAVES:
los valores (estados como `exacto`, códigos de error, motivos) y los mensajes de error siguen en español, y las
claves libres del usuario (p. ej. `valor[0]` en `resultados`, encabezados de tabla) no se tocan. Las claves del
manifiesto no se traducen (`verify` comprueba su hash). Los nombres de variables de entorno `LEGERE_*` no cambian.
La fuente única es `legereocr/_ingles.py`; `tests/test_api_ingles_b.py` falla si algo queda sin mapear.

### CLI

El nombre en inglés es el principal y el español es alias (`legere text x.pdf` = `legere texto x.pdf`). Cada opción
larga lleva ambos nombres en el MISMO argumento (mismo `dest` de siempre). La ayuda (`--help`) está en inglés.
`--json-keys en|es` (por defecto `es`; alias `--json-claves`) está en todo comando que emite JSON: `ocr`, `batch`,
`structure`, `segments`, `tables --json`, `locate`, `verify`, `anonymize`, `split`, `compare`. Un JSON escrito con
claves en inglés se acepta de vuelta como entrada de `locate`, `anonymize`, `compare`, `reinsert` y del cargador de
documentos.

| Español | English |
|---|---|
| `info` | `info` |
| `texto` | `text` |
| `ocr` | `ocr` |
| `lote` | `batch` |
| `pdf` | `pdf` |
| `layout` | `layout` |
| `markdown` | `markdown` |
| `estructura` | `structure` |
| `hocr` | `hocr` |
| `alto` | `alto` |
| `tablas` | `tables` |
| `excel` | `xlsx` |
| `word` | `docx` |
| `segmentos` | `segments` |
| `reinsertar` | `reinsert` |
| `mejorar` | `enhance` |
| `traducir` | `translate` |
| `cortes` | `split` |
| `comparar` | `compare` |
| `ubicar` | `locate` |
| `verificar` | `verify` |
| `anonimizar` | `anonymize` |

Opciones largas (el nombre español sigue válido en el mismo argumento):

| Español | English |
|---|---|
| `--a` | `--target-lang` |
| `--anclajes` | `--anchors` |
| `--base` | `--base` |
| `--beam` | `--beam` |
| `--caja` | `--box` |
| `--casillas` | `--checkboxes` |
| `--clave` | `--key` |
| `--codigos` | `--barcodes` |
| `--cola` | `--queue` |
| `--conservar-fallida` | `--keep-failed` |
| `--csv` | `--csv` |
| `--de` | `--source-lang` |
| `--descifrar` | `--decrypt` |
| `--detector` | `--detector` |
| `--documento` | `--document` |
| `--dominio` | `--domain` |
| `--dpi` | `--dpi` |
| `--extraccion` | `--extraction` |
| `--firmas-visuales` | `--visual-signatures` |
| `--formulas` | `--formulas` |
| `--glosario` | `--glossary` |
| `--glosario-legal` | `--legal-glossary` |
| `--host` | `--host` |
| `--html` | `--html` |
| `--idioma` | `--lang` |
| `--indice-layout` | `--layout-index` |
| `--informe` | `--report` |
| `--json` | `--json` |
| `--json-claves` | `--json-keys` |
| `--manifiesto` | `--manifest` |
| `--manifiesto-clave` | `--manifest-key` |
| `--manifiesto-rutas` | `--manifest-paths` |
| `--md` | `--md` |
| `--modelos` | `--models` |
| `--modelos-traduccion` | `--translation-models` |
| `--modo` | `--mode` |
| `--mrc` | `--mrc` |
| `--origen` | `--source` |
| `--pagina` | `--page` |
| `--paginas` | `--pages` |
| `--password` | `--password` |
| `--pdfa` | `--pdfa` |
| `--perfil` | `--profile` |
| `--plazo` | `--timeout` |
| `--precision` | `--precision` |
| `--presentable` | `--presentable` |
| `--puerto` | `--port` |
| `--raiz` | `--root` |
| `--reducir` | `--reduce` |
| `--relleno` | `--fill` |
| `--resumen` | `--summary` |
| `--ruido` | `--noise` |
| `--salida` | `--output` |
| `--sellos` | `--stamps` |
| `--sin-figuras` | `--without-figures` |
| `--sin-marginales` | `--without-margins` |
| `--sin-reocr` | `--no-reocr` |
| `--tablas` | `--tables` |
| `--texto` | `--text` |
| `--tipo` | `--kind` |
| `--trabajadores` | `--workers` |
| `--transcrito` | `--transcribed` |
| `--umbral` | `--threshold` |
| `--valor` | `--value` |
| `--valores` | `--values` |
| `--verbose` | `--verbose` |
| `--version` | `--version` |
| `--vlm` | `--vlm` |

Valores: `--profile light|balanced|accurate|auto`; `--mode faithful|presentable`; `--fill black|white`;
`--kind text|number|date|code`; `--detector all` ({`todos`}). Los valores en español siguen válidos.

Servicio y MCP en línea de comandos (`python -m legereocr.servicio`, `python -m legereocr.servicio.mcp_stdio`):
`--port`, `--workers`, `--queue`, `--timeout`, `--root`, `--profile`, `--models`.

### Servicio HTTP

Cada ruta existe con su nombre en inglés y atiende al MISMO manejador (token, host, tasa, límites e idempotencia
idénticos; la idempotencia se calcula sobre la petición ya normalizada, así que `?kind=ocr` y `?tipo=ocr` con la
misma clave son la misma petición).

| Español | English |
|---|---|
| `/salud` | `/health` |
| `/metricas` | `/metrics` |
| `/v1/trabajos` | `/v1/jobs` |
| `/v1/trabajos/{id}` | `/v1/jobs/{id}` |
| `/v1/trabajos/{id}/resultado` | `/v1/jobs/{id}/result` |
| `/v1/sincrono/{tipo}` | `/v1/sync/{kind}` |
| `/v1/lotes` | `/v1/batches` |
| `/v1/lotes/{id}` | `/v1/batches/{id}` |

Parámetros de consulta (y `parameters` de un lote):

| Español | English |
|---|---|
| `modo` | `mode` |
| `nombre` | `name` |
| `paginas` | `pages` |
| `tablas` | `tables` |
| `tipo` | `kind` |
| `tipo_valor` | `value_kind` |
| `transcrito` | `transcribed` |
| `umbral` | `threshold` |
| `valor` | `value` |

Campos del cuerpo JSON de un lote:

| Español | English |
|---|---|
| `tipo` | `kind` |
| `documentos` | `documents` |
| `contenido` | `content` |
| `nombre` | `name` |
| `parametros` | `parameters` |

Valores de `kind` (tipo de trabajo): `texto`/`text`, `ocr`/`ocr`, `estructura`/`structure`, `markdown`/`markdown`, `pdf`/`pdf`, `word`/`docx`, `excel`/`xlsx`, `ubicar`/`locate`.
Si llegan los dos nombres de un mismo parámetro o campo, la respuesta es **400** con código `parametro_duplicado`.

**Claves de respuesta en inglés (un único mecanismo):** cabecera `X-Legere-Keys: en` (`es` = defecto; otro valor,
400 `parametro_invalido`, salvo en `/health` y `/metrics`, que no validan la cabecera: solo `en` las cambia). Con `en` se traducen las claves de las vistas de trabajo y lote, de los errores
(`error.code`, `error.message`), de `/health`, de los resultados JSON (`application/json`) y los enlaces
(`links`, `location`) apuntan a las rutas en inglés. No cambia el cuerpo de las peticiones ni la idempotencia.

### MCP

`tools/call` acepta siempre los nombres de herramienta y de argumento en inglés. `tools/list` sale en español
(sin cambios) salvo con `LEGERE_MCP_IDIOMA=en`, que lo lista en inglés y traduce además las claves del resultado de
`locate`. Pasar los dos nombres de un argumento es un error de argumentos (`-32602`).

| Español | English |
|---|---|
| `ocr` | `ocr` |
| `markdown` | `markdown` |
| `ubicar` | `locate` |

Argumentos:

| Español | English |
|---|---|
| `paginas` | `pages` |
| `ruta` | `path` |
| `tablas` | `tables` |
| `tipo` | `kind` |
| `umbral` | `threshold` |
| `valor` | `value` |

## Glosario de la jerga sin traducir

Nombres de campos de `Perfil` / overrides que se quedan como están:

| Nombre | Qué es |
|---|---|
| `rec_conc` | Reconocimientos (rec) que corren a la vez: concurrencia del reconocedor. |
| `intra_op` | Hilos que ONNX Runtime usa DENTRO de cada operador (paralelismo intra-operador). |
| `arena_rec` | Arena de memoria de ONNX Runtime para el reconocedor (por defecto apagada: gasta mucha RAM). |
| `det_*` | Parámetros de la detección de texto (DBNet): `det_model`, `det_side_limit`, `det_box_threshold`... |
| `rec_*` | Parámetros del reconocimiento (CTC): `rec_model`, `rec_batch`, `rec_int8`... |

## Lo que aún no tiene nombre en inglés

- Sin traducir: nombres de variables `LEGERE_*`, mensajes de
  error, valores de estado/códigos y claves del manifiesto.
- Los **mensajes de error y los logs** siguen en español por ahora; también el código interno y los docstrings
  internos. Los valores de `modo` de otras funciones, y el parámetro `opciones` de `salidas.markdown`, no tienen
  versión inglesa todavía.
- Los campos de `Perfil` (lo que devuelve `ocr.profile`) conservan sus nombres españoles: solo los `overrides` del
  constructor tienen versión inglesa. Los tipos de segundo nivel (`Comparacion`, `PropuestaLote`, `Grafico`,
  `Segmento`, `ResultadoAnonimizacion`...) tampoco tienen alias de campo aún.
- Las claves de los dicts libres (`diagnostico`, `calidad`, `verificacion`) no se traducen en `to_dict`.
- Lo que se añada a `Legere` o a los tipos hace fallar el test de completitud hasta que se mapee en
  `legereocr/_ingles.py` (y, para campos, se regenere el mixin con `python scripts/generar_ingles_tipos.py`).
  `traducir` ya está mapeado (`translate`); `PARAMETROS_POR_METODO` resuelve los parámetros que cambian de
  sentido según el método (`a` es la versión «a» en `comparar` y el idioma de destino en `traducir`).
