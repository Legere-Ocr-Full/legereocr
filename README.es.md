<div align="center">

<img src=".github/assets/logo.svg" alt="LegereOCR logo" width="112">

# LegereOCR

**OCR preciso para escaneos reales, en CPU: sin GPU y sin nube.**

[![Licencia: Apache-2.0](https://img.shields.io/badge/licencia-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10-3.14](https://img.shields.io/badge/python-3.10%20a%203.14-blue.svg)](#instalación)
[![Versión 0.3.2](https://img.shields.io/badge/versi%C3%B3n-0.3.2-informational.svg)](CHANGELOG.md)
[![Corre en CPU, sin GPU](https://img.shields.io/badge/corre%20en-CPU%2C%20sin%20GPU-brightgreen.svg)](#perfiles-y-hardware)

[Instalación](#instalación) · [Uso](#uso) · [Míralo en acción](#míralo-en-acción) · [Cifras clave](#cifras-clave) · [Documentación](#documentación) · [English](README.md)

</div>

<img src=".github/assets/showcase-photo-es.jpg" alt="Foto de celular de una factura junto a la página que LegereOCR aplanó y limpió, con cada línea detectada en un recuadro; 0 letras o dígitos mal leídos, 1.3 s por página en CPU" width="100%">

> *Legere* — latín: **leer**.

<!-- mcp-name: io.github.Legere-Ocr-Full/legere-mcp -->

**Librería de propósito general para hacer legible cualquier documento escaneado, en CPU: OCR PP-OCRv5/v6 sobre ONNX Runtime u OpenVINO (sin PaddlePaddle; el motor opcional Tesela es más rápido), mejora de imagen, salidas estructuradas para LLMs, PDF buscable, Word y Excel.**

**Para desarrolladores y equipos que necesitan leer documentos escaneados (contratos, facturas, formularios, fotos) sin GPU
ni servicio en la nube:** un solo `pip install`, texto preciso con posiciones y salidas listas para LLM, PDF buscable, Word y
Excel. Corre en CPU, maneja los escaneos degradados mejor que el propio PaddleOCR y trabaja sin conexión una vez descargados
los modelos.

Ejemplo mínimo (tras los pasos de [instalación](#instalación); ejecútelo desde la carpeta que contiene `modelos/`).
Baja una muestra real, una foto sintética de una factura tomada con el celular, y la lee:

```bash
curl -L -O https://raw.githubusercontent.com/Legere-Ocr-Full/legereocr/main/ejemplos/factura_foto.jpg
```

PowerShell (Windows): `curl.exe -L -O https://raw.githubusercontent.com/Legere-Ocr-Full/legereocr/main/ejemplos/factura_foto.jpg`

```python
from legereocr import Legere

with Legere() as ocr:
    print(ocr.texto("factura_foto.jpg"))    # o cualquier imagen o PDF suyo
```

**Frente a PaddleOCR 3.7** (mismas imágenes, mismas métricas; cada fila sale de
[docs/COMPARATIVA-PADDLEOCR.md](docs/COMPARATIVA-PADDLEOCR.md), la comparativa completa función por función):

| Banco (métrica) | LegereOCR | PaddleOCR |
|---|---|---|
| GT de 172 imágenes, lectura (CER, menor es mejor) | **0.04733** | 0.118 (mejor configuración) |
| Igual, páginas degradadas `fuerte` (CER) | **0.11001** | 0.31-0.42 |
| Fotos de celular, SmartDoc-QA / recibos, CORD (CER, 30 imágenes cada uno) | **0.147 / 0.090** | 0.251 / 0.192 (mejor configuración en cada banco) |
| Tiempo por página, ONNX Runtime 1.31 en ambos | 0.844 s | 0.880 s (casi igual) |
| Banco duro de fotometría, 186 imágenes (CER) | 0.1623 (0.0964 con el rescate opt-in) | **0.0928** |

La velocidad es un empate; la ganancia está en la exactitud sobre escaneos degradados y fotos, y en la última fila Legere pierde
por defecto. Una máquina y un conjunto de bancos: detalle y salvedades en las cifras clave más abajo.

> La documentación detallada (`docs/`) está en español. Los archivos de entrada (este README, `SECURITY.md`,
> `CONTRIBUTING.md`, `CHANGELOG.md`, `LICENSES.md`, `NOTICE`) están en inglés.

## Míralo en acción

Salida real de LegereOCR sobre [`ejemplos/factura_foto.jpg`](ejemplos/factura_foto.jpg), una foto de celular sintética de
una factura: todos sus nombres y números son ficticios, y `ejemplos/generar_foto_factura.py` la reconstruye. Es una
muestra, no un banco de pruebas; las cifras medidas están en [Cifras clave](#cifras-clave).

<img src=".github/assets/showcase-table-es.jpg" alt="La tabla de la factura en la foto junto a los registros que extrajo LegereOCR, con el subtotal y el total comprobados aritméticamente" width="100%">

<img src=".github/assets/showcase-fields-es.jpg" alt="Pares etiqueta y valor detectados en la factura y los mismos campos en JSON" width="100%">

Para reproducirlo (el tiempo se midió en un Ryzen 9 9900X):

```bash
legere mejorar factura_foto.jpg -o pagina.png
legere tablas factura_foto.jpg --json
legere estructura factura_foto.jpg --json -
```

PowerShell (Windows):

```powershell
.venv\Scripts\legere.exe mejorar factura_foto.jpg -o pagina.png
.venv\Scripts\legere.exe tablas factura_foto.jpg --json
.venv\Scripts\legere.exe estructura factura_foto.jpg --json -
```

**[Ver todas las salidas →](GALERIA.md)** Un ejemplo por salida: PDF buscable, presentable y transcrito, Word, Excel,
Markdown, traducción, SVG, comparar, ubicar, partir lotes y anonimizar.

## Qué es y por qué

PaddleOCR tiene los mejores modelos open-source de OCR, pero como producto deja mucho sobre la mesa. En escaneos
degradados pierde mucho: CER 0.31-0.42 en la variante `fuerte` del GT de 172 imágenes (ver la nota bajo la tabla), frente a 0.11 de Legere. Su
camino por defecto (PaddlePaddle) es 20-40 veces más lento que su propio camino ONNX Runtime. Y con el detector server y
sus defaults, 30 de 172 páginas grandes salen vacías ([docs/COMPARATIVA-PADDLEOCR.md](docs/COMPARATIVA-PADDLEOCR.md)).

**LegereOCR no compite con los modelos de Baidu: los usa mejor.** No entrena redes nuevas; construye un motor de
inferencia y un pipeline de documento superiores:

```
PDF/imagen → ingesta (capa nativa si la hay, render si no) → preprocesado según diagnóstico
           → detección + reconocimiento PP-OCRv5/v6 (ONNX Runtime, OpenVINO o el opcional Tesela)
           → orientación, orden de lectura, re-OCR de dudosas, filtro por confianza
           → texto · JSON · bloques y campos · tablas · PDF · Word · Excel
```

No está atada a un tipo de documento, idioma ni proyecto. `idioma=` acepta 113 códigos (los ~106 idiomas de Paddle más
alias): 88 están medidos y 62 llegan a nivel A (CER ≤ 0.03 en página limpia y ≤ 0.10 en degradada). Lo específico de un
dominio (léxicos, modelos de lenguaje, validadores) vive en **paquetes de dominio opcionales** y el núcleo funciona
igual para facturas, libros, recibos o formularios.

Cuatro productos sobre un núcleo compartido:

1. **OCR**: imagen/PDF → texto y JSON con posiciones. En un PDF con capa de texto usa esa capa y su geometría sin pasar
   por OCR.
2. **Mejora de imagen**: escaneos oscuros, torcidos o sucios → imágenes limpias (usable sin OCR).
3. **Salidas estructuradas**: layout-texto para LLMs, Markdown semántico, JSON de bloques y campos (etiqueta → valor),
   tablas como registros (Markdown, CSV o JSON), Excel, Word editable con tablas nativas, hOCR 1.2 y ALTO v4. Opt-in:
   gráficos de barras y sectores → tabla.
4. **PDF buscable**: un escaneo donde no se puede buscar nada → un PDF que se busca, se selecciona y se copia. Tres
   modos: **fiel** (el escaneo intacto + capa de texto invisible), **presentable** (imagen corregida, opcional MRC-lite y
   PDF/A-2B) y **transcrito** (reconstruido con el texto leído, como nacido digital).

## Cifras clave

Mismas imágenes, verdad y métricas para ambos lados (`paddlepaddle 3.3.1` + `paddleocr 3.7.0` + `paddlex 3.7.2`, `engine
onnxruntime`; IC95 pareado). Paddle es la referencia, no la meta. Detalle, métodos y techos en
[docs/COMPARATIVA-PADDLEOCR.md](docs/COMPARATIVA-PADDLEOCR.md).

| Función (banco, métrica) | LegereOCR | PaddleOCR | Techo |
|---|---|---|---|
| Lectura, GT de 172 imágenes (CER) | **0.04733** (`equilibrado`) | 0.118 (mejor) · 0.140 (v6 por defecto) | — |
| Página degradada `fuerte` (CER) | **0.11001** | 0.31-0.42 | 0.026 (la misma página limpia) |
| Página limpia (CER) | 0.02603 | 0.032-0.039 (empate salvo contra v5 mobile) | — |
| XFUND: F1 laxo / CER libre | 0.9233 / **0.0638** | 0.9190 / 0.0880 (F1 empatado) | — |
| 13 casos difíciles | **10/13** | 9/13 (v5 mobile) · 7/13 (v6) | — |
| Orientación de línea a 180° (recall) | **1.000** | 0.271 | 1.0 |
| Fotos: CER en SmartDoc-QA / CORD (30 imágenes cada uno) | **0.147 / 0.090** | 0.251 / 0.192 (mejor configuración en cada banco) | — |
| Fotos sintéticas, UVDoc (25 imágenes): CER de cada motor contra su propia lectura de la página plana | **0.081** | 0.131 | — |
| Tablas recortadas, FinTabNet / PubTabNet (TEDS) | **0.804 / 0.899** | 0.663 / 0.736 (v2) | — |
| Tablas en la página, OmniDocBench (TEDS, muestra histórica) | **67.2** (estructura 79.6) | 47.7 (sin re-medir) | 68.6 |
| Texto de página completa, OmniDocBench (ED, ajuste / prueba, histórico) | **0.046 / 0.055** | 0.078 / 0.091 (sin re-medir) | 0.0675 (otra variante) |
| Fotometría extrema: banco de 132 / duro de 186 (CER) | **0.0068** / 0.1623 por defecto (0.0964 con rescate opt-in) | 0.0251 / **0.0928** | 0.0002 / 0.0683 |
| Unión de tablas entre páginas (P / R) | **1.00 / 1.00** | 0.52 / 1.00 | alcanzado |
| Sellos con texto en arco (CER) | **0.284** | 0.813 | — |
| Casillas marcadas (F1) | **0.993** | 0.069 | — |
| Word: error de posición mediano · Excel: celdas F1 | **1.9 pt · 0.99** | 123 pt · 0.66 | — |
| Tablas sintéticas (12): cell-F1 / Jaccard | **0.9939 / 0.9940** | — | — |
| Tiempo por página, ONNX Runtime 1.31 en ambos | **0.844 s** (`equilibrado`) | 0.880 s (v5 mobile) | — |
| Tiempo por página con el extra `rapido` (OpenVINO) | **0.695 s** (`equilibrado`) | — | — |
| Tiempo por página con el motor opcional Tesela (otra corrida: ONNX Runtime 0.719 s, OpenVINO 0.586 s) | **0.427 s** (`equilibrado`) | — | — |
| RAM pico en la corrida con ONNX Runtime 1.31 (la fila de 0.844 s) · tamaño de la instalación con pip, sin modelos | **0.538 GB · 331 MB** | 1.496 GB · 891 MB | — |

Bancos públicos completos con sus evaluadores oficiales (no son un cara a cara con Paddle):

| Banco | Resultado |
|---|---|
| OmniDocBench v1.6, 1651 páginas | Text Edit **0.10756**; TEDS **73.70**; estructura **85.41**; orden Edit **0.19917**; fórmula Edit **0.77639**; 3.4 s/página |
| OmniDocBench con CDM | Overall **65.18** por defecto y **76.26** con el módulo de fórmulas opt-in (`LEGERE_FORMULAS=1`) |
| olmOCR-bench, 1403 PDF, 8413 pruebas | base **45.0 % ± 1.0 %**; rasterizado **46.7 % ± 0.9 %** |

**Qué filas puede reproducir.** El GT de 172 imágenes (las filas de lectura, `fuerte` y página limpia) se arma con
páginas sintéticas y con 112 páginas renderizadas de una colección privada de documentos reales (el 65 % del banco), que
no se publica: solo se publican los resultados agregados. La fila de «13 casos difíciles» sale de recortes de documentos privados y solo da conteos de acierto/fallo.
Las filas de XFUND, OmniDocBench, olmOCR, fotos y tablas recortadas (FinTabNet, PubTabNet) usan datasets públicos; las de orientación a 180°, fotometría extrema
(banco de 132 imágenes), unión de tablas, Word/Excel, tablas sintéticas, sellos y casillas usan datos sintéticos; todas
se pueden repetir con los scripts de [benchmark/](benchmark/README.md). Los tiempos son la mediana de tres rondas
intercaladas de 20 páginas del banco de verdad terreno (mezcla de páginas sintéticas y de la colección privada), y la RAM el máximo de esas rondas. Salen de una sola máquina
(Ryzen 9 9900X, 8 núcleos, 96 GB, Windows, con otras cargas en marcha: tiempos indicativos; compare solo cifras de la
misma corrida).

Una repetición sobre una colección privada de documentos reales (32 documentos, 117 páginas, no publicada) dio 30/32
leídos correctamente (los 2 restantes son PDF cifrados) y 0 páginas con error.

**Dónde pierde Legere**, dicho sin adornos: la calidad de gráficos a tabla sobre ChartQA (es opt-in y mucho más rápido
por gráfico); el banco duro de fotometría por defecto (0.1623 frente a 0.0928; con el rescate opt-in, 0.0964, empatan);
y la lectura de fórmulas frente a sistemas especializados. No tiene un VLM de documento como PaddleOCR-VL. En
formularios limpios (XFUND) la ventaja se reduce a errores de carácter.

## Instalación

Requiere **Python 3.10 a 3.14**; se desarrolla y se mide con 3.12 (onnxruntime 1.31 exige 3.11+: en 3.10 pip
instala la última versión que encuentre). En Python 3.15 `pip install legereocr` falla con `from versions: none` porque
`onnxruntime` aún no publica ruedas cp315: use 3.14 o anterior hasta entonces.

Probado en Windows y Linux x86-64; macOS sin probar. En Apple Silicon se necesita macOS 14 o más (en macOS 12 y 13 pip solo
encuentra ruedas viejas de `onnxruntime`, 1.19 o menos, sin probar con Legere; en Python 3.13 ninguna). macOS Intel: Python
3.10 a 3.13.

Linux y macOS (bash o zsh); los comandos `legere` y `python` siguientes suponen este entorno virtual activo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install legereocr
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -U pip
.venv\Scripts\python.exe -m pip install legereocr
```

Con extras: `pip install "legereocr[rapido,word,excel]"`.

> **Windows: use una ruta corta.** Cree el venv en una carpeta corta (por ejemplo `C:\legere\.venv`) o
> [active las rutas largas](https://learn.microsoft.com/windows/win32/fileio/maximum-file-path-limitation). La dependencia
> `onnx` trae datos de prueba muy anidados y, en una ruta larga, `pip install` falla con
> `WinError 206: The filename or extension is too long`.

Los modelos no van en el paquete, pero no hace falta bajarlos: la primera vez que lea algo, Legere descarga lo que esa
operación necesita (unos 245 MB la primera vez: los 17 MB del OCR más los modelos que enderezan fotos, ordenan columnas y releen páginas JPEG difíciles, para que el resultado sea el mismo que con la carpeta completa; los modelos de tablas solo si pide tablas) a la caché del usuario,
verificando sha256 y avisando qué baja y adónde. Se hace una sola vez. Después, desde cualquier carpeta:

```bash
legere ocr foto.jpg
```


Dónde busca los modelos, en orden: el argumento explícito (`modelos_dir=`, `--modelos`), `$LEGERE_MODELOS`, `./modelos`,
`modelos/` junto al paquete y, al final, la caché del usuario (`%LOCALAPPDATA%\legereocr\modelos` en Windows,
`~/Library/Caches/legereocr/modelos` en macOS, `$XDG_CACHE_HOME/legereocr/modelos` o `~/.cache/legereocr/modelos` en
Linux). Si fija `LEGERE_MODELOS`, los modelos se bajan allí, nunca a otra parte.

Opcional, para servidores sin internet: bájelos a mano en una máquina con conexión, copie la carpeta y apague la descarga
automática (sin ella, un modelo ausente da `ModelosFaltantesError` con el comando para arreglarlo):

```bash
python -m legereocr.motores.descarga      # los deja en ./modelos
export LEGERE_MODELOS=/ruta/a/modelos     # PowerShell: $env:LEGERE_MODELOS = "C:\ruta\a\modelos"
export LEGERE_DESCARGA=0
```

Para
probar con los PDF escaneados sintéticos del repositorio (no vienen en el wheel):

```bash
curl -L -O https://raw.githubusercontent.com/Legere-Ocr-Full/legereocr/main/ejemplos/acta_inicio_escaneada.pdf -O https://raw.githubusercontent.com/Legere-Ocr-Full/legereocr/main/ejemplos/registro_tabla_escaneado.pdf -O https://raw.githubusercontent.com/Legere-Ocr-Full/legereocr/main/ejemplos/certificado_presupuestal_escaneado.pdf
legere info
legere ocr acta_inicio_escaneada.pdf --resumen
legere markdown registro_tabla_escaneado.pdf --tablas
legere pdf certificado_presupuestal_escaneado.pdf
```

PowerShell (Windows):

```powershell
curl.exe -L -O https://raw.githubusercontent.com/Legere-Ocr-Full/legereocr/main/ejemplos/acta_inicio_escaneada.pdf -O https://raw.githubusercontent.com/Legere-Ocr-Full/legereocr/main/ejemplos/registro_tabla_escaneado.pdf -O https://raw.githubusercontent.com/Legere-Ocr-Full/legereocr/main/ejemplos/certificado_presupuestal_escaneado.pdf
.venv\Scripts\legere.exe info
.venv\Scripts\legere.exe ocr acta_inicio_escaneada.pdf --resumen
.venv\Scripts\legere.exe markdown registro_tabla_escaneado.pdf --tablas
.venv\Scripts\legere.exe pdf certificado_presupuestal_escaneado.pdf
```

Extras opcionales (`pip install "legereocr[extra]"`):

| extra | para qué |
|---|---|
| `rapido` | motor OpenVINO (f32): mismo texto; 0.695 frente a 0.844 s/pág con ORT |
| `word` / `excel` | `legere word` / `legere excel` (python-docx / openpyxl); sin ellos esos dos comandos fallan |
| `beam` | decodificación beam con hotwords y LM (pyctcdecode; kenlm aparte) |
| `codigos` | QR y códigos de barras (`legere ocr --codigos`; zxing-cpp) |
| `heic` | fotos HEIC/HEIF de iPhone |
| `gpu` | DirectML (Windows) o CUDA; reemplaza al onnxruntime de CPU |
| `traducir` | traducción local de documentos ([docs/TRADUCCION.md](docs/TRADUCCION.md)) |
| `servicio` | servicio HTTP con cola (`legere-servicio`); `legere-mcp` (MCP) no lo necesita |
| `dev` | pytest y herramientas de auditoría (`rapidfuzz` ya es dependencia base; `benchmark` es un extra vacío de compatibilidad) |

- `pip install "legereocr[beam]"` solo en Python 3.10 a 3.12: `pyctcdecode` (0.5.0, la última) exige `numpy<2`, así que pip
  baja numpy a 1.26 y OpenCV a 4.11. En 3.13 o superior el extra no instala nada y, si se pide un LM (`dominio=`,
  `lm_ruta=`, `LEGERE_LM`), Legere avisa y sigue con el decodificador greedy. El beam es opt-in y solo importa con un LM de
  dominio.
- `legere-mcp` solo lee dentro de las carpetas que usted autorice y sale al arrancar si no se pasa ninguna (por seguridad).
  Configuración de cliente: `{"command": "uvx", "args": ["--from", "legereocr", "legere-mcp", "--raiz", "/ruta/a/documentos"]}`;
  alternativa: la variable `LEGERE_MCP_RAICES` (carpetas separadas por `;` en Windows y `:` en Linux y macOS).
- Ficha en Glama: <https://glama.ai/mcp/servers/Legere-Ocr-Full/legereocr>.

## Uso

> **API en inglés.** Cada nombre público de la API principal tiene su par inglés (`Legere(profile="balanced")`, `doc.pages`,
> `line.text`, `legere pdf --output`, `X-Legere-Keys: en`…); los nombres en español de abajo siguen valiendo para
> siempre. Ver [docs/API-EN.md](docs/API-EN.md) y la [versión en inglés de este README](README.md). Los tipos propios del lector de gráficos (`graf.tabla()`, campos `tipo`/`valores`) siguen solo en español.

**Por defecto el motor corre puro y general**: no asume idioma de dominio, tipo de documento ni datos a buscar.

```python
from legereocr import Legere

with Legere() as ocr:                      # perfil "auto": se adapta solo al hardware
    texto = ocr.texto("acta_inicio_escaneada.pdf")  # texto plano en orden de lectura
    doc = ocr.analizar("factura_foto.jpg")          # Documento: líneas, cajas, confianzas, orden
    print(doc.paginas[0].lineas[0].texto)
```

Los dos archivos son las muestras bajadas en la [Instalación](#instalación). Para leer un gráfico de barras o de sectores,
pase la imagen del gráfico solo (la imagen entera es el gráfico): `graf = ocr.leer_grafico("mi_grafico.png")`. Entonces
`graf.tipo` es su tipo y `graf.tabla()` es `[[categoría, serie, valor]]` (los valores dudosos no entran). El repositorio no
trae un gráfico de muestra.

Los nombres de archivo de abajo (`documento.pdf`, `escaneo.pdf`, `foto.jpg`, `trad.json`...) representan sus propios archivos. Valen igual en bash y en PowerShell, con el entorno virtual activo (en Windows sin activarlo, escriba `.venv\Scripts\legere.exe` en lugar de `legere`):

```bash
legere texto documento.pdf              # lo mismo desde la terminal
legere pdf escaneo.pdf                  # PDF buscable (la imagen no se toca)
legere layout documento.pdf             # texto con layout espacial, ideal para LLMs
legere markdown documento.pdf --tablas  # Markdown semántico: títulos, campos y tablas como tablas
legere tablas escaneo.pdf --md          # tablas como registros (encabezados + filas), sin re-OCR
legere excel escaneo.pdf -o tablas.xlsx # exige el extra `excel`; tablas → Excel (celdas reconstruidas de las líneas reales)
legere word  escaneo.pdf -o salida.docx # exige el extra `word`; reconstruye a Word EDITABLE: párrafos + tablas nativas + imágenes
legere pdf escaneo.pdf --presentable --mrc --pdfa  # PDF reconstruido + compresión MRC-lite + PDF/A-2B
legere svg foto.jpg -o foto.svg       # SALIDA VECTORIAL: letras calcadas con curvas Bezier (no imagen pegada);
                                        #   --modo calco|calco_buscable|mixto, --pdf para PDF vectorial
                                        #   (límites LEGERE_SVG_MAX_CONTORNOS/CURVAS/SEGUNDOS/BYTES; ver docs/CONFIGURACION.md)
legere pdf escaneo.pdf --transcrito     # PDF estilo "nacido digital": texto real seleccionable + títulos en
                                        #   negrita; tablas complejas como imagen con su texto invisible;
                                        #   firmas, sellos, logos y fotos como imagen en su sitio
legere segmentos escaneo.pdf --json seg.json  # gancho de traducción (SIN modelo): párrafos, títulos y celdas con id,
                                        #   texto, caja y tramos «no traducir» (números, importes, fechas, códigos, URLs)
legere reinsertar escaneo.pdf trad.json -o es_en.docx  # {id: texto traducido} -> .md / .json / .docx / .pdf transcrito con el layout
legere hocr documento.pdf               # hOCR 1.2 para herramientas de archivo (y `legere alto`: ALTO v4)
legere ubicar escaneo.jpg --valor 202600000926  # ¿está lo que dijo el LLM? (o --extraccion llm.json) página, caja (px y pt del PDF) o "ausente"
legere pdf escaneo.pdf -o legible.pdf --manifiesto  # + legible.pdf.manifiesto.json: sha256 de origen/salida/modelos, perfil, fecha
legere verificar legible.pdf.manifiesto.json  # recalcula los sha256 contra disco (código 1 si algo cambió)
legere info                             # hardware, perfil elegido y capacidades opcionales
```

Los nombres de comando en español (`legere texto`, `legere tablas`, `legere excel`…) son alias de los ingleses.

### Salidas

Texto plano, JSON con posiciones, texto con layout, Markdown, bloques y campos, tablas (Markdown/CSV/JSON), Excel, Word,
PDF buscable (fiel, presentable, transcrito), SVG vectorial, hOCR, ALTO, segmentos de traducción y un manifiesto con
hashes sha256 para la trazabilidad. Todos los comandos aceptan `--help`.

### Perfiles y hardware

`legere info` muestra el hardware detectado, el perfil que eligió y las capacidades opcionales. `auto` resuelve
`equilibrado` en cualquier máquina con 5 GB o más de RAM total, también el límite de memoria de un contenedor (por debajo, `minimo`); `maximo` es el de mayor calidad. `legere info` y la línea de log de `legereocr.perfiles` dicen por qué, p. ej. `auto → minimo: RAM total 4.0 GB < 5 GB`. `minimo` lee las tablas por la ruta ligera (sin consenso), así que una tabla puede salir con menos columnas que con `equilibrado`; en una máquina de 3 a 5 GB puede forzar `--perfil equilibrado` (medido: pico de ~2.7 GB con tablas, sirve desde 3 GB, el OOM lo mata con 2 GB). Los tres
perfiles usan el detector PP-OCRv6 `det_v6_tiny`; `det_server` sigue disponible con `Legere(det_modelo='det_server')`
o `LEGERE_DET_MODELO`. La cuantización INT8 está refutada (solo opt-in con `LEGERE_INT8=1`). Todas las variables
`LEGERE_*` y los parámetros de `Legere()` están en [docs/CONFIGURACION.md](docs/CONFIGURACION.md), y cómo sacarle el
máximo (perfiles, motor, paralelismo, contenedores) en [docs/GUIA-SACARLE-EL-100.md](docs/GUIA-SACARLE-EL-100.md).

### Motores de inferencia

Legere corre sobre **ONNX Runtime por defecto**. El extra `rapido` añade OpenVINO, que `LEGERE_MOTOR=auto` usa cuando
está instalado. Un tercer motor, [**Tesela**](https://github.com/tesela-engine/tesela), es **opcional**: un motor de
inferencia para CPU escrito en Rust, hecho para los modelos PP-OCR que usa Legere y para la página de OCR completa a su
alrededor. Legere da los mismos resultados y se comporta igual con o sin él; solo hace falta si quiere la velocidad extra.

| Motor | Cómo elegirlo | Tiempo por página | RAM pico |
|---|---|---|---|
| ONNX Runtime (f32) | por defecto | 0.719 s | 522 MB |
| OpenVINO (f32) | extra `rapido` | 0.586 s | 1622 MB |
| Tesela (f32), opcional | `LEGERE_MOTOR=pagina`, automático sin AVX512_BF16 | 0.476 s | 664 MB |
| Tesela (bf16), opcional | `LEGERE_MOTOR=pagina` | **0.427 s** | 689 MB |

Perfil `equilibrado` en un Ryzen 9 9900X con 8 núcleos, 20 páginas, mediana de tres rondas intercaladas (máquina con
otras cargas: tiempos indicativos). Es una corrida aparte de la tabla de cifras clave, así que estos tiempos solo se
comparan entre sí. La fila f32 fuerza f32 en la misma CPU; las CPU sin AVX-512 no se midieron. En esa corrida Tesela
tarda un 41 % menos por página que ONNX Runtime y un 27 % menos que OpenVINO.

Estos tiempos no son los del README de Tesela (0.294 s/página con Tesela y 0.739 s/página con LegereOCR + ONNX Runtime).
Esos miden el motor nativo solo sobre la página completa, con la línea de comandos de Tesela, en una corrida aparte. Los
de aquí miden una llamada completa de LegereOCR (`LEGERE_MOTOR=pagina`), con el Python que rodea al motor (ingesta,
orientación de página, armado de palabras y resultado), sobre 20 imágenes y rondas intercaladas. Las dos series responden
preguntas distintas y no deben mezclarse.

Para usar Tesela hay que instalar su extensión de Python (módulo `tesela`, Python 3.12 o posterior) en el mismo entorno
virtual que Legere. Hay ruedas para Windows x64 y Linux x64; en otras plataformas pip intenta compilarla, y para eso hace falta
una cadena de herramientas Rust estable reciente:

```bash
python -m pip install tesela
export LEGERE_MOTOR=pagina        # y luego use Legere como siempre
```

PowerShell: `$env:LEGERE_MOTOR = "pagina"` en lugar de la línea `export`.

El [README de Tesela](https://github.com/tesela-engine/tesela#readme) (en inglés) explica cómo compilarla desde su
repositorio y cómo reproducir sus mediciones.

- **Por defecto:** `LEGERE_MOTOR=auto` nunca carga Tesela. Usa OpenVINO si está instalado el extra `rapido` y, si no,
  ONNX Runtime. Si se elige Tesela sin tener su extensión instalada, Legere se detiene al arrancar con un error claro.
- **Precisión:** en el GT de 172 imágenes, el CER es 0.04731 con Tesela y 0.04733 con ONNX Runtime. 41 de esas páginas
  tienen alguna línea distinta, porque el re-OCR de líneas dudosas no está portado a Tesela.
- **Respaldo:** si Tesela falla al arrancar o en una página, Legere sigue por el camino normal.

### Dominios opcionales

El mecanismo es genérico: el dominio es contenido enchufable, no parte del motor, y nada corre por defecto. El primero
es `es-legal` (español jurídico/administrativo): hotwords del ámbito de contratación y validadores de campos (NIT con
dígito de verificación, fechas, montos en cifras y letras, CDP/RP). **El modelo de lenguaje KenLM del dominio no se
incluye** en el paquete: el dominio funciona sin él, y puede aportar el suyo con `lm_ruta=`.

```python
ocr = Legere(dominio="es-legal")        # opt-in explícito
```

```python
ocr = Legere(hotwords=["ACME S.A.S.", "EXP-2026-001"])  # tus propias palabras esperadas
ocr = Legere(lm_ruta="mi_modelo.bin")                   # tu propio modelo de lenguaje KenLM
```

Las hotwords actúan con el beam: con `hotwords=` y `pyctcdecode` instalado, el beam sube a `dudosas` (solo
las líneas dudosas) aunque no haya LM; sin `pyctcdecode`, el beam sigue en `off`. Ver [docs/CONFIGURACION.md](docs/CONFIGURACION.md) §4.

Cualquiera puede crear su paquete de dominio (médico, facturas, otro idioma): ver `legereocr/dominios/`.

### Compatibilidad con PaddleOCR

`legereocr.compat.paddle` es un adaptador de PaddleOCR 3.x sobre el motor Legere (sin `paddlepaddle`): para migrar,
cambie `from paddleocr import PaddleOCR` por `from legereocr.compat.paddle import PaddleOCR`; `predict(ruta)` y
`ocr(ruta)` devuelven resultados con las mismas claves (`rec_texts`, `rec_scores`, `rec_boxes`…).

## Documentación

La documentación detallada está en español.

| Documento | Contenido |
|---|---|
| [docs/COMPARATIVA-PADDLEOCR.md](docs/COMPARATIVA-PADDLEOCR.md) | Comparativa función por función con PaddleOCR 3.7: lectura, estructura, tablas, salidas, velocidad |
| [docs/CONFIGURACION.md](docs/CONFIGURACION.md) | Todas las variables `LEGERE_*` y los parámetros de `Legere()` |
| [docs/API-EN.md](docs/API-EN.md) | API en inglés: Python, CLI, HTTP y MCP, con su equivalencia en español |
| [docs/GUIA-SACARLE-EL-100.md](docs/GUIA-SACARLE-EL-100.md) | Perfiles, motor, paralelismo, contenedores, LLM encima |
| [docs/TRADUCCION.md](docs/TRADUCCION.md) | Traducción local de documentos (opt-in) |
| [docs/WORD-EXCEL.md](docs/WORD-EXCEL.md) | Reconstrucción a Word y Excel |
| [docs/DISENO.md](docs/DISENO.md) | Diseño: arquitectura y decisiones técnicas |
| [docs/INVENTARIO.md](docs/INVENTARIO.md) | Inventario de funciones |
| [benchmark/README.md](benchmark/README.md) | Bancos y cómo reproducir las mediciones |
| [SEGURIDAD.md](SEGURIDAD.md) | Modelo de amenazas y defensas frente a documentos hostiles |
| [SECURITY.md](SECURITY.md) | Cómo reportar una vulnerabilidad |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) | Cómo contribuir · historial de cambios |
| [LICENSES.md](LICENSES.md) | Licencias de modelos, código portado, recursos y fuentes |

## Seguridad

El OCR abre documentos no confiables. Ver [SEGURIDAD.md](SEGURIDAD.md) (modelo de amenazas, límites de entrada, escape
de salidas, hash de modelos y la recomendación de desplegar en sandbox con recursos acotados) y [SECURITY.md](SECURITY.md)
para reportar vulnerabilidades. `with Legere() as ocr:` libera las sesiones al salir.

## Autor

Creado y mantenido por **Cristian Camilo Robledo Cuellar** · [soft-solutions.org](https://soft-solutions.org) · cristiancamilorobledo@gmail.com

¿Necesitas OCR, extracción de datos de documentos o un flujo con LLM hecho para tus documentos? Desarrollo software a la medida y hago consultoría: escríbeme por el sitio web o por correo.

## Licencia

LegereOCR es software libre bajo la [Apache License 2.0](LICENSE), © 2026 Cristian Camilo Robledo Cuellar, e incluye
algo de código de terceros con licencia MIT (ver [`NOTICE`](NOTICE)). Puede usarse, modificarse y redistribuirse, también
con fines comerciales, conservando `LICENSE` y `NOTICE`.

Los modelos no vienen en el paquete: se descargan de sus fuentes oficiales y conservan la licencia de sus autores
(PP-OCR y demás modelos de PaddlePaddle: Apache-2.0; TableFormer: CDLA-Permissive-2.0; Opus-MT: CC-BY-4.0). El código
portado de PaddleX (Apache-2.0) y de `docling-ibm-models` (MIT), los recursos incluidos y las fuentes tipográficas que se
descargan están detallados en [LICENSES.md](LICENSES.md) (en inglés).
