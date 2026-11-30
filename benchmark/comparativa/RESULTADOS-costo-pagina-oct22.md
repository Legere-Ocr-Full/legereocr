# Costo por página de la pila completa (22-oct-2026)

Cuatro piezas (CPU de Legere, tokens de texto, tokens de imagen del VLM, GPU citado); todo calculado en
local, sin llamar a ninguna API ni enviar documentos. Todas las cifras de costo son **USD por millón de páginas**
(1 000 USD por millón = 0.1 centavo de dólar por página).
Script: `benchmark/comparativa/costo_pagina.py`; datos: `benchmark/comparativa/resultados/costo_pagina_oct22.json`.

## Veredicto

| Hipótesis | Resultado |
|---|---|
| **H1** (en A manda la salida de texto, presente en ambas pilas; la diferencia viene de la entrada) | **Confirmada.** La salida cuesta 1 389 de 1 897 USD/M en Legere+Qwen3.7-Plus (73 %). La entrada cuesta 387 (texto de Legere) frente a 454 (imagen en qwen3-vl-plus): casi empate, porque la imagen gasta 2.5 veces más tokens pero qwen3-vl-plus cobra la mitad por token de entrada. |
| **H2** (en B, Legere + LLM varias veces más barato) | **Refutada con los precios de hoy.** Contra qwen3-vl-plus (el VLM con precio oficial) Legere+Qwen3.7-Plus sale **más caro**: 1 028 frente a 954 (razón 0.93 a favor del VLM). Solo gana contra el mismo modelo de texto leyendo la imagen (1.39 veces; 1.5 con MiMo), suponiendo que ese modelo acepte imagen al mismo precio. Nunca «varias veces». |
| **H3** (el CPU de Legere es despreciable frente a los tokens) | **Parcial.** Es 6 % del total en A y 12 % en B con Qwen (14 % con MiMo); con el CPU triplicado, 29 % en B. Pequeño, pero no despreciable en B. |

Lo que la tesis no decía y los números sí: **Legere solo (121 USD/M) es la opción más barata de transcripción completa**
(A): entre 11 y 16 veces menos que cualquier camino con LLM, y menos que olmOCR en GPU (176, citado). El LLM de texto barato se
justifica por lo que añade (extraer, organizar, juzgar), no por abaratar la transcripción. Y en B, contra el único VLM
con precio oficial, el ahorro no existe a 150 DPI con páginas densas; sí en formularios y páginas de texto corto.

## Método

- **Bancos públicos** (229 páginas): OmniDocBench partición `prueba`, páginas en inglés (129), y XFUND val español y
  alemán (100). Se corrió Legere (`Legere()` por defecto, perfil automático = `equilibrado`, `regiones=True` como hace el
  CLI de `markdown`) y se guardó el Markdown y el layout-texto de cada página. Los textos son datos públicos y no se
  versionan; solo los conteos.
- **Tokenizadores públicos** (`tokenizer.json` de Hugging Face, descargados a una carpeta nueva de la carpeta local de datos y
 : sin amenazas): Qwen3.6 (familia 3.5-3.7; Qwen3.7-Plus es solo API, así que es un sustituto),
  Qwen3 y MiMo-V2.6-Pro-RL. Qwen3 y MiMo dan **exactamente** los mismos conteos (mismo vocabulario de ~151 mil); Qwen3.6
  (vocabulario nuevo) da 2-8 % menos.
- **Tiempo de Legere:** el de la última medición con la máquina quieta de `docs/COMPARATIVA-PADDLEOCR.md` (re-medición
  del 21-oct por la tarde: **1.06 s/pág** de mediana de 5 iteraciones (0.96 con carga ajena cero),
  `equilibrado` con ONNX Runtime, 8 núcleos físicos, 20 páginas del GT. Con `rapido`, 1.03 (0.78 sin carga ajena). No se
  re-midió aquí. Esa cifra es del OCR; el Markdown con regiones y las tablas cuestan más (hasta +0.9 s con tablas), y por
  eso hay sensibilidad con el CPU ×3.
- **CPU:** AWS EC2 `c7a.2xlarge` (8 vCPU = 8 núcleos físicos AMD EPYC 9R14, 16 GiB), 0.41056 USD/h on-demand Linux
  (instances.vantage.sh, consultada el 22-oct-2026; la página no rotula la región, es el precio de lista habitual de
  EE. UU. este). No es el mismo chip que el del banco (Zen 5 frente a Zen 4) y se paga la VM entera ocupada al 100 %.
  Costo = 0.41056 / 3600 × s/pág = **121 USD/M** (109 sin carga ajena).
- **Precios de tokens** (USD por millón, tarifa internacional, consultados el 22-oct-2026):

  | modelo | entrada | salida | fuente |
  |---|---|---|---|
  | qwen3.7-plus (≤ 256 K) | 0.40 | 1.60 | alibabacloud.com/help/en/model-studio/model-pricing (Singapur; la página marca el alias con «20 % de descuento por tiempo limitado»; se usa la cifra de lista que muestra) |
  | qwen3-vl-plus (≤ 32 K) | 0.20 | 1.60 | misma página |
  | mimo-v2.6-pro | 0.435 | 0.87 | mimo.mi.com/docs/en-US/price/pay-as-you-go (tarifa overseas; coincide con el anuncio de LiteLLM del 22-sep-2026) |

- **Tokens de imagen** (Qwen3-VL): 1 token por parche fusionado de 32×32 px (parche 16, fusión 2×2; es el
  `preprocessor_config` de Qwen3-VL y de Qwen3.6, y la regla de la API de Model Studio), más 2 marcadores. `smart_resize`
  redondea cada lado al múltiplo de 32. La API reduce la imagen si pasa de 2 621 440 px (2 560 tokens) por defecto; con
  `vl_high_resolution_images` el tope sube a 16 384 tokens. Cada página se normaliza a un lado largo de A4 (11.69
  pulgadas) con la proporción de su imagen, a 150 y 200 DPI. El `preprocessor_config` de MiMo-V2.6-Pro (estilo
  Qwen2.5-VL, parche 16, fusión 2) sugiere que también lee imágenes, pero la página de precios consultada no lo confirma.
- **Escenarios** (supuestos propios, parametrizados en el script):
  - **A, transcripción completa.** Legere+LLM: el LLM recibe el texto de Legere con una instrucción de 100 tokens y emite
    la transcripción corregida y organizada completa (salida = tokens del Markdown). VLM: recibe la imagen más 100 tokens
    y emite la misma longitud. «Legere solo» no usa LLM.
  - **B, extracción de campos.** Instrucción de 200 tokens con la lista de campos, salida de 300 tokens (un JSON de ~20
    campos). Sensibilidad con 100 y 1 000.
- Fuera de la comparación: la **calidad**. Solo se compara costo con la misma longitud de salida; un VLM puede leer mejor
  o peor que el Markdown de Legere (CER GT 0.0477), y eso se mide en otra parte.

## Tokens por página

| grupo (n) | tokenizador | Markdown media / mediana / p90 | layout-texto media |
|---|---|---|---|
| todas (229) | Qwen3.6 (vocab de la familia 3.5/3.6/3.7) | 868 / 597 / 1674 | 966 |
| todas (229) | Qwen3 | 886 / 620 / 1680 | 987 |
| todas (229) | MiMo-V2.6 | 886 / 620 / 1680 | 987 |
| omnidocbench-prueba (129) | Qwen3.6 (vocab de la familia 3.5/3.6/3.7) | 1089 / 700 / 1911 | 1247 |
| omnidocbench-prueba (129) | Qwen3 | 1080 / 696 / 1903 | 1240 |
| omnidocbench-prueba (129) | MiMo-V2.6 | 1080 / 696 / 1903 | 1240 |
| xfund (es+de) (100) | Qwen3.6 (vocab de la familia 3.5/3.6/3.7) | 583 / 548 / 889 | 604 |
| xfund (es+de) (100) | Qwen3 | 636 / 607 / 976 | 660 |
| xfund (es+de) (100) | MiMo-V2.6 | 636 / 607 / 976 | 660 |

| grupo | 150 DPI | 200 DPI (tope 2 560) | 200 DPI (alta resolución, tope 16 384) | imagen nativa del banco (tope 2 560) |
|---|---|---|---|---|
| todas | 2168 | 2518 | 3838 | 2497 |
| omnidocbench-prueba | 2185 | 2515 | 3869 | 2477 |
| xfund (es+de) | 2147 | 2522 | 3798 | 2522 |
| A4 fijo (8.27x11.69 in) | 2147 | 2522 | 3798 | nan |

El texto de Legere (media 868 tokens) pesa **2.5 veces menos** que la imagen (2 168 a 150 DPI). A 200 DPI la API recorta
a 2 560 tokens salvo que se pida alta resolución (3 838). La media de OmniDocBench (1 089) es casi el doble que la de los
formularios XFUND (583), y la mediana de todas (597) queda muy por debajo de la media por las páginas densas. El
layout-texto gasta 11 % más tokens que el Markdown (los espacios de la cuadrícula).

## Costo por página (USD por millón de páginas), 150 DPI

A = transcripción completa, B = extracción de campos. «si leyera imagen» = el mismo modelo recibiendo la imagen al precio
de su texto (hipótesis, no confirmada para Qwen3.7-Plus ni para MiMo).

| caso | A legere solo | A legere+qwen3.7-plus | A legere+mimo-v2.6-pro | A vlm qwen3-vl-plus | A vlm qwen3.7-plus (si leyera imagen) | A vlm mimo-v2.6-pro (si leyera imagen) | B legere+qwen3.7-plus | B legere+mimo-v2.6-pro | B vlm qwen3-vl-plus | B vlm qwen3.7-plus (si leyera imagen) | B vlm mimo-v2.6-pro (si leyera imagen) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base (150 DPI) | 121 | 1,897 | 1,297 | 1,843 | 2,296 | 1,742 | 1,028 | 847 | 954 | 1,427 | 1,291 |
| OmniDocBench | 121 | 2,339 | 1,586 | 2,199 | 2,656 | 1,941 | 1,117 | 943 | 957 | 1,434 | 1,298 |
| XFUND | 121 | 1,328 | 926 | 1,383 | 1,832 | 1,485 | 914 | 723 | 949 | 1,419 | 1,282 |

**Variantes** (todas las páginas): 200 DPI con el tope por defecto de la API, 200 DPI en alta resolución, layout-texto en
vez de Markdown y tokenizador de MiMo.

| caso | A legere solo | A legere+qwen3.7-plus | A legere+mimo-v2.6-pro | A vlm qwen3-vl-plus | A vlm qwen3.7-plus (si leyera imagen) | A vlm mimo-v2.6-pro (si leyera imagen) | B legere+qwen3.7-plus | B legere+mimo-v2.6-pro | B vlm qwen3-vl-plus | B vlm qwen3.7-plus (si leyera imagen) | B vlm mimo-v2.6-pro (si leyera imagen) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 150dpi_tope2560 | 121 | 1,897 | 1,297 | 1,843 | 2,296 | 1,742 | 1,028 | 847 | 954 | 1,427 | 1,291 |
| 150dpi_alta | 121 | 1,897 | 1,297 | 1,843 | 2,296 | 1,742 | 1,028 | 847 | 954 | 1,427 | 1,291 |
| 200dpi_tope2560 | 121 | 1,897 | 1,297 | 1,913 | 2,436 | 1,894 | 1,028 | 847 | 1,024 | 1,567 | 1,443 |
| 200dpi_alta | 121 | 1,897 | 1,297 | 2,177 | 2,964 | 2,468 | 1,028 | 847 | 1,288 | 2,095 | 2,017 |
| layout-texto_150dpi | 121 | 2,093 | 1,425 | 2,000 | 2,453 | 1,827 | 1,067 | 889 | 954 | 1,427 | 1,291 |
| md_tokenizador_mimo_150dpi | 121 | 1,933 | 1,321 | 1,872 | 2,325 | 1,758 | 1,035 | 854 | 954 | 1,427 | 1,291 |

## Sensibilidad: precios ×0.5 y ×2, CPU ×1 y ×3, salida de B de 100 / 300 / 1 000 tokens

`precio_xF_cpu_xC`: F multiplica el precio de TODOS los tokens; C multiplica el tiempo de CPU de Legere (el costo del CPU
no escala con F).

| caso | A legere solo | A legere+qwen3.7-plus | A legere+mimo-v2.6-pro | A vlm qwen3-vl-plus | A vlm qwen3.7-plus (si leyera imagen) | A vlm mimo-v2.6-pro (si leyera imagen) | B legere+qwen3.7-plus | B legere+mimo-v2.6-pro | B vlm qwen3-vl-plus | B vlm qwen3.7-plus (si leyera imagen) | B vlm mimo-v2.6-pro (si leyera imagen) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| precio_x0.5_cpu_x1.0 | 121 | 1,009 | 709 | 921 | 1,148 | 871 | 575 | 484 | 477 | 714 | 646 |
| precio_x0.5_cpu_x3.0 | 363 | 1,251 | 951 | 921 | 1,148 | 871 | 816 | 726 | 477 | 714 | 646 |
| precio_x1.0_cpu_x1.0 | 121 | 1,897 | 1,297 | 1,843 | 2,296 | 1,742 | 1,028 | 847 | 954 | 1,427 | 1,291 |
| precio_x1.0_cpu_x3.0 | 363 | 2,139 | 1,539 | 1,843 | 2,296 | 1,742 | 1,270 | 1,088 | 954 | 1,427 | 1,291 |
| precio_x2.0_cpu_x1.0 | 121 | 3,674 | 2,474 | 3,686 | 4,593 | 3,484 | 1,935 | 1,572 | 1,907 | 2,855 | 2,582 |
| precio_x2.0_cpu_x3.0 | 363 | 3,916 | 2,716 | 3,686 | 4,593 | 3,484 | 2,177 | 1,814 | 1,907 | 2,855 | 2,582 |
| salidaB_100 | 121 | 1,897 | 1,297 | 1,843 | 2,296 | 1,742 | 708 | 673 | 634 | 1,107 | 1,117 |
| salidaB_300 | 121 | 1,897 | 1,297 | 1,843 | 2,296 | 1,742 | 1,028 | 847 | 954 | 1,427 | 1,291 |
| salidaB_1000 | 121 | 1,897 | 1,297 | 1,843 | 2,296 | 1,742 | 2,148 | 1,456 | 2,074 | 2,547 | 1,900 |

Lo que se lee de la tabla:

- Con precios ×0.5 o ×2 la **razón** entre pilas casi no cambia; cambia el peso del CPU: a precios ×0.5 el CPU pasa a
  21 % del total de B (44 % con el CPU ×3) y Legere+Qwen queda en 575-816 frente a 477 del VLM de Qwen. La ordenación
  (VLM de Qwen por debajo de Legere+Qwen en B) se mantiene en toda la rejilla.
- Cuanto más corta la salida de B, más pesa la entrada y más ahorra el texto frente a un mismo modelo con imagen (salida
  de 100 tokens: 708 frente a 1 107 con Qwen3.7-Plus). Con 1 000 tokens domina la salida y las pilas se acercan (2 148
  frente a 2 547).
- **Punto de equilibrio en B contra qwen3-vl-plus:** Legere+Qwen3.7-Plus es más barato mientras el texto de la página
  tenga menos de ~680 tokens (a 150 DPI). La mediana (597) cumple, la media (868) no: gana en formularios y pierde en
  páginas densas.
- Con MiMo (más barato en salida) Legere+LLM baja a 847 en B y 1 297 en A, la mejor pila con LLM medida; a MiMo leyendo
  la imagen (1 291 y 1 742) le gana por 1.5 y 1.3 veces.

## GPU: costo por página CITADO (no medido)

De lo publicado; las condiciones (lote grande, GPU ocupada al 100 %) son las de cada fuente y no las de un servicio con
tráfico irregular.

| pila | USD por millón de páginas | fuente |
|---|---|---|
| olmOCR en L40S (0.79 USD/h) | 176 | olmOCR, arXiv 2502.18443, tabla 6 (incluye 12 % de reintentos) |
| olmOCR en H100 (2.69 USD/h) | 178 | olmOCR, arXiv 2502.18443, tabla 6 |
| PaddleOCR-VL en A100 (FastDeploy, 1.6184 pág/s) | 471 | PaddleOCR-VL, arXiv 2510.14528, tabla 13 (OmniDocBench, 1 A100); USD/h de p4d por GPU |
| PaddleOCR-VL en A100 (vLLM, 1.3453 pág/s) | 567 | misma tabla 13 |
| MinerU2.5 en A100 (vLLM, 1.0574 pág/s) | 721 | misma tabla 13 |
| Mistral OCR (API, 2025) | 1,000 | olmOCR, tabla 6 (1 000 USD por millón de páginas) |
| Gemini Flash 2 (API, 2025) | 499 | olmOCR, tabla 6 |
| GPT-4o (API, 2025) | 12,480 | olmOCR, tabla 6 |

El precio por GPU de p4d es 21.958 / 8 = 2.745 USD/h (instances.vantage.sh, consultada el 22-oct-2026). Las cifras de
Mistral OCR, Gemini Flash 2 y GPT-4o son de 2025, tomadas de la tabla de olmOCR; los precios de las API han cambiado.

## CPU de Legere

| CPU de Legere | USD por millón de páginas |
|---|---|
| equilibrado ORT (mediana) (1.06 s/pág) | 121 |
| equilibrado ORT (carga ajena 0) (0.96 s/pág) | 109 |
| equilibrado + rapido (mediana) (1.03 s/pág) | 117 |
| con tablas (+0.9 s, techo) (1.96 s/pág) | 224 |

## Resumen para la fila de la comparativa pública (USD por millón de páginas)

| pila | A: transcripción | B: campos |
|---|---|---|
| Legere en CPU solo | **121** | no aplica |
| Legere + Qwen3.7-Plus | 1 897 | 1 028 |
| Legere + MiMo-V2.6-Pro | 1 297 | **847** |
| qwen3-vl-plus por imagen (150 DPI) | 1 843 | 954 |
| Qwen3.7-Plus / MiMo leyendo la imagen (hipótesis) | 2 296 / 1 742 | 1 427 / 1 291 |
| olmOCR en GPU (citado) | 176 | no aplica |
| PaddleOCR-VL en A100 (citado) | 471 | no aplica |

## Límites y trampas

- En A las dos pilas emiten la **misma longitud** de salida; en la práctica un VLM puede alargar o acortar. No se mide.
- El precio de lista no incluye caché de contexto, lotes (MiMo da 50 % en batch) ni cuota gratuita; el batch bajaría las
  dos pilas por igual.
- Los tokens de pensamiento (modo thinking) no se cuentan; serían más en ambas pilas.
- Legere se midió a 1.06 s/pág sobre las 20 páginas del GT, no sobre estas 229; el Markdown con regiones cuesta más (por
  eso el CPU ×3). Aun así, con el CPU ×3 llega a 29 % del total en B (44 % si además los tokens cuestan la mitad).
- La VM se supone ocupada al 100 %; con 50 % de uso el CPU se duplica. La GPU citada también supone 100 %.
- Qwen3.7-Plus y MiMo son modelos servidos por su proveedor: los tokenizadores abiertos son sustitutos (Qwen3.6 y
  MiMo-V2.6-Pro-RL); el error esperado es de pocos por ciento.
- Los precios cambian cada trimestre; para recalcular basta editar la tabla `PRECIOS` del script.

## Reproducir

```
# 1. textos de Legere (python del repo, bajo el tope de memoria)
python benchmark/con_tope.py --gb 8 -- python -X utf8 benchmark/comparativa/costo_pagina.py generar
# 2. conteo de tokens (cualquier python con `tokenizers`, aislado)
python -I benchmark/comparativa/costo_pagina.py contar
# 3. costos, JSON y tablas
python -I benchmark/comparativa/costo_pagina.py costo
python -I -X utf8 benchmark/comparativa/costo_pagina.py md
```

Variables: `LEGERE_OMNI_BASE`, `LEGERE_DESCARGAS`, `COSTO_TRABAJO`, `COSTO_TOKENIZADORES` (ver la cabecera del script).
