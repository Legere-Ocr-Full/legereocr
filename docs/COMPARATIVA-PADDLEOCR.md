# LegereOCR frente a PaddleOCR: comparativa función por función (oct 2026)

Documento público y reproducible. Sustituye a `benchmark/RESULTADOS-VS-PADDLE-OCT2026.md` (medición parcial). Cada
función que ofrecen los dos se mide cara a cara, con la misma verdad, la misma métrica y el mismo arnés, y se muestran
tres números: **Legere**, **Paddle** y **techo** (el mejor resultado alcanzable que se conoce: la verdad dada como
oráculo, la misma página sin daño o el mejor sistema publicado en ese banco; «—» cuando aún no se conoce).

**Paddle es la referencia, no la meta.** Ganarle a Paddle no cierra una función: cada una se empuja hacia su techo.
Las pérdidas se publican con el mismo detalle que las victorias.

Reglas de este documento:

- Todo número cita su fuente. Lo que sale de material no publicado (documentos reales, corridas en carpetas locales) lo dice
  con «(no publicado)»; si no existe fuente pública, dice **sin fuente pública**.
- Anonimato: ningún nombre ni contenido de documento real. El corpus real aparece solo como conteos. Los bancos públicos
  se citan con su licencia y no se redistribuyen.

## 1. Resumen: el marcador

> **Reverificación final del 29-oct-2026:** GT, XFUND, casos, tablas, corpus real y velocidad se repitieron sobre el árbol integrado. OmniDocBench y olmOCR-bench se completaron con sus evaluadores oficiales. Paddle no se re-midió en calidad; en velocidad sí, con ORT 1.31 en ambos lados y rondas intercaladas. Las muestras antiguas de OmniDocBench conservan su fecha y no se mezclan con el banco completo. Las secciones de detalle de abajo son historia fechada; A.7 y §10.1.6 contienen la medición vigente.

Convenciones: CER, ED, WER: menor es mejor. F1, TEDS, mAP, P/R, acierto: mayor es mejor. «Gana» dice quién va delante
HOY en esa fila; «=» es empate estadístico. «Techo»: oráculo (lo mejor eligiendo con la verdad entre configuraciones ya
corridas; es una cota, no una meta alcanzable sin un selector), referencia (la misma página limpia) o teórico; detalle y
comandos en `benchmark/techos/RESULTADOS-techos-oct20.md`. Los números entre paréntesis indican la configuración. El detalle, el
porqué y el comando de cada fila están en la sección indicada.

### A. Núcleo OCR

| Función | Banco y métrica | Legere | Paddle | Techo | Gana | Sección |
|---|---|---|---|---|---|---|
| Lectura, escaneos degradados | GT de 172 imágenes, CER | **0.04733** (`equilibrado`, 29-oct) | 0.118 (mejor Paddle), 0.140 (v6 por defecto) | 0.0418 (oráculo: la mejor config de Legere por página); 0.0389 sumando Paddle | Legere | A.1 |
| Lectura, página degradada (`fuerte`) | mismo GT, CER | **0.11001** (29-oct) | 0.31-0.42 | 0.026 (la misma página limpia) | Legere | A.1, A.5 |
| Lectura, página limpia | mismo GT, CER | 0.02603 (29-oct) | 0.032-0.039 | 0.023 (oráculo de Legere); 0.019 sumando Paddle | = (gana Legere solo contra v5 mobile) | A.1 |
| Formularios escaneados | XFUND (150 docs, 5 idiomas), F1 laxo de palabras | 0.9233 (29-oct) | 0.9190 | 0.928 (oráculo de Legere por documento); 0.943 sumando Paddle | = | A.1 |
| Formularios escaneados | XFUND, CER libre de orden | **0.0638** (29-oct) | 0.0880 | 0.059 (oráculo de Legere); 0.050 sumando Paddle | Legere | A.1 |
| Casos difíciles reales | 13 casos, pasa/falla | **10/13** (12/13 con `LEGERE_BEAM=texto` y dominio, opt-in) | 9/13 (v5 mobile), 7/13 (v6) | 12/13: c04e no lo lee ningún motor ni reconocedor (mejor caso −8.2 nats) | Legere | A.1 |
| Texto de página completa (ensamblado) | OmniDocBench, texto ED, ajuste / prueba | **0.0463 / 0.0545** (26-oct, variante `reg_base`; antes 0.083 / 0.075) | 0.078 / 0.091 (sin re-medir) | 0.0675 (error de contenido con segmentación ideal); 0.089 con un párrafo por región de la verdad (ajuste), ya superado | **Legere** en ambos (Paddle sin re-medir; el techo de 0.0675 es de otra variante y ya está superado, por re-medir) | A.1, D.1 |
| Orientación de página | 0/90/180/270, acierto; CER. Páginas escasas (portada, firma, sello, tabla chica), 240 sintéticas | 24/24 por giro; **0.030**. Escasas **240/240** (antes 188); banco de verificación independiente **496/544** (26-oct; antes 494 y 453, p = 8e-10) | 24/24 por giro; 0.058. Escasas sin medir (usa el mismo clasificador de página que Legere sin la regla nueva) | 24/24; CER 0.030 sin girar (alcanzado). Escasas 240/240 (alcanzado) | = en acierto; Legere en CER y falsas alarmas (0/13 frente a 5/13 reales) | A.2 |
| Orientación de línea | recall de líneas a 180° | **1.000** | 0.271 | 1.0 | Legere | A.3 |
| Fotos enderezadas (UVDoc) | CER en 3 bancos (UVDoc / SmartDoc-QA / CORD) | **0.0812 / 0.1474 / 0.0901** (27-oct; UVDoc con la regresión del 21-oct arreglada, ver nota de §A.4) | 0.321 / 0.251 / 0.229 con su preprocesado; **en CORD lee mejor sin él (0.192) y esa es la cifra que se compara**; en UVDoc, cada motor contra su propia lectura plana da 0.131 (Legere 0.081) (UVDoc re-medido el 27-oct con la verdad regenerada: 0.321 doc_ori+UVDoc, 0.359 sin preprocesado; delta pareado -0.232 [-0.357, -0.120]) | sin techo comparable: en la ablación de `maximo` (otro perfil y otro n), elegir el mejor camino por foto ganaría 0.013 en SmartDoc-QA y 0.05 en CORD, sin señal que lo prediga; UVDoc no sirve (su verdad es la lectura plana de Legere) | Legere | A.4 |
| Restauración, estrato fuerte | GT fuerte, CER | **0.110** (26-oct; 0.039 con pliegues, opt-in) | 0.31-0.42 | 0.026 | Legere | A.5 |
| Fotometría extrema | banco sintético de 132 imágenes, CER; banco duro de 186 (31 condiciones) | **0.0068**; duro 0.0964 con el rescate (26-oct; sin rescate 0.1623, antes 0.1861) | 0.0251; duro 0.0928 | 0.0002 (las mismas páginas sin daño); duro 0.0683 (oráculo de 36 recetas) | Legere en el de 132; en el duro, **Paddle** por defecto (0.0928 frente a 0.1623) y empate con el rescate opt-in | A.5 |
| PDF con texto nativo | banco de 10 casos × 10 págs (columnas, guiones, hoja de lado, sin ToUnicode), CER | **0.000** (nativo, 0.08 s/pág) | 0.32 más (lee las palabras, no ordena columnas ni hojas de lado; 26 s/pág) | 0 (el nativo lo alcanza) | Legere | A.6 |
| Velocidad por página (ORT 1.31, 8 núcleos) | s/pág, mediana de 3 rondas intercaladas, 29-oct | **0.844** (`equilibrado`); **0.695** con `rapido` | 0.880 (v5 mobile) | 0.658 (`maximo` + `rapido`, la celda más rápida); sin perfil por etapa | **Legere** en esta corrida | A.7, 10 |

### B. Estructura del documento

| Función | Banco y métrica | Legere | Paddle | Techo | Gana | Sección |
|---|---|---|---|---|---|---|
| Layout (regiones y clases) | DocLayNet, mAP@0.5 | **0.727** (V3: defecto en markdown, estructura y tablas desde el 20-oct); 0.496 (S, orden de lectura) | 0.646 (L); V3 es de Paddle | 0.736 (oráculo por clase entre S, M, L y V3) | Legere con V3 (mismo modelo que Paddle tiene) | B.1 |
| Orden de lectura | OmniDocBench, ED por línea | 0.216 (`auto`) | 0.301 (xycut sobre bloques de L) | 0.190 (V3 siempre); 0 con el orden de la verdad | Legere | B.2 |
| Niveles de título | sonda de 21 listas | **20/21** (21/21 con `es-legal`) | 17/21 | 21/21 en la sonda; en PDF reales casi no separa niveles (B.3) | Legere | B.3 |
| Párrafos y desguionado | OmniDocBench (ajuste), texto ED | 0.083 (un párrafo por región de V3 + desguionado) | no aislado | 0.089 con regiones de la verdad | sin dato directo | B.4, D.1 |
| Encabezados, pies y folios | OmniDocBench (prueba), F1 de líneas de margen | **0.850** (R 0.757, P 0.970) | 0.844 (R 0.754, P 0.959) | quitarlos perfecto: −0.0016 de texto ED, n.s. | Legere en detección por poco; sin efecto en texto | B.5 |
| Unión de tablas y párrafos entre páginas | arnés con verdad, 59 docs de prueba, P/R | tablas **1.00 / 1.00**; párrafos **1.00 / 0.95** | tablas 0.52 / 1.00; párrafos 0.78 / 0.95 | alcanzado en este arnés; con datos ajenos, tablas R 0.83 y P 1.00 (B.6) | Legere | B.6 |

### C. Contenidos especiales

| Función | Banco y métrica | Legere | Paddle | Techo | Gana | Sección |
|---|---|---|---|---|---|---|
| Tablas recortadas | TEDS: FinTabNet / PubTabNet / escaneo simulado / TabRecSet | **0.804 / 0.899 / 0.678 / 0.513** (defecto, estructura `auto`) | 0.663 / 0.736 / 0.530 / 0.456 (v2); 0.621 / 0.896 / 0.577 / 0.315 (V3) | oráculo por tabla 0.768 (media, prueba) | Legere en los cuatro | C.1 |
| Tablas recortadas, escaneo degradado | TEDS del escaneo simulado | **0.678** por defecto (`auto` usa SLANeXt si el fondo no es blanco); 0.688 con `xl` | 0.530 (v2), 0.577 (V3) | estructura 0.970 (oráculo de 3 modelos; `xl` 0.948) | Legere | C.1 |
| Tablas dentro de la página | OmniDocBench (prueba), TEDS | **67.2** (26-oct; V3 + bandas que añaden ≥ 5 filas; estructura 79.6) | 47.7 | 70.7 (cajas de la verdad); 100 | Legere | C.1 |
| Fórmulas en página | OmniDocBench, ED de fórmula en bloque (26 págs que Paddle terminó) | 0.232 (opt-in, V3 + Pix2Text); **0.123** con `formulanet_m` | 0.115 (no terminó 13 de 55 págs, las de más fórmulas) | 0.039 (cajas y LaTeX de la verdad) | = con `formulanet_m`; Paddle frente a Pix2Text | C.2 |
| Texto en páginas con fórmulas | OmniDocBench, ED de texto (28 págs que Paddle terminó) | **0.025** (`formulas=True` + `tablas=True`) | 0.032 | por medir (oráculo); lo que queda está en las fórmulas en línea: Legere 0.023, Paddle 0.011 | = (Legere por delante, n.s.) | C.2 |
| Fórmulas recortadas | UniMER-Test, ED | 0.150 (Pix2Text); **0.084** (`formulanet_m`, el modelo de Paddle en ONNX) | 0.094 (plus-M), 0.099 (plus-L) | 0 (teórico); el mejor medido es `formulanet_m` | = con `formulanet_m`; Paddle frente a Pix2Text | C.2 |
| Sellos (texto curvo) | 49 sellos sintéticos, CER | **0.284** (opt-in); la lectura del arco del 20-oct baja otro −0.06 a −0.15 según el banco (verificada, C.3) | 0.813 (sub-pipeline), 0.795 (completo, recall 0.08) | 0.096 (sellos rectos del mismo banco: la brecha es el arco) (con un generador ajeno: recall 0.67, CER total 0.70; tras la mejora, recall 0.89 en el banco del autor; real sin confirmar, n=4) | Legere | C.3 |
| Gráficos a tabla (opt-in: `graficos=True` o `LEGERE_GRAFICOS`; modo `hibrido` con modelo propio) | ChartQA val (n=36-60, probable dato de entrenamiento de Paddle), RMS-F1 pareado | F2 clásico 0.714-0.762 (0.24 s); híbrido 0.861; modelo propio solo 0.937 (27 s) (`benchmark/graficos/RESULTADOS-g4-oct22.md`, `RESULTADOS-f2-oct21.md`) | **0.953-0.976** (PP-Chart2Table nativo, 51-83 s) | oráculo clásico 0.958 (sintético); techo del híbrido 0.915 | **Paddle** en calidad sobre ChartQA (híbrido − Paddle −0.092 [−0.157, −0.036]; modelo solo − Paddle −0.016 [−0.056, +0.008], empate); **Legere** en costo (~200 veces menos con F2). Sintético y PlotQA: sin medición cara a cara pareada | C.4 |
| Casillas marcadas | 864 casillas sintéticas, F1 de «marcada» | **0.993** | 0.069 (OCR), 0.026 (StructureV3) | optimista: con un generador ajeno, detección 0.73 y estado correcto 0.68; en 159 páginas reales, precisión ~1 % (2 casillas ciertas de 167 detecciones) (C.5) | Legere en sintético; en real sin validar | C.5 |

### D. Salidas

| Función | Banco y métrica | Legere | Paddle | Techo | Gana | Sección |
|---|---|---|---|---|---|---|
| Markdown, texto y orden | OmniDocBench (prueba), ED | **0.0545 / 0.1760** (26-oct) | 0.091 / 0.236 | 0.0675 de contenido con segmentación ideal; orden 0 con el de la verdad | **Legere** | D.1 |
| Markdown, tablas | OmniDocBench (prueba), TEDS | **67.2** (26-oct; V3) | 47.7 | 68.6 | Legere con V3 | D.1, C.1 |
| Word | 24 págs sintéticas, TEDS / posición mediana / imágenes | **0.99** / **1.9 pt** / **1.00** | 0.83 / 123 pt / 0 | 0 pt / 1.0 / 1.0 (teórico) | Legere | D.2 |
| Excel | mismas páginas, celdas F1 / números tipados | **0.99** / **99 %** | 0.66 / 0 % | 1.0 / 100 % (teórico) | Legere | D.3 |
| JSON y salida para LLM | extracción ciega con LLM, derivados reales | sin cifra publicable | sin cifra publicable | — | **sin dato público** (Paddle: PP-ChatOCRv4, [documentación](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PP-ChatOCRv4.html), devuelve un diccionario `chat_res` sin cifra comparable) | D.4 |
| PDF buscable, transcrito, hOCR, ALTO | — | sí | no tiene | — | Legere | D.5 |

### E. VLM y LLM, F. Despliegue

| Función | Banco y métrica | Legere | Paddle | Techo | Gana | Sección |
|---|---|---|---|---|---|---|
| Documento con VLM | — | consenso VLM opt-in en renglones con campos críticos: 10/13 casos, 228 s/pág | PaddleOCR-VL: sin medir | — | sin dato | E.1 |
| Extracción de campos con LLM | — | relaciones + anclaje; el LLM va fuera | PP-ChatOCRv4: sin medir | — | sin dato | E.2 |
| Traducción con layout (opt-in: `Legere().traducir`, `legere traducir`, extra `[traducir]`) | 260 segmentos de PRUEBA (FLORES, JRC, sintético), chrF++ | es→en **65.04**, en→es **64.77** con glosario (62.84 sin él); 1.3 s/pág, 0.97 GB; 0 cifras alteradas (`benchmark/traduccion/RESULTADOS-t2c-oct22.md`) | PP-DocTranslation: sin medir (usa un LLM remoto; no hay traducción local) | referencia LLM 70.67 (es→en) y 69.69 (en→es) | **sin dato cara a cara**: no son comparables (local sin red frente a LLM remoto); Legere a −5.6 y −4.9 chrF++ de la referencia LLM | E.3 |
| Servicio HTTP | páginas/min y p99 con 1-8 clientes (sintéticas) | **33-45 pág/min**, p99 1.9-13.9 s; cola, límites, token, MCP | 14-15 pág/min, p99 4.0-38.2 s; en serie, sin tope de cola | — | Legere | F.1 |
| Entrada hostil (seguridad) | 38 casos dirigidos × 3 modos + 40 mutantes de fuzz, Docker aislado y mismos topes | 0 crashes; pico ≤ 1.3 GB; errores tipados; escape en md, hOCR, HTML, CSV y xlsx; controles bidi fuera de la capa nativa y de toda salida; JPEG truncado leído y marcado; presupuesto de tiempo (`LEGERE_MAX_SEGUNDOS`, encendido en el servicio) y tope de píxeles acumulados (`LEGERE_MAX_PIXELS_DOC`, opt-in) | 0 crashes; OOM a 8 GB (PNG de 256 Mpx); 5–6.5 GB con bombas PDF que devuelve vacías y sin aviso; `<script>` y `javascript:` crudos en md y HTML; xlsx con `=` sin `quotePrefix`; modelos sin hash fijado | topes medidos antes de decodificar, presupuesto de tiempo y escape en cada salida (alcanzado; el tope de píxeles no separa hostiles de 5000 A4 legítimas) | **Legere** | `benchmark/seguridad/RESULTADOS-vs-paddle-oct20.md`, `RESULTADOS-seg4-oct21.md` |
| Backend acelerado | — | `rapido` (OpenVINO), opt-in | HPI (OpenVINO/ORT/TensorRT) | — | **Paddle** (en 3.7.0 + ultra-infer 1.2.0 el reconocedor no compila en OpenVINO: ver 10.1.5) | F.2 |
| Idiomas | — | 113 códigos (los ~106 idiomas de Paddle más alias), 88 medidos, 62 en nivel A | 100+ ([README de PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR): «Supports 100+ languages»; los reconocedores PP-OCRv5 multilingües declaran 106, [documentación](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.md)) | — | Empate: mismos reconocedores y mismos idiomas | F.3 |

Lo que se lee de esta tabla sin adornos:

- **Paddle gana en:** calidad de gráficos a tabla sobre ChartQA (0.953-0.976 frente a 0.861 del híbrido de Legere, pero
  a 51-83 s por gráfico frente a 0.24 s del lector clásico; Legere lo tiene opt-in, C.4), el banco duro de fotometría
  por defecto (0.0928 frente a 0.1623; con rescate opt-in, 0.0964, empatan: A.5) y backend acelerado. Idiomas: empate.
- **Legere gana en:** lectura de escaneos degradados y de fotos, velocidad y RAM de la corrida final (0.844 frente a
  0.880 s/pág y 538.2 frente a 1496.1 MB con ORT; A.7), entrada hostil, orientación, layout con V3, orden de lectura,
  niveles de título, Markdown en las muestras históricas de prueba, tablas recortadas y en página, unión entre páginas,
  sellos, casillas, PDF nativo, Word, Excel, servicio HTTP y los formatos que Paddle no tiene.
- **Empatan:** página limpia, XFUND (F1), acierto de orientación de página y fórmulas (recortadas y en página) con `formulanet_m`.
- **Bancos públicos completos, 29-oct:** OmniDocBench v1.6 (1651 páginas) dio Text Edit 0.10756, TEDS 73.70,
  estructura 85.41, orden Edit 0.19917 y fórmula Edit 0.77639; olmOCR-bench (1403 PDF, 8413 pruebas) dio 45.0 % ± 1.0 %
  base y 46.7 % ± 0.9 % rasterizado. No son cara a cara con Paddle y no sustituyen las muestras históricas. Detalle en
  D.1 y `benchmark/externos/LEEME.md`; el 31-oct se midió el CDM en el contenedor `legere-cdm:v1`: Overall oficial 65.18 (base) y 76.26 (con el módulo de fórmulas opt-in).
- **Muestras históricas de OmniDocBench:** tras la re-medición del 26-oct Legere quedó delante en ajuste y prueba
  (0.046 / 0.055 frente a 0.078 / 0.091 de Paddle, no re-medido). Es otra variante y otro subconjunto: no se mezcla con
  el banco completo. La atribución está en `benchmark/markdown/RESULTADOS-atribucion-omni-oct27.md`.
- **Sin dato frente a Paddle:** VLM, ChatOCR, JSON para LLM, traducción (Legere la tiene opt-in y medida; Paddle usa un LLM remoto y no se corrió: E.3) y gráficos fuera de ChartQA (C.4).

## 2. Método común

### 2.1 Bancos

| Tipo | Banco | Licencia | Para qué se usa | Redistribución |
|---|---|---|---|---|
| Público | XFUND v1.0 (`doc-analysis/XFUND`, split `val`, 5 idiomas latinos, 150 docs) | CC BY-NC-SA 4.0 (verificada en el repositorio) | lectura de formularios | no; solo cifras agregadas (ver §13) |
| Público | DocLayNet-v1.2, partición `test` (`docling-project/DocLayNet-v1.2`) | CDLA-Permissive-1.0 | layout | no |
| Público | FinTabNet (copia OTSL) | CDLA-Permissive-1.0 en el origen (IBM); la copia OTSL declara «other» (§13) | tablas | no |
| Público | PubTabNet (copia OTSL), partición `val` | CDLA-Permissive-1.0 (anotaciones); imágenes de PubMed Central, términos propios; la copia OTSL declara «other» (§13) | tablas | no |
| Público | TabRecSet (figshare, `cropped.zip`) | CC BY-SA 4.0 (corregida: antes decía CC BY 4.0) | tablas en foto | no |
| Público | SmartDoc-QA (Zenodo 5293201) | CC BY 4.0 | fotos de celular, fotometría | no |
| Público | UVDoc benchmark (ETH Zürich) | la web no declara licencia de los datos (el código del repo es MIT): solo uso local | fotos sintéticas | no |
| Público | UniMER-Test (`wanderkid/UniMER_Dataset`) | Apache-2.0 | fórmulas | no |
| Público | OmniDocBench (`opendatalab/OmniDocBench`; muestras históricas de 191 páginas en inglés y banco completo de 1651 páginas, 755 en inglés; evaluador oficial 1.6.0) | solo investigación, no comercial (§13) | texto, orden, tablas, fórmulas | **no se redistribuye**; las cifras sí se publican |
| Público | CORD-v2 (tickets, 30 primeros de `test`) | CC BY 4.0 | fotos | no |
| Público | Declaración Universal de Derechos Humanos (`unicode-org/udhr`) | sin licencia declarada en `unicode-org/udhr` (§13) | idiomas | texto renderizado; extractos en `benchmark/idiomas/textos.json` |
| Sintético con verdad | GT fase 0 (43 bases x limpia/leve/media/fuerte = 172 imágenes) | propio; sin contenido publicado | lectura | no |
| Sintético con verdad | 24 páginas de Word/Excel, 49 sellos, 864 casillas, 132 imágenes de fotometría, bancos de orientación, arnés de unión (59+59 docs), sonda de 21 listas de títulos | propio (PIL, número de contrato siempre `202600000926`) | cada función | no |
| Real | corpus real en la carpeta local de datos | solo lectura | **solo conteos**: nunca contenido ni nombres | no |

Los 13 casos difíciles son recortes de documentos reales: se publican solo como PASA/FALLA, sin lecturas.
Dónde hay sesgo conocido, se dice en la función (el GT descartó páginas nativas dudosas; casillas y niveles de título
se afinaron sobre su propio banco sintético).

### 2.2 Métricas e intervalos

- **CER** micro (divisor = largo de la verdad, Levenshtein sobre texto aplanado) y **WER**; bootstrap pareado por
  documento, 1000 remuestras, semilla 42; delta = Legere - Paddle, «S» si el IC95 no contiene 0 (A.1). Fotos: bootstrap
  por imagen, 2000 remuestras, semilla 42.
- **XFUND:** métricas libres de orden (F1 de palabras estricto y laxo, CER libre de orden) porque la verdad por palabra no
  garantiza orden (`benchmark/publico/puntuar_xfund.py`).
- **TEDS y TEDS-estructura** (Zhong et al. 2020) con implementación propia (`benchmark/tablas/externos/teds.py`; sin
  `apted`, sin `<thead>`): no coincide al decimal con la oficial. En OmniDocBench se usa el evaluador oficial.
- **OmniDocBench:** Edit_dist de texto y de orden, TEDS de tablas; CDM de las fórmulas solo en las corridas del 31-oct (contenedor `legere-cdm:v1`); las demás miden Edit_dist.
- **mAP@0.5** y **mAP@[.5:.95]** para layout, **precisión/recall** por salto de página para la unión, **cell-F1** para
  tablas sintéticas.
- Donde no hay IC95 en la fuente (orientación, sellos, casillas, Word, Excel) no se inventa uno: son bancos sintéticos
  con n pequeño y se dice.

### 2.3 Entornos y versiones

| | Versión |
|---|---|
| Legere | 0.3.0 (las corridas son del código de oct-nov de 2026, antes de fijar el número de versión); calidad A.1 en una versión congelada del código, defaults vigentes (`det_v6_tiny`) y tiempos de 10.1 en copias de trabajo aparte; defaults del producto, nivel 2 activo, sin dominio ni LM, `LEGERE_ARENA=0`; ONNX Runtime 1.26.0 en las corridas históricas y 1.31.0 en la final de §10.1.6 |
| Paddle | `paddlepaddle 3.3.1` (la última en PyPI) + `paddleocr 3.7.0` + `paddlex 3.7.2`, con `engine="onnxruntime"` (ONNX Runtime 1.31.0, su propio venv); el motor nativo solo en pruebas aparte |
| Modelos | pares equivalentes: Legere con det PP-OCRv5 mobile + rec latín (`det_modelo=`) = brazo `v5-mobile` de Paddle; con det server = `v5-server` (los tres perfiles de Legere usan por defecto `det_v6_tiny`); el v6 medium es el defecto de PaddleOCR 3.7. Los modelos son los mismos en ambos lados donde se dice «mismos modelos» |
| Layout y tablas | PP-DocLayout-S/M/L, PP-DocLayoutV3, SLANet-plus, SLANeXt: ONNX oficiales de PaddlePaddle (Apache-2.0), sha256 fijado en `legereocr/motores/descarga.py` |

Los brazos de Paddle usan orientación de documento y de línea ON y UVDoc apagado salvo en las fotos (A.4); el brazo
`-1600` acota el lado del detector a 1600 px (A.1.4 explica por qué).

### 2.4 Hardware y tope de memoria

Ryzen 9 9900X (Zen 5; 12 núcleos, 24 hilos lógicos, VNNI), 96 GB, Windows. La máquina tenía otras cargas: los tiempos son
indicativos y las otras cargas los contaminan. Por eso:

- Los tiempos solo valen en los A/B intercalados de 10.1 (afinidad fija a 8 núcleos físicos, 8 hilos de cómputo,
  mediana de 3 rondas intercaladas). Los s/imagen de las corridas de calidad NO son comparables entre motores.
- Toda corrida pesada va con un tope duro de memoria: `benchmark/con_tope.py --gb 8`, y 8 GB por proceso (Job Object) en
  `benchmark/comparativa/medir_proceso.py`. Lo que superó ese tope antes de que existiera (Paddle server 17.0 GB, v6
  10.4 GB, mobile 4.7 GB) queda anotado como medida de aquellas corridas.
- Los bancos pequeños de funciones se corren en el mismo equipo; sus s/pág son órdenes de magnitud, no cifras de
  velocidad.

## 3. A. Núcleo OCR

### A.1 Detección y reconocimiento de líneas: lectura de páginas

**Qué se midió:** quién lee mejor el texto de una página. Tres bancos: el GT de 172 imágenes (CER), XFUND (F1 y CER
libre) y los 13 casos reales (pasa/falla).

**Por qué gana el que gana.** La ventaja de Legere es del pipeline, no de los modelos: con el mismo detector y el mismo
reconocedor (A.1.2) el pipeline aporta -0.09 de CER (preprocesado, orientación, orden de lectura, filtros). En
página limpia empatan; toda la ventaja del GT viene de las páginas leve/media/fuerte. En XFUND, casi limpio, Paddle v6 iguala
a Legere en palabras. Archivos de Legere: `legereocr/api.py` (pipeline, nivel 2), `legereocr/pre/`, `legereocr/motores/`.
Archivo:línea de Paddle: **sin fuente pública** citable por línea (esta fila se midió por resultados; el código está en https://github.com/PaddlePaddle/PaddleOCR; el código de Paddle de las otras filas
está citado en cada una).

**Techo:** no hay un oráculo de lectura para el GT. En OmniDocBench, con segmentación ideal el error de contenido es
0.0675 (Legere) frente a 0.0710 (Paddle): la lectura no es el cuello (`benchmark/markdown/RESULTADOS.md`, «Brecha de
texto»). Reconocedores más grandes no la mejoran: `rec_zh_server` 0.188 y `rec_v6_medium` 0.176 frente a 0.172 en ajuste.

**Limitaciones** (detalle en la sección 11): el GT descartó páginas nativas en que Legere daba CER > 0.15 sobre la
imagen limpia, lo que puede inflar su ventaja absoluta; XFUND es la lectura sin ese sesgo. Los asteriscos de Paddle
(server con sus defaults vacía 30 de 172 páginas) están en A.1.4.

**Reverificación final (29-oct).** Sobre el árbol integrado, Legere `equilibrado` da CER **0.04733** en las 172 imágenes:
limpia 0.02603, leve 0.02706, media 0.02623, fuerte 0.11001, nativo 0.0533 y sintético 0.02561; fuerte nativo 0.11242.
Contra Paddle v6 por defecto, el delta Legere−Paddle es **−0.08336**, IC95 [−0.10764, −0.06138] (significativo); en
limpia, −0.00969 [−0.02436, +0.00166] (empate). Contra el Paddle espejo, el delta global es −0.07451 (significativo)
y limpia sigue empatada. En XFUND (150 documentos), Legere da F1 estricto **0.8977**, F1 laxo **0.9233** y CER libre
**0.0638**; Paddle v6-1600 da 0.8961, 0.9190 y 0.0880. La ventaja laxa de Legere es +0.0043 (Paddle−Legere −0.0043,
IC95 [−0.0125, +0.0039]): empate. En CER, Legere mejora por **0.0242**, IC95 [0.0148, 0.0339]: significativo. Las tablas
detalladas de abajo conservan sus corridas históricas; no se recalcularon mezclando fechas.

**Reproducir:** ver la sección 12.

#### Método y brazos de Paddle

Método idéntico al de las mediciones anteriores: GT fase 0 (43 bases x 4 variantes = 172 imágenes), `metricas.py`
(CER micro, divisor = largo del GT, Levenshtein sobre texto aplanado), bootstrap pareado por documento 1000x,
semilla 42. Delta = CER(Legere) - CER(Paddle); negativo = gana Legere; S = IC95 no contiene 0.

Brazos de Paddle (todos con ONNX Runtime oficial `engine="onnxruntime"`, orientación de documento y de línea
ON como en su pipeline por defecto, UVDoc apagado: el corpus es plano y con UVDoc una página tarda ~100 s):

| brazo | modelos | detector |
|---|---|---|
| v5-mobile | PP-OCRv5_mobile_det + latin_PP-OCRv5_mobile_rec (= los de Legere `equilibrado`) | defaults de Paddle |
| v5-server | PP-OCRv5_server_det + latin_PP-OCRv5_mobile_rec (= los de Legere `maximo`) | defaults de Paddle |
| v6 | PP-OCRv6_medium_det + PP-OCRv6_medium_rec (el defecto de PaddleOCR 3.7) | defaults de Paddle |
| ...-1600 | los mismos | `text_det_limit_side_len=1600`, `text_det_limit_type=max` (ajustado) |

El brazo `-1600` existe porque el default de Paddle no reduce nunca la imagen y el server det falla a 8-9 MPx
(A.1.4). Es el mejor pie razonable para Paddle y lo que se usa para la comparación de recursos.

El ONNX Runtime reproduce al motor nativo: Paddle mobile por ONNX da CER 0.1478 frente a 0.1474 medido en
junio con el motor nativo (paddle 3.6).

#### A.1.1 CER / WER por estrato (172 imágenes)

| config | CER global | limpia | leve | media | fuerte | nativo | sintético | WER global |
|---|---|---|---|---|---|---|---|---|
| **Legere equilibrado (defaults vigentes, det_v6_tiny)** | **0.0477** | 0.0261 | 0.0271 | 0.0264 | 0.1112 | 0.0534 | 0.0267 | 0.1047 |
| Legere maximo (defaults vigentes, det_v6_tiny) | 0.0487 | 0.0261 | 0.0271 | 0.0264 | 0.1151 | 0.0545 | 0.0274 | 0.1066 |
| Legere maximo (det_server, anterior) | 0.0508 | 0.0260 | 0.0272 | 0.0273 | 0.1226 | 0.0565 | 0.0302 | 0.1064 |
| Legere equilibrado (det_mobile, anterior) | 0.0572 | 0.0280 | 0.0276 | 0.0290 | 0.1443 | 0.0619 | 0.0403 | 0.1141 |
| Paddle v5-server-1600 | 0.1178 | 0.0349 | 0.0504 | 0.0757 | 0.3101 | 0.1231 | 0.0983 | 0.1706 |
| Paddle v6-1600 | 0.1307 | 0.0357 | 0.0502 | 0.0949 | 0.3419 | 0.1257 | 0.1488 | 0.1801 |
| Paddle v6 (defecto) | 0.1404 | 0.0316 | 0.0510 | 0.0730 | 0.4061 | 0.1426 | 0.1325 | 0.1859 |
| Paddle v5-mobile (defecto) | 0.1478 | 0.0391 | 0.0542 | 0.0812 | 0.4168 | 0.1523 | 0.1314 | 0.1972 |
| Paddle v5-mobile-1600 | 0.1538 | 0.0326 | 0.0576 | 0.0892 | 0.4356 | 0.1606 | 0.1290 | 0.2081 |
| Paddle v5-server (defecto) | 0.2283 | 0.0396 | 0.2427 | 0.1842 | 0.4465 | 0.1649 | 0.4589 | 0.2795 |

La última fila no es una medida de calidad del modelo: es el fallo de configuración descrito en A.1.4.

#### A.1.2 (a) Mismos modelos: lo que aporta el pipeline de Legere

Delta de CER (Legere - Paddle) con IC95 pareado. Mismo detector y mismo reconocedor; solo cambia el pipeline
(preprocesado, orientación, orden de lectura, filtros).

| par | global | limpia | leve | media | fuerte |
|---|---|---|---|---|---|
| equilibrado - v5-mobile | -0.0906 [-0.114,-0.068] S | -0.0111 [-0.024,-0.0001] S | -0.0266 S | -0.0522 S | -0.2725 [-0.353,-0.193] S |
| equilibrado - v5-mobile-1600 | -0.0965 [-0.117,-0.077] S | -0.0047 ns | -0.0300 S | -0.0602 S | -0.2913 [-0.367,-0.227] S |
| maximo - v5-server-1600 | -0.0670 [-0.085,-0.049] S | -0.0088 ns | -0.0232 S | -0.0484 S | -0.1875 [-0.241,-0.137] S |
| maximo - v5-server (defecto) | -0.1775 [-0.236,-0.129] S | -0.0135 S | -0.2155 S | -0.1569 S | -0.3239 S |

#### A.1.3 (b) Defecto de calidad de cada uno: lo que recibe un usuario

| par | global | limpia | leve | media | fuerte |
|---|---|---|---|---|---|
| equilibrado - v6 (defecto) | -0.0832 [-0.106,-0.063] S | -0.0036 ns | -0.0234 S | -0.0440 S | -0.2617 [-0.343,-0.189] S |
| maximo - v6 (defecto) | -0.0896 [-0.111,-0.069] S | -0.0055 ns | -0.0238 S | -0.0456 S | -0.2834 [-0.362,-0.210] S |
| equilibrado - v6-1600 | -0.0735 [-0.097,-0.052] S | -0.0078 ns | -0.0226 S | -0.0659 S | -0.1976 [-0.265,-0.137] S |
| maximo - v6-1600 | -0.0799 [-0.103,-0.059] S | -0.0097 ns | -0.0230 S | -0.0676 S | -0.2193 [-0.284,-0.161] S |
| equilibrado tiny - v6 (defecto) | -0.0927 [-0.116,-0.072] S | -0.0055 ns | -0.0239 S | -0.0466 S | -0.2949 [-0.378,-0.222] S |
| equilibrado tiny - v6-1600 | -0.0830 [-0.108,-0.061] S | -0.0097 ns | -0.0231 S | -0.0685 S | -0.2308 [-0.301,-0.169] S |
| equilibrado tiny - v5-server-1600 | -0.0701 [-0.087,-0.054] S | -0.0088 ns | -0.0233 S | -0.0493 S | -0.1989 [-0.254,-0.148] S |

Las filas «tiny» son los defaults vigentes (`det_v6_tiny`); `maximo` tiny da deltas iguales a ±0.004.

Lectura: Legere gana con significancia en el global y en leve/media/fuerte contra todo Paddle; en limpia empatan
(salvo contra el mobile por defecto, donde Legere gana por poco). Paddle v6 mejora a su v5 mobile en limpia
(0.0316 frente a 0.0391) y media, pero no cierra la brecha en fuerte (0.41 frente a 0.11-0.14).

**Texto justificado: partir por huecos solo para el reconocedor (opt-in, no entra por defecto).** La variante parte la
línea por sus huecos entre palabras para leerla y la vuelve a unir; las cajas de salida conservan su geometría. Se
reactivó con una compuerta de calidad y **la falla**. A favor: XFUND, CER libre 0.0673 a 0.0609 (-0.0064, IC95
[-0.0098, -0.0037]); OmniDocBench, texto igual y orden 0.1899 a 0.1916 (no significativo); Word, p90 de posición en limpio
5.40 a 5.16 pt; en 50 páginas adversas no explota el número de líneas y la bolsa de palabras baja de 0.0374 a 0.0172. En
contra: en las 172 imágenes de verdad el CER sube de 0.04768 a 0.04916 (+0.00148, IC95 [+0.00055, +0.00247]; 47
imágenes peor y 30 mejor). Por eso sigue opt-in (`LEGERE_PARTIR_HUECOS=1`). Paddle no tiene esta función y no se corrió.
Techo: sin dato. Pendiente: entender qué cambia en las 47 imágenes que empeoran; XFUND y Markdown se midieron con una
versión previa del paso de re-unir.

#### A.1.4 Hallazgo: Paddle v5 server det con sus defaults falla en página grande

Con el detector server y los defaults (sin reducir la imagen), 30 de las 172 imágenes (8.4-9.4 MPx) devuelven
**cero líneas** (CER 1.0); el mobile no pierde ninguna. Se reprodujo con el motor nativo de Paddle (2 de 2
imágenes vacías), así que no es un artefacto del ONNX Runtime. Con `text_det_limit_type=max, side_len=1600`
las mismas imágenes dan 21 y 58 líneas, 3.2 s y 2.2 GB. Efecto en el CER global: 0.2283 -> 0.1178.
La memoria es la otra cara: pico 17.0 GB (ONNX Runtime, 172 imágenes) y 32-45 GB con el motor nativo (corridas
abortadas por el tope de 8 GB de memoria, por eso no hay cifra nativa completa); con el lado acotado, 4.3 GB.
Para la comparación de recursos se usa por tanto el brazo `-1600`.

#### A.1.5 Los 13 casos (recortes reales; solo PASA/FALLA, sin lecturas)

Mismo criterio que el arnés local de los 13 casos (`probar.py` (no publicado), `propiedades.cumple` sobre la lectura unida;
carpeta no versionada porque contiene recortes de documentos reales).
Los brazos `-1600` dan lo mismo que los de defecto.

| caso | Legere eq | Legere max | Legere eq + beam `texto` (dominio, opt-in) | Paddle v5-mobile | Paddle v5-server | Paddle v6 |
|---|---|---|---|---|---|---|
| c01a | pasa | pasa | pasa | pasa | pasa | pasa |
| c01b | pasa | pasa | pasa | falla | falla | falla |
| c01c | pasa | pasa | pasa | pasa | falla | falla |
| c02a | pasa | pasa | pasa | pasa | pasa | falla |
| c03a | pasa | pasa | pasa | pasa | pasa | pasa |
| c03b | pasa | pasa | pasa | pasa | falla | pasa |
| c03c | pasa | pasa | pasa | pasa | pasa | pasa |
| c04a | pasa | pasa | pasa | pasa | pasa | pasa |
| c04b | falla | falla | pasa | falla | falla | falla |
| c04c | pasa | pasa | pasa | pasa | pasa | pasa |
| c04d | falla | falla | pasa | pasa | pasa | pasa |
| c04e | falla | falla | falla | falla | falla | falla |
| c05a | pasa | pasa | pasa | falla | falla | falla |
| **total** | **10/13** | **10/13** | **12/13** | **9/13** | **7/13** | **7/13** |

**Diagnóstico de los que fallan (20-oct, `benchmark/casos/RESULTADOS-casos-oct20.md`).** Los tres fallan en el
reconocimiento, no en la detección:
- **c04d:** Paddle v5-mobile usa el mismo reconocedor que Legere y lo pasa por el lado en que cae una decisión marginal
  (−0.3 nats). La caja de Paddle pasada por el reconocedor de Legere también falla. Varía con la geometría: 12 de 17
  variantes de caja lo pasan.
- **c04b:** el modelo queda a ~1 nat.
- **c04e:** el mejor de 7 reconocedores × 10 geometrías queda a −8.2 nats. No se puede con los modelos actuales.

Refutados, porque ninguno pasa c04d sin romper otro caso:
- variar el margen del ajuste vertical;
- apagar el ajuste y el preprocesado;
- releer con 4 vistas.

El nuevo `LEGERE_BEAM=texto` relee con el LM del dominio las líneas sin cifras. Rechaza el cambio si mete un dígito o
cambia más de 2 letras. Resultados:
- 12/13;
- GT −0.0002 [−0.0004, −0.0001];
- XFUND F1 laxo −0.0007, significativo. Por esa pérdida es opt-in. Sin la guarda de sustitución, el CER libre de
  XFUND subía de 0.067 a 0.105.

`rec_v6_small` o `rec_v6_medium` del catálogo dan 11/13.

**Verificación independiente (`benchmark/beam/VERIFICACION-beam-texto-oct20.md`): confirmado con reparos.**
- **13 casos:** se reproduce, 10 → 12. Los dos casos ganados son una palabra legal que el LM ya conoce.
- **240 páginas sintéticas nuevas:** CER −0.0015 [−0.0021, −0.0009] y ninguna categoría empeora. Hay 503 palabras corregidas
  y 31 rotas; las siglas son lo peor (11 rotas, 76 corregidas). El vocabulario se parece al del LM, así que en léxico nuevo
  la ganancia es menor.
- **Costo:** +14 % de tiempo, misma RAM.
- **78 páginas reales:** cambia ~2 % de las líneas, casi siempre una letra, y ninguna página pierde texto.
- **Sin `pyctcdecode`:** antes rompía cada página. Ya cae a greedy con un aviso.

Sigue siendo opt-in por la pérdida en XFUND.

#### A.1.6 Benchmark público no filtrado por Legere: XFUND

- **Qué es:** XFUND (Microsoft, `github.com/doc-analysis/XFUND`, release v1.0), formularios escaneados con
  verdad por palabra. Se usó el split `val` de los 5 idiomas latinos (es, pt, fr, it, de), los **primeros 30
  documentos de cada idioma = 150 documentos, 45 954 palabras**. Nadie lo usó para filtrar el GT ni para ajustar
  Legere.
- **Licencia:** CC BY-NC-SA 4.0 (README del repositorio). Uso aquí: solo evaluación; los datos NO se
  redistribuyen ni se commitean (solo cifras agregadas). Quien reproduzca debe aceptar esa licencia, incluida
  su cláusula no comercial.
- **Descarga y seguridad:** `https://github.com/doc-analysis/XFUND/releases/download/v1.0/<idioma>.val.{json,zip}` a
  `<descargas>\xfund\`, sha256 anotados abajo, extracción con script propio (solo `.jpg`, rutas comprobadas).
  Los zip contienen 50 `.jpg` cada uno y nada más.
- **Métrica:** la verdad por palabra no garantiza orden de lectura, así que se usan métricas **libres de orden**
  (`benchmark/publico/puntuar_xfund.py`): F1 de palabras como bolsa (estricto: coincidencia exacta; laxo: tras
  casefold y sin signos en los bordes) y un "CER libre de orden" (palabras exactas emparejadas primero; las
  restantes por similitud de Levenshtein >= 0.5; borrados e inserciones cuentan). IC95 pareado por documento,
  bootstrap 1000x, semilla 42.

| motor | F1 estricto | F1 laxo | CER libre | es | pt | fr | it | de |
|---|---|---|---|---|---|---|---|---|
| Legere equilibrado (defaults vigentes, det_v6_tiny) | 0.8957 | 0.9221 | 0.0672 | 0.953/0.042 | 0.933/0.061 | 0.884/0.107 | 0.896/0.091 | 0.945/0.034 |
| Legere maximo (det_server, anterior) | 0.8955 | 0.9229 | 0.0658 | 0.952/0.043 | 0.938/0.062 | 0.888/0.103 | 0.894/0.086 | 0.946/0.033 |
| Legere equilibrado (det_mobile, anterior) | 0.8912 | 0.9172 | 0.0735 | 0.947/0.046 | 0.931/0.063 | 0.882/0.113 | 0.887/0.100 | 0.944/0.042 |
| Paddle v6-1600 | 0.8961 | 0.9190 | 0.0880 | 0.936/0.072 | 0.910/0.103 | 0.894/0.114 | 0.911/0.103 | 0.948/0.043 |
| Paddle v5-server-1600 | 0.8819 | 0.9069 | 0.1078 | 0.946/0.056 | 0.903/0.118 | 0.871/0.164 | 0.881/0.142 | 0.939/0.055 |
| Paddle v5-mobile-1600 | 0.8676 | 0.8920 | 0.1268 | 0.920/0.090 | 0.895/0.124 | 0.864/0.158 | 0.866/0.172 | 0.923/0.078 |
| Paddle v5-mobile (defecto) | 0.8573 | 0.8816 | 0.1437 | 0.905/0.110 | 0.870/0.169 | 0.865/0.160 | 0.854/0.189 | 0.930/0.071 |

Las columnas por idioma son "F1 laxo / CER libre". Deltas pareados (motor - Legere; en F1 positivo = mejor el
motor, en CER libre negativo = mejor el motor):

| par | dF1 laxo (IC95) | dCER libre (IC95) |
|---|---|---|
| Paddle v5-mobile-1600 - equilibrado (mismos modelos) | -0.0252 [-0.036,-0.015] S | +0.0533 [0.039,0.068] S |
| Paddle v5-server-1600 - maximo (mismos modelos) | -0.0160 [-0.028,-0.005] S | +0.0420 [0.029,0.057] S |
| Paddle v6-1600 - equilibrado | +0.0018 [-0.006,0.010] ns | +0.0145 [0.005,0.025] S |
| Paddle v6-1600 - maximo | -0.0039 [-0.012,0.005] ns | +0.0222 [0.012,0.033] S |
| Paddle v6-1600 - equilibrado tiny (defaults vigentes) | -0.0031 [-0.011,0.005] ns | +0.0208 [0.011,0.030] S |
| Paddle v5-mobile (defecto) - equilibrado tiny | -0.0405 [-0.056,-0.026] S | +0.0765 [0.057,0.096] S |
| maximo - equilibrado | +0.0057 [0.003,0.009] S | -0.0077 [-0.015,-0.002] S |

Lectura: en formularios limpios Paddle v6 iguala a Legere en acierto de palabras; Legere conserva ventaja en
errores de carácter y es más estable entre idiomas (Paddle v6 gana en fr e it por F1, pierde en es y pt). La
ventaja grande del GT fase 0 es de las páginas degradadas, que XFUND casi no contiene.

sha256 de lo descargado (para comprobar el mismo paquete):

```
8c0994e9132396d80175da9261dba5c3cb4f8083139b92c02bd30b4e5401aa0c  es.val.zip   780acc900d7996210819ed4a205b32f64bc0e4ee3d1088de0e8e67fa7fe4139d  es.val.json
4c50146dfa75afa3dcacf4c850fb54359bf28e221ffb779eb4957c4d226535f6  pt.val.zip   10fd07ef1d9f66b0d72e55cb329a0172eee408d62e6f1dd271e1ff1a95a06c7b  pt.val.json
596857f8b51ed827b0c7ef2160eeb05bfd3cf15de9edc9e53ef547834e8f39b0  fr.val.zip   67f031aff9be4df9563dd3ef820e95ef9e62a25b8a6b1a22b4f247c60ea2356c  fr.val.json
4e2232d9abb562bbd2b394cf8a2932ceda20f7402eeb61a7ef65859bbead9d16  it.val.zip   3a3d505790607b7cf3e2c581c29ba317abec9a4059f04f378cbb8c3fba47bb7a  it.val.json
13dd9929bf6854a4c6a97889c277358b803609043a1e35335a8e2a1ac3f3eccc  de.val.zip   c51f7b1de2622ec404ac46a457bcf3dad57894df45962b3a2b23608a66c9f230  de.val.json
```

### A.2 Orientación de página (0/90/180/270)

**Qué se midió** (`benchmark/orientacion/RESULTADOS.md`): acierto de giro y CER sobre 96 páginas del corpus GT (12 ids x
limpia y media x 4 giros), y falsas alarmas en los 13 casos reales sin girar. Paddle = PaddleOCR 3.7 con ONNX Runtime,
PP-OCRv5 server det+rec, doc_ori y textline_ori ON, lado del detector a 1600 px.

| Métrica | Legere | Paddle | Techo |
|---|---|---|---|
| Acierto 0/90/180/270 | 24/24 en cada giro | 24/24 en cada giro | — |
| CER medio (giros 0/90/180/270) | **0.030 / 0.029 / 0.028 / 0.033** | 0.058 / 0.057 / 0.063 / 0.050 | — |
| Páginas reales giradas por error (13 casos) | **0/13** | 5/13 | 0 |

**Por qué gana el que gana.** El clasificador es el mismo (PP-LCNet doc_ori, `inference.yml` resize_short 256, recorte
224): en acierto empatan. Legere añade un candidato y lo verifica con el reconocedor
(`legereocr/motores/giro.py`); Paddle gira sin verificar (`paddlex/.../doc_preprocessor/pipeline.py:171-176`) y falla en
recortes pequeños (2 de 13 casos reales girados 180° por error). El CER de Paddle mezcla orientación y reconocedor v5
server (peor con tildes): la diferencia de CER no es solo de orientación.

**Mejora del 20-oct** (`benchmark/orientacion/RESULTADOS-orient-oct20.md`), por defecto; `LEGERE_GIRO_MASA=0` la apaga. Se midió
en bancos más grandes, con cada página en 4 giros.

- **Defecto encontrado:** 3 de 191 páginas derechas de OmniDocBench se giraban de lado (dos de libro, una con matrices). La
  verificación lateral solo comparaba el candidato con su opuesto y nunca miraba la página tal como estaba.
- **Arreglo:** una compuerta de masa. Si en la orientación actual hay al menos 3 veces más texto en línea que en la
  candidata, no se gira. Las páginas degradadas con texto solo en la candidata se rescatan.
- **Resultados:**

  | Banco | Antes | Después | IC95 de la diferencia |
  |---|---|---|---|
  | GT | 674/688 | **688/688** | ajuste +0.0225 [+0.0056, +0.0449] |
  | OmniDocBench | 756/764 | **759/764** | páginas derechas 188 → 191 de 191 |

  - Ninguna página empeora.
  - XFUND, el CER del GT y 47 imágenes de casos reales quedan idénticos.
- **Quedan:** 5 páginas de OmniDocBench sin girar (un periódico a 90° y a 270°, y una nota casi vacía). Costo: una detección
  más a 800 px cuando hay candidato lateral, sin medir con la máquina sin otras cargas.
- **Verificación independiente** (`benchmark/verificacion/orient-oct20/RESULTADOS.md`): confirmada, sin daño en 523 casos
  nuevos. Con la compuerta y sin ella, el resultado es idéntico:

  | Banco | Acierto |
  |---|---|
  | Páginas apaisadas escaneadas en vertical | 160/160 |
  | GT en lienzo apaisado | 120/120 |
  | Rejillas densas | 113/120 |
  | Páginas escasas: portada con logo, firma, sello, tabla chica | **188/240** |

  - El menor cociente de un giro correcto fue 227, frente al umbral de 0.3.
  - En 163 páginas reales la decisión no cambia. La detección extra se dispara en el 0.6 %.
  - **Límite preexistente:** páginas con poco texto (52 de 240 fallan) y giros de 180° en rejillas densas.

**Limitaciones:** banco sintético con giros aplicados a páginas del corpus; 13 casos reales sin giro. Lo único de Paddle
sin equivalente en Legere es la orientación por región de tabla con doc_ori sobre el recorte
(`table_recognition/pipeline_v2.py:1316-1330`, solo en su pipeline de tablas).

**Reproducir:** `benchmark/orientacion/bancos.py`, `correr_motor.py` y `resumen.py`.

### A.3 Orientación de línea (180°, vertical, texto girado en celda)

**Qué se midió** (`benchmark/orientacion/RESULTADOS.md`): recall de palabras en líneas a 180° (16 imágenes), en texto
vertical dentro de celda (18), y en páginas mixtas con tabla, margen y sello (16).

| Banco (métrica) | Legere | Paddle | Techo |
|---|---|---|---|
| Líneas a 180°: recall girado / normal | **1.000 / 1.000** (0.940 antes del rescate) | 0.271 / 0.914 | 1.0 |
| Vertical en celda: recall vertical / horizontal | **0.994** / 0.982 | 0.861 / 0.524 | 1.0 |
| Mixtas: tabla / margen / sello | **1.0 / 1.0 / 1.0** | 0.870 / 0.750 / 0.562 | 1.0 |
| Líneas volteadas por error (13 casos reales) | **0/13** | 5/13 | 0 |

**Por qué gana el que gana.** Paddle aplica textline_ori x1_0 a TODOS los recortes (`ocr/pipeline.py:431-442`), sin
umbral ni verificación, con el recorte aplastado a 160x80 (`inference.yml` ResizeImage [160, 80]: pierde la proporción):
no ve las líneas largas boca abajo y voltea mal las celdas cortas. Legere usa ch_PP-LCNet_x0_25 con proporción
conservada y relleno (`legereocr/motores/orientacion.py::preparar_linea`), solo en recortes con ratio >= 2, umbral 0.9, y
acepta el giro solo si el CTC lo confirma por `MARGEN_VOLTEO` (`legereocr/api.py::_aplicar_volteo_verificado`). El
rescate de líneas flojas (`LEGERE_ORI_RESCATE`, apagable con `=0`) lee volteadas las líneas con lectura directa < 0.6 que
textline_ori no propuso y las acepta si la volteada saca >= 0.85. Ambos tumban la línea vertical igual
(`rot90` si alto >= 1.5 ancho: `reconocimiento.py::recortar_caja`, `crop_image_regions.py:207`).

**Compuerta del rescate:** CER GT 0.04768 con y sin rescate (0 de 172 textos distintos); XFUND 0 de 150 distintos; 13
casos sin cambio.

**Limitaciones:** banco sintético; la ganancia sobre documentos reales con celdas giradas no está probada (no hay
corpus); `giro_celda` conserva 2 de 3 celdas verticales (una de 2 letras). Los ms/pág del banco son ruido de carga.

**Reproducir:** `benchmark/orientacion/` (los mismos tres scripts de A.2).

### A.4 Fotos: enderezado (UVDoc) y perspectiva

**Qué se midió** (`benchmark/fotos/RESULTADOS-FOTOS.md`): CER medio por imagen en tres bancos, con IC95 por bootstrap de
imágenes. Paddle = PP-OCRv6 medium con su preprocesador por defecto (doc_ori + UVDoc, siempre encendidos) y sin él.
Legere `auto`; «nada» = `LEGERE_FOTO=0`.

| Banco (n) | Legere nada | Legere (defecto) | Paddle sin preproc. | Paddle doc_ori+UVDoc | Delta Legere - Paddle [IC95] |
|---|---|---|---|---|---|
| UVDoc benchmark, prueba (25), verdad regenerada (27-oct) | 0.162 | **0.0812** | 0.359 | 0.321 | -0.240 [-0.365, -0.130] (contra Paddle sin preproc.: -0.278 [-0.393, -0.158]) |
| UVDoc benchmark, prueba (25), verdad anterior (cifras del 20-oct, solo histórico) | 0.151 | 0.081 | 0.359 | 0.321 | -0.240 [-0.365, -0.131] |
| SmartDoc-QA (30) | 0.209 | **0.167** (22-oct; re-medido el 26-oct: **0.1474**) | 0.699 | 0.251 | -0.084 [-0.159, -0.018] (con la cifra del 22-oct) |
| CORD, tickets (30) | 0.157 | **0.137** (22-oct; re-medido el 26-oct: **0.0901**) | 0.192 | 0.229 | -0.093 [-0.160, -0.028] (con la cifra del 22-oct) |

Techo: **—** (la lectura de la misma página plana es la referencia solo en el banco UVDoc). Tiempo medio por página
(máquina con otras cargas, orden de magnitud): Legere 8.2 / 5.6 / 1.0 s frente a Paddle con UVDoc 15.5 / 30.0 / 3.6 s.

**Por qué gana el que gana.** Es el mismo UVDoc (`PaddlePaddle/UVDoc_onnx`, Apache-2.0) a resolución completa; no hay
nada que portar de PaddleX: la entrada completa (`image_unwarping/predictor.py:66-67,86`) y el postproceso del mapa
(`image_unwarping/processors.py:84-90`, sin redondear ni acotar; Legere sí en `legereocr/pre/foto.py:258`) son
equivalentes. La diferencia es de **activación**: Paddle lo aplica SIEMPRE (`OCR.yaml:12-13`,
`pipelines/ocr/pipeline.py:231-236`) y en CORD le empeora (0.192 a 0.229); Legere solo corrige cuando detecta foto
(anillo de brillo medio, `pre/foto.py`) y deja intacto el escaneo limpio.

**Nota del 27-oct (UVDoc).** La verdad del banco UVDoc se regeneró el 26-oct (cambia en 9 de 25 páginas), pero NO explica que Legere pasara de 0.081 a 0.0897: las mismas lecturas dan 0.0894 con la verdad anterior y 0.0897 con la nueva, y la corrida del 22-oct ya daba 0.0891. El cambio era de Legere: la bisección lo atribuyó a un cambio previo (21-oct, `niveles_tras_aplanado`, calibrado con sombra y tinta lavada), que en fotos se activaba por el desenfoque y el JPEG (22 de 25) y engrosaba los trazos (+0.0082 [+0.0022, +0.0158]). Arreglado el 27-oct (en fotos exige razón tinta/papel >= 0.7): UVDoc 0.0812, sin cambio en SmartDoc-QA, CORD, el banco de fotometría ni en 199 páginas con verdad del banco de restauración (`benchmark/fotos/RESULTADOS-uvdoc-regresion-oct27.md`). Las cifras de Legere de abajo (0.0897) son de antes del arreglo. Paddle se volvió a medir el 27-oct sobre las mismas 25 páginas con esa verdad nueva (PP-OCRv6 medium con ONNX Runtime, 8 hilos, bajo tope de 8 GB) y Legere `auto` con el mismo script: Paddle da **0.3213** con doc_ori+UVDoc y **0.3590** sin preprocesado, es decir, a tres decimales, las cifras del 20-oct (0.321 y 0.359): el cambio de verdad no mueve a Paddle, así que esas cifras siguen vigentes y la comparación ya es pareada. Delta pareado (bootstrap de imágenes, 2000 remuestreos) Legere − Paddle: −0.232 [−0.357, −0.120] contra doc_ori+UVDoc y −0.269 [−0.387, −0.151] contra sin preprocesado; Legere gana con significancia en ambos brazos. Tiempos con carga (no publicables): Legere 2.7 s/pág frente a Paddle 5.2 s con UVDoc y 4.1 s sin él. Reproducir: `benchmark/fotos/medir_legere_banco.py`, `medir_paddle_fotos.py --variante sin|uvdoc` y `puntuar_fotos.py` sobre las 25 páginas de UVDoc.

**Limitaciones:** en el banco UVDoc la verdad es la lectura de Legere sobre la textura plana (contra la plana de cada
motor, Paddle UVDoc 0.131 y sin preproc. 0.264 frente a 0.081: el orden no cambia). Fotos sintéticas, no de celular
reales (DocUNet y DIR300 no entraron). Una foto sobre mesa blanca o con la página llenando el cuadro no se detecta. 10
de 43 páginas `fuerte` del GT se marcan como foto (y UVDoc las mejora, CER 0.1551 a 0.1207). La geometría cambia al
corregir: el PDF buscable usa la imagen corregida.

**Reproducir:** `benchmark/fotos/armar_banco.py`, `medir_legere_banco.py`, `medir_paddle_fotos.py`, `puntuar_fotos.py`.

### A.5 Restauración de imagen antes del OCR y fotometría extrema

**Qué se midió** (`benchmark/restauracion/RESULTADOS.md`): (1) el estrato `fuerte` del GT y qué lo limita; (2)
fotometría extrema: 132 imágenes sintéticas (6 páginas x 22 condiciones: tinta tenue, página oscura, lavada, poca luz,
sombras) más 30 fotos reales de SmartDoc-QA.

| Banco | Legere | Paddle | Techo |
|---|---|---|---|
| GT `fuerte` (43 págs), CER | **0.111** por defecto; 0.079 con `LEGERE_PLIEGUES=1` (opt-in) | 0.31 (v5 server `-1600`), 0.34 (v6 `-1600`), 0.41-0.42 (defectos) | 0.026 (las mismas páginas limpias) |
| Fotometría extrema, 132 imágenes, CER | **0.0063** (antes 0.0211) | 0.0251 | por medir (la misma página sin daño) |
| SmartDoc-QA (30 fotos), CER | **0.054** | 0.625 | — |
| Tinta tenue (rango papel-tinta 15) | 0.019 (antes 0.319) | 0.019 | — |

El último número medido de la fotometría es el de la versión congelada (niveles de papel y tinta por zona, defecto con
bandera, `LEGERE_NIVELES_ZONA=0` apaga). Delta de los niveles por zona: -0.0148 [-0.0355, -0.0006] frente a la receta
anterior; sobre SmartDoc, neutro (-0.0009, n.s.).

**Por qué gana el que gana.** Paddle no restaura nada (solo orientación y UVDoc); Legere diagnostica la página y aplica
recetas clásicas (gamma, CLAHE, fondo, ruido, afilado, Sauvola, reescalado de letra chica). Sin `pre` el `fuerte` sube
de 0.111 a 0.217 (delta +0.106, IC95 [+0.053, +0.155]). El techo del estrato NO está en la fotometría: todos los tipos de
daño salvo el pliegue suman <= +0.015 sobre la limpia, y el pliegue (`Folding` de augraphy) aporta el 96 % del exceso (25
páginas con pliegue: CER 0.170; las 18 sin pliegue: 0.036). Lo que baja el pliegue es UVDoc compuertado por la
rectitud del polígono de DBNet (`legereocr/motores/lineas_curvas.py`, umbral 0.35). Con UVDoc (`LEGERE_PLIEGUES=uvdoc`)
el fuerte pasaba de 0.1112 a 0.0794; desde el 20-oct `LEGERE_PLIEGUES=1` rectifica las columnas sin modelo
(`legereocr/pre/columnas.py`: cada columna se desplaza en vertical para enderezar las líneas, dos candidatas y gana la
de más confianza total): fuerte 0.1112 → 0.0391 (IC95 [−0.112, −0.038]; oráculo 0.0311, referencia sin daño 0.026);
limpia/leve/media idénticas (129 de 129) (`benchmark/danada/RESULTADOS-danada-oct20.md`). **Verificación independiente**
con deformaciones propias (301 páginas, 7 tipos): −0.028 [−0.038, −0.017] en total, significativa en columnas (−0.079),
cilindro (−0.072) y libro (−0.018); sin efecto en diagonal, arruga, perspectiva y horizontal; 23 de 122 páginas que
cambian empeoran (peor caso +0.28, diagonal). Parte de la ganancia del banco GT viene de que el `Folding` de augraphy
desplaza el texto justo por columnas. En fotos reales deformadas no hace nada (UVDoc 50: 0.0901 → 0.0895; SmartDoc 30
idéntico), y 0 disparos en 80 páginas reales y 168 de XFUND. El PDF buscable usa la imagen rectificada (`Transformacion`
no modela el desplazamiento por columnas). Paddle trata el texto curvo solo con `det_box_type="poly"` y
homografía a trozos (`components/common/crop_image_regions.py:525-580`; por defecto es «quad»). Los niveles por zona
(`legereocr/pre/niveles.py`) arreglan la tinta tenue y «lavada con sombra».

**Limitaciones y negativos:** DocRes (apariencia) no mejora (+0.010 n.s.) a 20-110 veces el costo; Retinex rompe las
fotos reales (SmartDoc 0.096); el alabeo clásico por rejilla empeora (+0.098). **Los pliegues reales casi no existen**:
en 284 páginas del corpus real solo 1 tiene >= 3 líneas no rectas (27 de 15 600 líneas, 0.17 %), por eso
`LEGERE_PLIEGUES=1` es opción y no defecto. Poca luz extrema (ll18) queda en 0.075 (Paddle 0.495). La fotometría 2 sigue
abierta; el techo de la fotometría (CER de las mismas páginas sin daño) está por medir.

**Fotometría 2: rescate por confianza total** (20-oct, `benchmark/restauracion/fotometria/RESULTADOS-fotometria-oct20.md`,
**opt-in** desde la verificación, con `LEGERE_FOTOMETRIA_RESCATE=1`; ver abajo).

Banco duro: 186 imágenes sintéticas con 31 condiciones y semillas 50000+. Ahí Paddle (0.107) leía mejor que Legere (0.189).
El oráculo de 36 recetas por imagen llega a 0.0683.

El rescate se dispara en estas páginas:
- rango papel-tinta mínimo;
- subexpuestas;
- tinta tenue;
- primera lectura floja.

En ellas lee hasta 5 recetas de niveles/curva, y gana la de más confianza total, incluida la lectura que ya había.

| Banco | Sin rescate | Con rescate | Diferencia (IC95) |
|---|---|---|---|
| Banco duro, fuera de muestra | 0.1805 | 0.0997 | −0.081 (−0.136 a −0.036); Paddle 0.0928 |
| GT 172, todo (CER de este informe, otra agregación que la de la fila 32) | 0.0540 | 0.0484 | −0.0055 (−0.0121 a −0.0008) |
| GT 172, estrato fuerte | 0.1189 | 0.0968 | limpia, leve y media: idénticas |

Las limpias salen idénticas, XFUND da 250 de 250 idénticos y SmartDoc −0.0003.

**Verificación independiente** (`benchmark/restauracion/fotometria/VERIFICACION-fotometria-oct20.md`): la ganancia se
confirma con otro generador.
- Banco duro nuevo: 0.1152 → 0.0396, −0.0756 [−0.1197, −0.0344]. Banco moderado: sin cambio. 13 casos: igual.
- Coordenadas correctas.
- **Costo en 150 páginas escaneadas reales: 1.84× el tiempo total.** Dispara en el 17 %, lee hasta 5 recetas completas y
  adopta solo en el 4 %.
- Una compuerta por diagnóstico perdía casi toda la ganancia, que está en la sombra.
- Por eso es **opt-in**. Siguen abiertas tres condiciones donde gana Paddle: xe, j8 y e180+. Para el estrato fuerte de
Paddle no hay cifra con **fuente pública**: aquí se usan los CER medidos de 2.1 (0.31-0.42).

**Ampliar en vez de reducir** (`benchmark/resolucion/RESULTADOS-SR.md`). Tres ideas medidas, ninguna se adopta:
(1) superresolución de las líneas dudosas antes del re-OCR (Real-ESRGAN x2 o Lanczos + afilado, en vez del Lanczos x2
actual): CER idéntico en GT 172 (0.0477), en el mismo GT a baja resolución (0.0820) y en tinta tenue/poca luz (0.0200),
a ~22 s por línea con la máquina cargada; el re-OCR casi nunca cambia una línea con efecto en el CER. (2) Re-detección
con un detector mayor en las páginas difíciles, medida como cota superior (det_v6_medium siempre): sin mejora
significativa y peor en GT. (3) Detector a 200 dpi en vez de 150: XFUND mejora -0.0037 [-0.0060, -0.0015] de CER, pero
GT sube +0.0025 [-0.0034, +0.0113] (n.s.) y la compuerta exige los dos; queda como opción con `LEGERE_DET_DPI=200`.

**Escalada con selector** (opt-in `LEGERE_ESCALAR=1`, elección `texto`). Releer a mayor escala las páginas con muchas
líneas de baja confianza y quedarse con la pasada que da más texto confiable.
- Base `equilibrado`: GT 0.0477 → 0.0446 [−0.0067, −0.0001], costo 1.14× en el GT y ~1.02× en páginas reales.
- Base `maximo` (`benchmark/fase0/RESULTADOS-escalada-maximo-oct20.md`):
  - GT 0.0488 → 0.0463, −0.0025 [−0.0061, −0.0000];
  - banco sintético 144: −0.0032 [−0.0072, −0.0003];
  - limpias, XFUND, 13 casos y cell-F1: sin pérdida.
- En los dos, cuatro páginas `fuerte` dan casi toda la ganancia.
- Por qué no es defecto: en escaneos reales con `maximo` escala el 47 % de las páginas, a 2.5× el tiempo y 4.5 GB de pico.
  El costo está en la cola de ataque (cola de ataque medida en la prueba adversaria). Paddle no tiene la función.

**Reproducir:** `benchmark/restauracion/` (`medir.py`, `degradar_por_tipo.py` en venv con augraphy,
`comparar_pliegues.py`) y `benchmark/restauracion/fotometria/` (`banco.py`, `medir_banco.py`, `medir_paddle_banco.py`,
`armar_smartdoc.py`, `puntuar.py`).

### A.6 PDF con texto nativo

**Qué se midió** (`benchmark/nativo/RESULTADOS-NATIVO.md`): Legere frente a **PyMuPDF** (`get_text(sort=True)` +
`find_tables()`), no frente a Paddle: Paddle rasteriza el PDF y lo pasa por OCR, y esta fila no tiene cara a cara con
Paddle. Banco sintético con verdad (96 páginas) y 404 páginas reales de 93 PDF (solo conteos).

| Métrica | Legere | PyMuPDF | Paddle |
|---|---|---|---|
| Pares etiqueta-valor contiguos (sintético) | 1.00 | 1.00 | sin medir |
| Completitud frente a la capa pdfium (real) | 1.0000 | 0.9678 | sin medir |
| Pares horizontales contiguos (real, 126k) | 0.9869 (texto), 0.9559 (Markdown) | 0.9894 | sin medir |
| Páginas con tabla densa (real) | 111 | 62 | sin medir |

**Por qué:** antes del cambio Legere perdía (orden del content stream, pares 0.36); ahora ordena por geometría
(`legereocr/ingesta/orden_nativo.py`) y lee las reglas vectoriales (`ingesta/reglas_nativas.py`). **Limitaciones:**
tablas sin borde (0 en ambos motores) o solo con líneas horizontales; el orden de columnas lo decide el XY-cut.

**Cara a cara con Paddle (20-oct, `benchmark/sindato/RESULTADOS-sindato-oct20.md`).** Banco sintético con verdad: 10
casos × 10 páginas (simple, ligaduras, 2 y 3 columnas, guiones, hoja de lado con `/Rotate`, rótulo vertical, fuente sin
`/ToUnicode`, mixto). Paddle y el OCR de Legere leen las imágenes a 200 dpi; el nativo lee el PDF. CER con orden:

| Caso | Legere nativo | Legere OCR | Paddle OCR |
|---|---|---|---|
| simple, sans, ligaduras | 0.0000 | 0.0000-0.0006 | 0.0000 |
| 2 / 3 columnas | 0.0000 / 0.0000 | 0.0267 / 0.0063 | 0.7169 / 0.7371 |
| guiones | 0.0000 | 0.0000 | 0.7248 |
| hoja de lado | 0.0000 | 0.0000 | 0.7327 |
| sin `/ToUnicode` | 0.0000 (va a OCR) | 0.0002 | 0.0000 |

Por página, Paddle menos Legere nativo: **+0.32 [+0.25, +0.40]**. En bolsa de palabras empatan: la diferencia es de
ORDEN. Tiempo mediano con carga: nativo 0.08 s/pág, OCR de Legere 7.3, Paddle 26.1. Lo que cambió en Legere:
- una fuente sin Unicode fiable manda la página a OCR (antes salían letras desplazadas, CER 0.86);
- la hoja de lado se ordena en su marco (0.75 a 0);
- columnas con calle libre se leen una tras otra, solo si son prosa;
- desguionado de la capa nativa por identidad del guion que une pdfium.

En 934 páginas nativas reales ninguna queda peor (antes del arreglo por identidad, 24 a 31 partían una palabra).

**Verificación independiente (`benchmark/sindato/VERIFICACION-nativo-oct20.md`): CONFIRMADO, con dos defectos corregidos.**
- Datos: 102 PDF sintéticos de tres generadores nuevos (reportlab, fpdf2 y pikepdf).
- CER: 0.446 → 0.089, IC95 −0.42 a −0.29.
- Corpus real: 1389 páginas, 766 con capa nativa. Cambian 59, todas solo de orden. Contra el OCR, 3 mejoran y ninguna empeora.
- Defectos corregidos:
  - una tabla de dos columnas con celdas de varias palabras se leía por columnas;
  - un `/ToUnicode` vacío se tomaba por fiable.

Límites: un `/ToUnicode` parcial sigue pasando como fiable, y en hojas `/Rotate` 90 con guiones pdfium mezcla palabras por
sí mismo.

**Reproducir:** `benchmark/nativo/medir_nativo.py` (motores `legere` y `mupdf` en venvs distintos, luego `--comparar`) y
`sintetico.py`.

### A.7 Velocidad y RAM

En la corrida final del 29-oct, Legere `equilibrado` con ONNX Runtime fue ligeramente más rápido que Paddle v5-mobile
(**0.844 frente a 0.880 s/pág**) y usó mucha menos RAM (**538.2 frente a 1496.1 MB**). Con el extra `rapido` bajó a
**0.695 s/pág**. Las condiciones y las seis celdas están en §10.1.6; el CER vigente de Legere es 0.04733 (A.1).

| Configuración | s/pág, mediana | Rango de rondas | CPU-s/pág | RAM pico |
|---|---:|---:|---:|---:|
| Legere `equilibrado` (ORT) | **0.844** | 0.831–0.868 | 3.008 | **538.2 MB** |
| Legere `maximo` (ORT) | 0.851 | 0.834–0.859 | 3.508 | 935.3 MB |
| Legere `equilibrado` + `rapido` | 0.695 | 0.687–0.700 | 2.789 | 1664.7 MB |
| Legere `maximo` + `rapido` | **0.658** | 0.642–0.668 | 3.031 | 2190.2 MB |
| Paddle v5-mobile (ORT) | 0.880 | 0.877–0.902 | 6.711 | 1496.1 MB |
| Paddle v5-server (ORT) | 1.736 | 1.726–1.758 | 13.258 | 3530.4 MB |

**Cambios históricos del 20-oct (razones medidas con carga; no mezclar con la tabla vigente):**
- **Arena de ORT solo en el reconocedor, por defecto** (`benchmark/velocidad/RESULTADOS-arena-oct20.md`): `equilibrado`
  0.932× de tiempo [0.877, 0.983], `maximo` 0.879× [0.844, 0.919]; RAM pico 1.07×, texto idéntico en el GT 172.
- **RAM de `rapido`** (GT con V3, banco de `RESULTADOS-ovram*-oct20.md`): 3165 MB → 1960 con
  `CPU_RUNTIME_CACHE_CAPACITY=8` y V3 en ORT → ~1280 con `LEGERE_OV_LIBERAR=run` → ~1100 con el det también en ORT.
  Todo opt-in; el costo de tiempo no quedó descartado en aquella medición.

Lectura vigente:
- **Instalación base:** Legere mobile va ligeramente por delante en reloj, usa 2.8 veces menos RAM y menos de la mitad
  de CPU por página; además deja muchos menos errores en el GT.
- **Frente a Paddle server:** Legere `maximo` es unas dos veces más rápido y usa 3.8 veces menos RAM.
- **Con `rapido`:** las dos celdas de Legere son las más rápidas de la corrida, a cambio de más RAM.

**Qué hace Legere de más en ese tiempo.** Por página, Paddle corre orientación de documento, orientación de línea, detección
y reconocimiento. Legere hace eso y además estos pasos (`legereocr/api.py`, `_pagina_ocr`):

| Paso que Paddle no tiene | Qué hace | Lo que aporta (medido) |
|---|---|---|
| Diagnóstico y recetas de imagen | Mide cada página. Endereza fino y limpia solo si hace falta; la imagen limpia sale intacta | Junto con los pasos de abajo, −0.091 de CER con los mismos modelos (A.1.2) |
| Lado del detector según el DPI | Paddle usa un lado fijo; Legere lo adapta al DPI real para que la letra pequeña no desaparezca | Idem |
| Giro verificado | Antes de girar una página o una línea, la lee y compara | Páginas giradas por error: 0/13 frente a 5/13 (A.2). Líneas a 180°: 1.000 frente a 0.271 (A.3) |
| Re-OCR de dudosas | Las líneas de baja confianza se releen a más resolución | Dentro de los −0.091 de A.1.2 |
| Escalafón (nivel 2) y rescate fotométrico (este último, opt-in por costo) | Las páginas con muchas líneas dudosas o con luz extrema se repiten con otra receta | Rescate: banco duro 0.1805 → 0.0997; GT −0.0055 (A.5) |
| Orden de lectura y dudosas marcadas | Ordena las columnas y deja las dudosas al final, señaladas | ED de orden 0.216 frente a 0.301 (B.2) |

**Por qué lo hace mejor.** Con el mismo detector y el mismo reconocedor, el pipeline de Legere deja −0.091 de CER
[−0.114, −0.068] frente a Paddle mobile (A.1.2). Casi todo sale de las páginas degradadas: fuerte −0.27 y limpia −0.011.
Paddle aplica cada paso una sola vez y con parámetros fijos. Legere diagnostica la imagen y verifica cada decisión antes
de aceptarla: girar, releer, cambiar de receta.

**Cuánto cuesta cada paso (perfil por etapa, 21-oct, `benchmark/velocidad/RESULTADOS-etapas-oct21.md`; con carga, valen
las proporciones):** reconocimiento 44 %, detección 20 %, preprocesado 12 %, ingesta 7.7 %, pegamento 7 %, orden y post
6.7 %, orientación 2.5 %. El 41 % del reloj es Python de un hilo sin ninguna llamada a ONNX activa, y el ONNX usa 2–3
núcleos de 8; no hay esperas por candados y el GIL pesa ~11 %. Por eso la cirugía del grafo bajó la CPU por página a
~0.57× y el reloj solo a 0.77–0.84×. En ataque: lotes del rec en paralelo dentro de la página y el Python caliente.

**Después de estas cifras: la cirugía del grafo (20-oct, por defecto).** Reescribe el reconocedor y el detector para que
ONNX Runtime funda las operaciones que OpenVINO ya fundía (`benchmark/velocidad/RESULTADOS-grafo-oct20.md`,
`RESULTADOS-grafo2-oct20.md` (no publicado)). Las letras salen idénticas. Razones de tiempo medidas con la máquina cargada:

| Cambio | Razón del tiempo |
|---|---|
| Cirugía, solo el reconocedor (ORT 1.26, el del entorno actual) | 0.67× |
| Cirugía, página completa (ORT 1.26) | ~0.59× (mediana de 5 páginas; indicativo) |
| Pasar de ORT 1.26 a 1.31, ya con la cirugía (GT completo, 172 páginas) | 0.58× |

- **A `rapido` no le aplica:** OpenVINO ya funde esos patrones solo, y con el reconocedor reescrito iba 1.09× más lento.
- **Lo que haría:** cerrar casi toda la distancia entre la instalación base y `rapido`. Con 0.59× la ruta base pasaría de
  1.34 a ~0.8 s/pág, cerca de Paddle mobile; con ORT 1.31, algo más.
- **Por qué no se multiplican las razones:** se midieron con carga y en corridas distintas. **No se da por hecho:** la tabla
  de arriba cambia cuando esté medido con la máquina sin otras cargas.
- **Medido después (21-oct, §10.1), con ORT 1.31 y las dos cirugías:** el ~0.59× de la página NO se sostuvo. La CPU por
  página sí bajó casi a la mitad (4.8–5.2 → 2.8–2.9 CPU-s/pág, ~0.57×), pero el reloj solo de 1.25 a 1.05 s/pág
  (0.96 sin carga ajena): 0.77–0.84×. El reconocedor corre repartido en 8 núcleos; lo que queda en el reloj sería sobre
  todo trabajo de un hilo (hipótesis: falta el perfil por etapa).

## 4. B. Estructura del documento

### B.1 Layout (regiones y clases)

**Qué se midió** (estudio de compatibilidad con PaddleOCR): mAP@0.5 sobre DocLayNet-v1.2 (300 páginas de `test`,
3 962 cajas) y OmniDocBench (191 páginas), con los ONNX oficiales y el postproceso real de PP-StructureV3 («L+pipe»).

| Modelo | MB | mAP@0.5 DocLayNet | mAP@0.5 OmniDocBench | s/pág (DocLayNet) | Quién lo usa |
|---|---|---|---|---|---|
| PP-DocLayout-S | 5 | 0.496 | 0.470 | 0.027 | **Legere, defecto** |
| PP-DocLayout-M | 23 | 0.480 | 0.477 | 0.077 | descartado |
| PP-DocLayout_plus-L | 130 | **0.646** | **0.694** | 0.302 | Paddle |
| PP-DocLayoutV3 | 131 | **0.727** | **0.695** | 0.590 | Legere (tablas, markdown y estructura); Paddle |

**Desde el 20-oct `legere markdown` y `legere estructura` piden las regiones de V3 por defecto** en `equilibrado` y
`maximo`, también sin `--tablas`. En `minimo` no lo hacen, `LEGERE_MD_REGIONES=0` lo apaga y, si falta el modelo, se omite
sin avisar. `analizar(regiones=True)` es público.

| Partición | Texto ED | Orden ED |
|---|---|---|
| prueba (129) | −0.088 (IC95 −0.118 a −0.060) | −0.052 (−0.079 a −0.024) |
| ajuste (62) | −0.091 (−0.119 a −0.064) | −0.048 (−0.085 a −0.012) |

Esas cifras son las del momento de la integración. Con el código actual, que suma el arreglo de `textofor` (`inline="texto"`),
el efecto de las regiones crece. Fuente: auditoría de integridad en serie,
`benchmark/verificacion/omnidoc-integridad-oct20/RESULTADOS.md`.

| Partición | Texto ED | Orden ED |
|---|---|---|
| prueba (129) | −0.103 (−0.132 a −0.076) | −0.058 |
| ajuste (62) | −0.101 (−0.129 a −0.076) | −0.057 |

**Integridad de las cifras de OmniDocBench (20-oct).** Dos defectos de medición afectaban las corridas en paralelo:
- `medir.py` usaba una carpeta compartida del evaluador, así que una corrida podía leer las métricas de otra;
- el tope de 120 s por par de tablas del TEDS daba 0 en silencio con la máquina cargada.

Los dos se corrigieron: un evaluador aislado por corrida y `timeout_sec: 0`, con un aviso si algún par se corta. Todas las cifras publicadas aquí
(layout, textofor, bandas, bandas2, consenso, filas de Paddle y resumen) se reprodujeron en serie y ningún veredicto
cambia. Un TEDS medido con `medir.py` antes del arreglo, con la máquina cargada, es una cota inferior.

Verificación independiente (`benchmark/layout/VERIFICACION-layout-oct20.md`):
- `ocr`, `pdf`, `word` y `excel` dan una salida bit a bit idéntica.
- Ninguna compuerta por página gana. El oráculo por página solo añadiría +0.005 de texto.
- En prueba empeoran 26 de 126 páginas en texto; la peor sube +0.22. `exam_paper` es la categoría que más páginas empeora,
  pero en media también mejora.
- Cuesta una pasada de V3, unos 0.6 s/pág, salvo con `--tablas`, que ya la paga.

S sigue siendo el detector del orden de lectura.

**Antes del 20-oct ganaba Paddle:** los modelos grandes de layout son de Paddle y Legere usaba por defecto el pequeño (S),
que queda 0.15-0.23 de mAP por debajo. V3 (mAP@[.5:.95] 0.471 y 0.562) es el único con buen pie/encabezado y notas. Legere ya usa V3
como detector de región de las tablas (`LEGERE_TABLAS_LAYOUT`, C.1) y L está en el catálogo (`layout_l`). **Techo: —.**
Archivo:línea: no aplica (los pesos son los mismos; la diferencia es cuál se carga).

**Limitaciones:** el mAP castiga a S sobre todo en pies, notas y rótulos; recall de tablas S 0.49 frente a V3 0.77
(DocLayNet). **Reproducir:** `benchmark/paddle_a_fondo/` (`extraer_doclaynet.py`, `layout_predecir.py` (no publicados),
`layout_evaluar.py` (no publicado)).

### B.2 Orden de lectura

**Qué se midió** (estudio de compatibilidad con PaddleOCR): Edit_dist de orden por línea sobre OmniDocBench
(`benchmark/paddle_a_fondo/orden_*.py`), más el CER del GT y XFUND para no dañar la lectura.

| Variante | OmniDocBench ED | CER GT (172) | XFUND F1 laxo / CER libre |
|---|---|---|---|
| Legere, XY-cut anterior | 0.370 | 0.0477 | 0.9221 / 0.0672 |
| **Legere `auto`** (adoptado) | **0.216** | 0.0477 | 0.9221 / 0.0672 |
| Red V3 siempre (`LEGERE_ORDEN=red`) | **0.190** | 0.0565 | peor en el GT |
| Paddle (`xycut_enhanced` sobre bloques de L) | 0.301 | — | — |
| Paddle con bloques de la verdad | 0.215 | — | — |
| Techo | 0 con el orden de la verdad; 0.190 con la red | | |

**Por qué gana el que gana.** Paddle ordena con `xycut_enhanced` (`layout_parsing/xycut_enhanced/xycuts.py:456`) sobre
los bloques del layout. Legere usa su XY-cut (`legereocr/post/orden.py`) y llama a la red V3 solo si ve columnas
(`legereocr/post/orden_red.py`: guarda `hay_columnas` y preselector `merece_red`), porque la red siempre gana en ED
(0.190) pero daña el OCR de formularios (CER GT 0.0565). **Limitaciones:** la brecha de 0.026 contra la red sigue abierta;
la red corre en ~51 % de OmniDocBench y 7 % del GT, a ~0.5 s/pág. En el Markdown del evaluador oficial el orden queda en
0.240 (prueba) frente a 0.236 de Paddle: es otro arnés (D.1) y los dos números no son comparables entre sí.
**Techo medido (20-oct, `benchmark/markdown/RESULTADOS-orden-oct20.md`).** En el Markdown oficial (prueba, 129 págs.),
`auto` da 0.1899, V3 siempre 0.1886 y el oráculo (regiones de V3 puestas en el orden de la verdad) 0.1745: ordenar mejor
las regiones solo vale 0.014. El piso de ~0.17 no es de orden: de 2011 elementos de la verdad, 217 quedan sin pareja, 146
de ellos fórmulas aisladas que solo aparecen con `formulas=True`. V3 siempre frente a `auto` en las 189 págs.: −0.0146
[−0.033, −0.0002], con el texto +0.002 peor; el defecto no cambia y V3 siempre sigue opt-in.
**Reproducir:** `benchmark/paddle_a_fondo/orden_variantes.py`, `orden_base.py`, `correr_orden_modo.py` (no publicado).

### B.3 Niveles de título

**Qué se midió** (`benchmark/titulos/RESULTADOS.md`): sonda de 21 listas con niveles escritos a mano (10 originales y 11
adversas; una lista acierta solo si todos sus niveles coinciden).

| Motor | Originales (10) | Adversas (11) | Total (21) |
|---|---|---|---|
| Legere, regla anterior | 5/10 | sin medir | — |
| Paddle (`compute_levels_for_entries`) | 9/10 | 8/11 | 17/21 |
| **Legere** (`post/titulos.py`) | 9/10 | 11/11 | **20/21** |
| Legere con `dominio="es-legal"` | 10/10 | 11/11 | 21/21 (techo del banco) |

**Por qué gana el que gana.** Paddle (`title_level.py:276 assign_levels_to_parsing_res`, KMeans de alturas con k=4 +
palabras clave + voto) falla las adversas por el ruido de medición (alturas 37/40/41 a niveles 1,2,1) y no usa negrita. Legere
usa clases por salto relativo de tamaño más numeración (`legereocr/post/titulos.py`); no portó el KMeans ni la lista de
palabras. La única lista que el núcleo no resuelve («CAPÍTULO I / ARTÍCULO 1» a una sola altura) es convención jurídica y
vive en `dominios/es_legal.py::profundidad_titulo`. **Limitaciones:** sonda sintética (alturas dadas, no medidas por OCR);
OmniDocBench no tiene verdad de niveles y su evaluador ignora los `#`. **Reproducir:** `benchmark/titulos/sonda_niveles.py`.

**Con datos ajenos: niveles por ancho de letra** (`benchmark/verificacion/estructura/RESULTADOS-titulos.md`). La regla que mide el ancho de letra del título tiene dos verificaciones, una sintética y
una con la capa nativa de PDF reales como verdad.

- Banco sintético nuevo (154 documentos, 1468 títulos, 11 ataques): nivel correcto 37 % a 56 % (+0.19, IC95
  [+0.14, +0.24]); con escalón de tamaño de 15 % o más, 44 % a 68 %. El 78 % que daba el autor **no se reproduce**.
  Falla con letra monoespaciada (24 de 63), condensada y en mayúsculas.
- Real, con el tamaño de la capa nativa como verdad (19 documentos y 296 pares a 200 dpi; 17 y 340 a 150 dpi, con ruido
  porque 209 de 306 encabezados eran logos o texto en imagen): la regla actual acierta 198/296 y 211/340 pares contra
  97 y 119 de la anterior. Pero en los pares de tamaño distinto acierta 1/94 y 5/131: pone casi todo en un nivel y
  casi nunca invierte un orden. La versión anterior separaba más (17 y 30) pero invertía 41 y 46; frente a ella, la
  actual pierde a 200 dpi en esos pares (-0.17, IC95 [-0.30, -0.04]).
- La regla se queda porque en real no invierte, pero **casi no separa niveles**. La muestra real es menor que la meta
  (60 documentos).

Paddle no se corrió sobre estos bancos. Techo: la capa nativa como verdad; sin una cifra de techo propia.

### B.4 Párrafos y desguionado

**Qué se midió** (`benchmark/markdown/RESULTADOS.md`): ablación sobre OmniDocBench, ajuste de 62 páginas, texto ED.

| Variante de Legere | Texto ED (ajuste) | Texto ED (prueba) |
|---|---|---|
| Sin unir líneas | 0.318 | 0.247 |
| Párrafos por geometría + desguionado | 0.205 | — |
| Párrafos + tablas-prosa | **0.172** | **0.157** |
| Un párrafo por región de L (oráculo realista) | 0.123 | 0.124 |
| Paddle (PP-StructureV3) | 0.078 | 0.091 |

Paddle forma párrafos con `get_seg_flag` (`layout_parsing/utils.py:669`, umbral fijo de 10 px) y decide saltos de línea
por idioma en `layout_objects.py:273 format_line` (estudio de compatibilidad con PaddleOCR). Legere usa `legereocr/post/parrafos.py`. **El efecto
de los párrafos de Paddle no se aisló**, así que no hay ganador de esta función por sí sola: el número que cuenta es el
de página completa (A.1, D.1). Techo: 0.089 (ajuste, un párrafo por región de la verdad). **Limitación:** el umbral de
10 px de Paddle no escala con la resolución (sin medir). **Reproducir:** `benchmark/markdown/analizar.py`, `medir.py`.

**Párrafos aislados frente a Paddle (20-oct, `benchmark/sindato/RESULTADOS-sindato-oct20.md` §3).** Prueba, 129 págs,
1710 bloques de la verdad. Un párrafo acierta si el Dice de palabras es ≥ 0.8:

| Motor | R | P | F1 | Bloques partidos de más |
|---|---|---|---|---|
| **Legere** | **0.797** | 0.587 | **0.676** | 256 |
| Paddle | 0.628 | 0.584 | 0.605 | 432 |

F1 por página +0.124 [+0.074, +0.178]: **gana Legere en límites de párrafo**. El «techo» de 0.089 era peor que Legere
porque descartaba fórmulas, figuras y huérfanas que el evaluador sí cuenta. Con el ensamblado completo de la verdad: 0.0771
frente a 0.0830 (n.s.); el orden baja de 0.211 a 0.138. El margen está en el ORDEN de las regiones. Desguionado en
OmniDocBench: sin potencia (5 casos).

### B.5 Encabezados, pies y folios

El evaluador de OmniDocBench IGNORA cabecera, pie, folio y nota al pie (`match_quick.py` (no publicado)): quitarlos no puede ganar texto
ED, solo perder si se quita cuerpo. La pérdida antigua (0.213 frente a 0.205) era de una regla de franja con precisión
0.46. Detección de líneas de margen (prueba, 129 págs, 345 positivas; `benchmark/sindato/RESULTADOS-sindato-oct20.md`
§2):

| Detector | P | R | F1 |
|---|---|---|---|
| Clases de PP-DocLayoutV3 (Legere), antes: sin `footnote` | **0.979** | 0.690 | 0.810 |
| **Clases de PP-DocLayoutV3 (Legere), con `footnote` y las imágenes de cabecera y pie** | 0.970 | **0.757** | **0.850** |
| Clases del layout L (Paddle) | 0.959 | 0.754 | 0.844 |
| Franja del 5.5 % (regla vieja) | 0.456 | 0.330 | 0.383 |

La ventaja de Paddle era un artefacto de la medición. El script contaba la clase `footnote` en Paddle y no en V3, que
también la emite. Corregido (`benchmark/sindato/RESULTADOS-notas-oct20.md`, 20-oct), el recall de las notas al pie pasa
de 0.09 a 0.56 (Paddle 0.47) y en ajuste el F1 va de 0.799 a 0.819. En el producto, `margen="descartar"` suma las imágenes
de cabecera y pie, pero **no descarta las notas al pie**, que en contratos son contenido. Efecto en texto ED: el
oráculo (margen perfecto) da −0.0016 [−0.0060, +0.0034], y las reglas reales empeoran sin significancia. **Ganador:**
Legere en detección, por poco; en texto, nada que ganar. Sirve para el producto (Markdown sin cabeceras: `margen="descartar"`). **Reproducir:** `benchmark/markdown/medir.py` con la variante de márgenes.

### B.6 Unión de tablas y párrafos entre páginas

**Qué se midió** (`benchmark/union/RESULTADOS-prueba.md`, `RESULTADOS.md`): precisión y recall por salto de página en un
arnés con verdad del PDF y corpus adverso (59 documentos de ajuste y 59 de prueba, limpios y degradados; solo se publica
prueba como número principal).

| Salto | Legere P / R | Paddle P / R |
|---|---|---|
| Tablas, prueba (limpio y degradado) | **1.00 / 1.00** (16 aciertos, 0 falsos) | 0.52 / 1.00 (une 15 de 15 tablas distintas) |
| Párrafos, prueba, limpio | **1.00 / 0.95** | 0.78 / 0.95 |
| Párrafos, prueba, degradado | **1.00 / 0.95** | 0.79 / 1.00 |
| Tablas y párrafos, ajuste (`RESULTADOS.md`) | 1.00 / 1.00 en ambos | tablas 0.52 / 1.00; párrafos 0.81 / 0.91 limpio, 0.81 / 0.96 degradado |

**Con datos ajenos** (`benchmark/verificacion/estructura/RESULTADOS.md`, dos verificaciones independientes con
generadores propios). La precisión se sostiene; el recall de tablas, no del todo:

- Tablas, conjunto de confirmación (29 continuaciones, 15 tablas distintas; no se usó para ajustar): recall
  **0.83** (24/29) y 0 uniones falsas, tras el arreglo posterior (cabecera repetida cuando cambia el número de
  columnas). Antes de ese arreglo, 0.66.
- Tablas, conjunto de ajuste del verificador: 0.80 (28/35), 1 falsa en 31.
- **Mejora del 20-oct** (`benchmark/tablas/RESULTADOS-union-oct20.md`), por defecto; `LEGERE_UNION_MEJORAS=0` la apaga.
  Las mismas semillas, sobre el mismo OCR guardado, antes y después:

  | Conjunto | Antes | Después | Cambio pareado (IC95) |
  |---|---|---|---|
  | Ajuste del verificador | 27/35, 1 falsa | **34/35, 0 falsas** | recall +0.200 [+0.075, +0.343] |
  | Confirmación | 23/29 | **28/29** | +0.172 [+0.042, +0.321] |
  | Los cuatro bancos | | | recall +0.093 [+0.049, +0.142]; falsas 0.005 → 0 |

  Las señales nuevas:
  - cabecera repetida comparada como texto entero, aunque el OCR pegue etiquetas o invente una columna;
  - entero inicial pegado al texto;
  - veto de retícula perdonado con evidencia ≥ 3.5;
  - reinicio de numeración tras una cabecera propia;
  - numeración continua que basta sola.

  En el arnés propio sigue 32/32 sin falsas; en 8 documentos reales, 6 uniones antes y después, ninguna falsa.
- **Verificación independiente** (`benchmark/verificacion/union-oct20/RESULTADOS.md`): confirmada con salvedades.
  - Banco adverso nuevo, con otro generador: 216 saltos y 18 tipos de caso. Recall 0.648 → 0.750, +0.102 [+0.043, +0.171].
  - Encontró un defecto: el perdón de la retícula unía tablas distintas con la misma cabecera. Se corrigió:
    ahora exige que la numeración siga. Con la corrección, las falsas pasan de 0.469 a 0.453 (n.s.).
  - En 15 PDF reales con tablas largas: 18 uniones antes y después, ninguna frontera cambia.
  - **Límite real, anterior al cambio:** en ese banco adverso Legere une por error el 35 % de las tablas distintas sin
    casos límite. Los casos son cabeceras que solo cambian en el año (7 de 8), otra oferta con la misma plantilla y
    glosarios sin cabecera. Paddle no se midió aquí; su regla une todo par con igual número de columnas.
- **Vetos del 20-oct** (`benchmark/tablas/RESULTADOS-union2-oct20.md`). Las 58 falsas de vA/vB/vC son:
  - 19 de cabecera con otro año o lote;
  - 29 casos límite, indistinguibles de una continuación;
  - 5 de otra oferta con la misma plantilla;
  - 5 de dos listas.

  El veto `digitos` (cabecera igual salvo en los números) va **por defecto**: falsas −0.102 [−0.156, −0.053], de 58 a 45,
  con el recall igual en los siete bancos. En los documentos reales (15 PDF y 8 documentos) no cambia ninguna frontera.
  `total`, `retcorrida` y `cabpropia` quedan opt-in (`LEGERE_UNION_VETOS`), sin aporte significativo. Siguen 6
  cabeceras de año que el OCR lee sin el año.
- **Etapa 3 del 20-oct** (`benchmark/tablas/RESULTADOS-union3-oct20.md`), por defecto: la marca «(cont.)» y la de página
  ya no restan (`marcas`), y cuenta la cabecera repetida que quedó fuera de la caja de la tabla (`cabfuera`). Recall
  0.741 → **0.812** (+0.071 [+0.043, +0.102]) con 0 falsas en todos los bancos. De los 61 positivos que aún se pierden,
  42 son de detección de tablas (la caja empieza en la primera fila de datos o la red parte la cabecera).
  - Verificación independiente: encontró que «Lote 1 de 4» y «Lote 2 de 4»
    se leían como marca de página y se unían. Arreglado por defecto: falsas en su banco adverso 73/168 → 16/168
    (−0.339 [−0.417, −0.268]) sin cambio de recall; en 10 PDF reales, 0 fronteras cambian.
  - Un título hecho solo de palabras de la cabecera anterior, con numeración continua, se unía 23 de 28 veces; desde
    `cabcol` (la cabecera fuera de la caja debe estar sobre sus columnas) 0 de 28, con el recall igual en 6 bancos
    (`benchmark/tablas/RESULTADOS-cabfuera2-oct20.md`).
- Párrafos: P 1.00, R 1.00 (37/37).
- Documentos reales (8, 46 fronteras): 1 unión, correcta, y 0 falsas; se pierden continuaciones de formulario
  (entre 5 y 7 rechazadas por falta de evidencia).
- Tablas de texto sin cabecera repetida (señal `texto_sin_cabecera`), 36 documentos reales y 182 fronteras: de 10 a 13
  uniones; las 3 nuevas son continuaciones reales y no hay falsas nuevas. En 90 documentos adversos nuevos el recall
  sube +0.31 (IC95 [+0.19, +0.44]) y las falsas no cambian salvo en un caso: un glosario seguido de otro sin cabecera ni
  título, igual en forma a una continuación, pasa de 0/6 a 5/6 uniones falsas (+0.119, IC95 [+0.02, +0.21],
  significativo). Como una unión falsa pesa más que una perdida, **la señal queda implementada pero apagada**
  (peso 0); activarla es una decisión de quien la usa. Reconfirmado el 20-oct: +0.455 de recall en el banco adverso, pero
  +0.196 [+0.08, +0.32] de falsas.

Paddle no se corrió sobre estos conjuntos.

**Por qué gana el que gana.** La regla de Paddle (solo en su VL) une todo par de tablas con igual número de columnas y
todo bloque sin sangría (`benchmark/union/paddle_union.py` la reproduce en el arnés); Legere pondera evidencia
(`legereocr/post/union_paginas.py`): columnas compatibles, vetos por retícula, tipo y cabecera propia, minúscula inicial.
Techo: alcanzado en este arnés (la versión congelada). **Limitaciones:** dos tablas distintas con igual retícula, tipos y sin
título, total ni numeración son indistinguibles; queda un falso negativo con «;» y minúscula. El arnés es sintético.
**Reproducir:** `benchmark/union/LEEME.md` (`generar.py`, `correr.py --conjunto ajuste|prueba`).

## 5. C. Contenidos especiales

### C.1 Tablas (V3 compartido con layout y Markdown)

**Qué se midió** (`benchmark/tablas/RESULTADOS-EXTERNOS.md`): tres cosas. (1) Estructura y contenido de tablas
RECORTADAS sobre cuatro bancos públicos (60 tablas por banco en la partición de prueba, perfil `maximo`, TEDS propio).
(2) Tablas DENTRO de la página, con detección incluida, sobre OmniDocBench. (3) El selector de estructura `auto`.

**(1) Tablas recortadas, TEDS / TEDS-estructura (defecto actual de Legere frente a Paddle):**

| Banco | Legere (defecto anterior, `slanet`) | Legere `xl` (opt-in) | Paddle v2 (SLANeXt + RT-DETR + KMeans) | Paddle StructureV3 | Techo (oráculo por tabla) |
|---|---|---|---|---|---|
| FinTabNet (informes financieros, nativos) | **0.804 / 0.903** | 0.762 / 0.891 | 0.663 / 0.860 | 0.621 / 0.744 | — |
| PubTabNet (artículos) | **0.907** / 0.965 | 0.898 / 0.973 | 0.736 / 0.963 | 0.896 / **0.975** | — |
| PubTabNet, escaneo simulado | 0.540 / 0.807 | **0.688 / 0.948** | 0.530 / 0.929 | 0.577 / 0.933 | — |
| TabRecSet (fotos) | **0.550** / 0.669 | 0.520 / 0.638 | 0.456 / 0.660 | 0.315 / 0.395 | — |
| Media de los 4 (prueba, 240 tablas) | 0.700 / 0.836 | 0.717 / 0.862 | — | — | 0.768; con el selector `auto`: 0.725 / 0.864 |

**Defecto desde el 20-oct: estructura `auto`** en `equilibrado` y `maximo` (`benchmark/tablas/RESULTADOS-escaneo-oct20.md`):
SLANeXt solo cuando el recorte no tiene fondo blanco (44 % de las tablas de los 4 bancos; 0 % en nacido digital), consenso
siempre encendido. Prueba (240): FinTabNet 0.804, PubTabNet 0.899, escaneo 0.678, TabRecSet 0.513, media 0.723; pareado contra
el defecto anterior +0.025 [+0.006, +0.046]; escaneo +0.138 [+0.085, +0.191]; PubTabNet −0.007 y TabRecSet −0.029, no
significativos. Así el escaneo simulado pasa a ganarle a Paddle V3 (0.678 frente a 0.577) sin pedir nada. Costo: 2.3 s por tabla
con fondo no blanco frente a 0.34 s; pico de RAM 1.66 → 2.02 GB (SLANeXt, 368 MB, se carga solo si hace falta). **Verificación
independiente** (`benchmark/verificacion/tablas/RESULTADOS-estructura-auto-v2.md`, generador propio): escaneo 0.757 → 0.799
(+0.042 [+0.003, +0.086]), foto 0.386 → 0.466, PubTabNet escaneado nuevo 0.593 → 0.691, tablas blancas idénticas (120 de 120);
en reales `auto` dispara en 13 de 132 tablas del corpus y 4 de 334 de pliegos. Límite: en fotos oscuras de TabRecSet (fondo < 200,
24 tablas) pierde −0.042 [−0.090, −0.005]; la pérdida neta no es significativa. Un SLANeXt alterado o ausente ya no deja la
página sin tablas: avisa y sigue con SLANet-plus.

Solo estructura, sin OCR, en escaneo: SLANet-plus 0.834, SLANeXt wired 0.952; oráculo de los tres 0.970. En literatura
(cifras citadas, no reverificadas): TableFormer 96.75 y EDD 89.9 en PubTabNet con texto de verdad inyectado; Legere
queda al nivel de EDD (89.5 en la línea base; 0.907 hoy) sin entrenar con ese banco.

**(2) Tablas dentro de la página, OmniDocBench (prueba, 129 págs, 43 tablas), TEDS / TEDS-estructura:**

| Configuración | TEDS / estructura |
|---|---|
| Legere con el detector S (defecto anterior) | 38.1 / 43.0 |
| Legere con V3 | 63.8 / 75.5 |
| **Legere con V3 + bandas con compuerta** (defecto en `equilibrado` y `maximo` desde) | **67.7** / — |
| Paddle PP-StructureV3 | 47.7 / 58.2 |
| Techo: cajas de la verdad en lugar del detector | 70.7 con el defecto actual (68.6 / 80.5 antes de las bandas) |

**Bandas para tablas altas (20-oct, `benchmark/tablas_pagina/RESULTADOS-tablaspag-oct20.md`).** Una tabla con 22 renglones
o más, de la que SLANet leyó menos filas que renglones, se lee por bandas. La lectura por bandas se acepta solo si
conserva al menos 0.9 de las celdas por fila. La compuerta se eligió en ajuste (15 tablas) y se midió en prueba (43):
- pareado en las 58 tablas: TEDS +3.01 (IC95 +0.44 a +6.51);
- quitando una tabla con emparejamiento dudoso del evaluador: +2.15 (+0.12 a +5.19).

La ganancia sale de 4 tablas y el intervalo es ancho. Sin pérdida en cell-F1 (0.9939) ni en páginas sin tablas, que no
pasan por las bandas.

**Verificación independiente (datos nuevos, `benchmark/tablas_pagina/VERIFICACION-bandas-oct20.md`): PARCIAL.** Con la
compuerta vigente, TEDS pareado:
- FinTabNet: −1.90 (IC95 −3.27 a −0.76);
- escaneo simulado: −2.07 (−3.83 a −0.58);
- PubTabNet: +0.07 y TabRecSet: +2.27, ninguno significativo;
- sintéticas altas: +2.72 (−0.10 a +6.92); cuando SLANet trunca, rescata 81 y 51 filas.

La falla típica es que SLANet ya había leído bien y las bandas suman o quitan entre 1 y 3 filas. En 325 páginas reales hay
cero caídas y cambian 6 de 43 tablas pareadas.

`LEGERE_TABLAS_BANDAS_GANANCIA=3` exige que las bandas añadan al menos 3 filas. Simulada sobre esos mismos datos da +0.83
(+0.13 a +1.78), pero se eligió mirándolos, así que no cuenta como prueba. Por eso el defecto se está volviendo a medir con
datos que nadie ha mirado. Si ninguna variante gana sin perder en otro banco, las bandas pasan a opt-in.

**Defecto nuevo: `LEGERE_TABLAS_BANDAS_GANANCIA=5`** (`benchmark/tablas_pagina/RESULTADOS-bandas-ganancia-oct20.md`). Las
bandas se aceptan solo si añaden al menos 5 filas. Se midió con dos muestras nuevas: A, con semilla 60000, que sirvió para
elegir, y B, con semilla 61000, que solo confirma. TEDS pareado frente a sin bandas:

| Banco | Ganancia 0 (antes) | Ganancia 5 (ahora) |
|---|---|---|
| OmniDocBench (58 tablas) | +3.01 (+0.46 a +6.50) | +2.45, no significativo |
| FinTabNet A | −0.45 | 0.00 |
| Escaneo simulado B | −0.86 (−1.82 a −0.10) | 0.00 |
| Sintéticas altas A | +9.74 | +7.02 (+1.68 a +13.39) |
| Agregado A / B | — | +1.52 (+0.44 a +2.83) / +0.68 (+0.05 a +1.58) |

Con la nueva regla ningún banco pierde de forma significativa. El cell-F1 se queda en 0.9939. En OmniDocBench prueba, el
TEDS da 67.1, frente a 67.7 con la regla anterior y 63.8 sin bandas. De las 5 tablas que cambiaban, la nueva regla deja
fuera 2, que sumaban +5.1 y +26.8. El umbral se eligió con la muestra A y lo confirma la B. `LEGERE_TABLAS_BANDAS=0` la apaga. Otras pruebas:
- rescatar candidatas débiles alineadas con una tabla aceptada (`LEGERE_TABLAS_HERMANAS=1`): +1.55 (0.00 a +3.89), opt-in;
- SLANeXt en todas: −8.0, refutado;
- apagar el consenso con líneas: −0.9 en total, pero muy dispar entre ajuste y prueba. Elegirlo por tabla daría hasta +3.6
  y es la pista mayor que queda.
- **consenso por tabla** (`benchmark/tablas_pagina/RESULTADOS-consenso-oct20.md`): la señal que separa es el número de
  celdas de la rejilla de líneas. El consenso gana con 71 celdas o más y pierde con 4 a 18. Paddle v2 no elige entre
  motores: la estructura sale siempre de SLANeXt. `LEGERE_TABLAS_CONSENSO_MIN=60` da:
  - OmniDocBench: 67.8 → 71.4, +3.65 (+0.74 a +7.84), igual que el oráculo por tabla. Mejoran 4 tablas y no empeora
    ninguna.
  - TabRecSet: +0.057.
  - FinTabNet, PubTabNet y escaneo simulado: sin cambio.

  Queda **opt-in** porque en los pliegos reales apagaría el consenso en el 97 % de las parejas, y ahí no hay verdad para
  juzgarlo.

Con el detector S la brecha contra Paddle era toda de detección: donde S encuentra la tabla (19 bien recortadas), Legere
82.2 frente a 66.5 de Paddle; 17 tablas no detectadas (0.6 frente a 34.8). Con V3 las no detectadas bajan de 17 a 4 y las
falsas de 4 a 1 en 108 páginas sin tabla, a cambio de +0.9 s/pág y +0.3 GB solo cuando se piden tablas. El último número
medido de esta fila es el de `benchmark/tablas_pagina/`; el arnés de V3 compartido
(`medir_v3_compartido.py` (no publicado)) es posterior a esa medición.

**Por qué gana el que gana.** La estructura de Paddle v2 sale ENTERA de los tokens de SLANeXt
(`table_recognition/pipeline_v2.py`: `table_structure_result = pred["structure"]`); el RT-DETR de celdas y el KMeans
solo reparten el TEXTO (`table_recognition_post_processing_v2.py`), y el RT-DETR casi no detecta en escaneo (1-16 cajas
donde SLANeXt emite 11-170 celdas). Legere combina SLANet-plus con las líneas de la imagen, un consenso entre ambos y
aritmética de totales (`legereocr/tablas/`); por eso gana donde hay texto limpio y rejilla. Pierde la estructura en el
escaneo degradado porque SLANet-plus trunca o funde filas (29 filas verdaderas a 1): SLANeXt gana por más de 0.1 en 20 de
60 tablas. `xl` (SLANeXt + rejilla ajustada a las palabras, `tablas/conciliacion.py::rejilla_por_geometria`) cierra esa
brecha en el escaneo simulado pero pierde 0.03-0.04 en FinTabNet y TabRecSet y cuesta el doble de tiempo y RAM
(2.3-3.4 s y 2.02 GB frente a 1.7-2.7 s y 1.66 GB por tabla), por lo que es opt-in. El selector `auto`
(`LEGERE_TABLAS_ESTRUCTURA=auto`: `xl` si el fondo del papel no es blanco puro, `tablas/fondo.py`) gana +0.025 (IC95
+0.005 a +0.045) sobre el defecto, pero la ganancia es de escaneo SIMULADO.

**Limitaciones:** (a) no hay banco público en español con estructura de tabla; (b) TEDS propio, no el oficial, salvo en
OmniDocBench; (c) tablas reales con verdad: no hay, la tesis de tablas sobre corpus real con celdas sigue sin probarse;
(d) en OmniDocBench las páginas son blancas, así que `auto` no cambia nada (V3 63.8 igual); (e) el escaneo degradado es
simulado; (f) el consenso de líneas pierde en fotos reales (TabRecSet 0.550 con él, 0.600 sin él: se mantiene porque su
ganancia es en documentos ruleados reales, solo medible con conteos). Modelos opcionales: SLANeXt wired/wireless, PP-LCNet
table_cls, RT-DETR, todos de PaddlePaddle, Apache-2.0, sha256 en `motores/descarga.py`.

**Reproducir:**
```
python -I -X utf8 benchmark\tablas\externos\preparar.py todos --n 240
python -I -X utf8 benchmark\tablas\externos\medir_externos.py --bancos fintabnet pubtabnet pubtabnet_escaneo tabrecset --particion prueba --modo region --escala auto --perfil maximo --salida r.jsonl
python benchmark\tablas\medir.py                      # cell-F1 sintético: 0.9932 con V3 (0.9939 con S)
# OmniDocBench: benchmark\tablas_pagina\correr_tp.py y evaluar.py
```

### C.2 Fórmulas

**Qué se midió** (`benchmark/formulas/RESULTADOS-FORMULAS.md`): solo Legere, con Pix2Text-MFR 1.5 (MIT, ONNX del autor;
opt-in). Extremo a extremo en 55 páginas de OmniDocBench (evaluador oficial, sin CDM) y en recortes de 338 fórmulas y 160
de UniMER-Test.

| Métrica (Edit_dist, menor es mejor) | Sin el módulo | Con fórmulas | Paddle | Techo |
|---|---|---|---|---|
| Fórmulas en bloque | 0.919 | **0.400** | sin medir extremo a extremo | — |
| Texto | 0.228 | 0.185 | | |
| Orden de lectura | 0.336 | 0.200 | | |
| Recortes (338 de OmniDocBench), ED media / BLEU-4 | | 0.167 / 0.779 | | |
| UniMER-Test (160), ED media / BLEU-4 | | 0.184 / 0.692 | 0.140 / 0.667 (plus-S) | |
| UniMER-Test (80), ED media, opción `formulanet_m` | | **0.084** (0.150 Pix2Text en la misma muestra) | 0.094 (plus-M, n = 40); 0.099 (plus-L, n = 80) | — |

**Página completa, 20-oct (`benchmark/formulas/RESULTADOS-formulas-oct20.md`, 40 páginas con fórmula en bloque).**
El error de hoy (0.390) es unos 0.09 de detección y unos 0.17 del lector:

| Qué se pone | ED de fórmula |
|---|---|
| Antes (layout S + Pix2Text) | 0.390 |
| **Ahora: layout V3 (`display_formula` 0.4) con S como compuerta barata** | **0.278** (−0.112 [−0.202, −0.037]) |
| V3 + `formulanet_m` (opt-in: ~10× tiempo antes del 21-oct, ~5.5× desde `fnet`; ~2.7 GB) | **0.156** (−0.122 [−0.193, −0.055] frente a V3 + Pix2Text) |
| Oráculo: cajas de la verdad + Pix2Text | 0.212 |
| Oráculo: cajas V3 + LaTeX de la verdad | 0.194 |
| Piso: cajas y LaTeX de la verdad | 0.039 |

Con V3 el orden de lectura pasa de 0.219 a 0.147. Usar `formulanet_m` solo cuando Pix2Text dude (confianza < 0.99)
daría 0.182; no está implementado. Refutados: margen del recorte, umbral 0.15 de V3, partir ecuaciones alineadas.
Desde el 21-oct (`fnet`, `benchmark/formulas/RESULTADOS-fnet-oct20.md`) `formulanet_m` genera fuera del `Loop` del ONNX
(codificador + paso, lotes de 8): 0.545× [0.51, 0.58] de tiempo con carga y LaTeX idéntico byte a byte en 512 + 88 + 128
fórmulas y en 55 páginas de Omni.

**Paddle en página (PP-StructureV3, una página por proceso bajo el tope de 8 GB):** terminó 42 de 55 páginas. Las 13 que
faltan son las de 40-80 fórmulas; una sola tardó 8494 s con carga. Sobre las 26 páginas con fórmula que terminó:

| Mismas páginas | Fórmula | Texto | Orden |
|---|---|---|---|
| Paddle | 0.115 | **0.036** | **0.067** |
| Legere V3 + Pix2Text | 0.232 | 0.140 | 0.076 |
| Legere V3 + `formulanet_m` | **0.123** | 0.140 | 0.076 |

En fórmulas, empate con `formulanet_m`; con Pix2Text gana Paddle (+0.117 [+0.001, +0.232]). **En el texto de estas
páginas Paddle gana por mucho** (+0.103 [+0.047, +0.171]). No es fila completa: con las 13 páginas pesadas la cifra de Paddle
cambiaría.

**Brecha de texto, 20-oct (`benchmark/formulas/RESULTADOS-textofor-oct20.md` y su `VERIFICACION`).** La brecha era de
ENSAMBLADO del Markdown y tenía dos defectos:
- `formulas=True` no adjuntaba las regiones de V3;
- los recuadros `inline_formula` le robaban la línea entera a su párrafo, también en el banco general.

Arreglados por defecto (`ConfigRegiones.inline="texto"`):

| Banco | Antes | Después | Diferencia (IC95) |
|---|---|---|---|
| 55 páginas con fórmula | 0.153 | 0.074 | −0.079 (−0.109 a −0.052) |
| OmniDocBench prueba | 0.0746 | 0.0598 | −0.015 |

La verificación lo confirma: 48 páginas sintéticas nuevas sin ninguna peor, y 129 de 129 páginas sin recuadro idénticas.

Frente a Paddle, en las 28 páginas con fórmula que terminó:

| Motor | Texto |
|---|---|
| Paddle | 0.032 |
| Legere antes | 0.165 |
| Legere después | 0.094 |
| Legere 21-oct (`formulas=True` + `tablas=True`, compuerta de idioma 1.4) | **0.025** |

**21-oct (`benchmark/formulas/RESULTADOS-textofor2-oct21.md`):** Legere 0.0253 frente a 0.0317 de Paddle,
−0.0065 (IC95 −0.044 a +0.015). No es significativo, pero Legere ya va por delante. La brecha que quedaba venía de
dos páginas:
- un libro chino que el idioma automático no detectaba (G3 1.31, compuerta 1.2 → 1.4);
- una tabla que sin `tablas=True` salía como texto monoespaciado.

Con fórmulas en línea, Legere 0.023 frente a 0.011 de Paddle; en el resto del texto, 0.003 frente a 0.017. Se
recomienda `formulas=True` junto con `tablas=True`.

Antes del 21-oct la diferencia era +0.063 (−0.012 a +0.154): ya no era significativa, pero Paddle seguía por delante. El informe del autor
decía «empate» con 0.074 para Paddle; esa cifra estaba contaminada por una página contada como vacía y por un filtro que
perdía las `.jpg`. Lo que queda es sobre todo una página en chino (Legere no lee CJK en este perfil) y una página girada
270°.

**Qué tiene Paddle:** PP-FormulaNet_plus S/M/L, solo en formato Paddle (el repo `_onnx` de Hugging Face está vacío).
Medido en la misma muestra de UniMER-Test con paddlepaddle 3.3.1 + paddlex 3.7.2 (`paddle_unimer.py`): gana a
Pix2Text sobre todo en fórmulas complejas impresas (ED 0.030 con L frente a 0.255). **Legere lo exportó a ONNX**
(`exportar_formulanet.py`, con un arreglo al `If` que `paddle2onnx` 2.1.0 deja mal) y lo integra como opción
(`LEGERE_FORMULAS_MODELO=formulanet_m`): 8 de 8 LaTeX idénticos a PaddleX, ED 0.084 frente a 0.150 de Pix2Text
(diferencia +0.066, IC95 [+0.014, +0.119]), a cambio de ~8 veces la RAM (2.7 GB) y 720 MB de modelo, sin descarga
alojada (`benchmark/formulas/RESULTADOS.md`). **Quién gana:** con el mismo modelo, empate de calidad (el de Paddle en
ONNX); con el defecto ligero de cada uno, Paddle en calidad y Legere en costo (~0.13 s por fórmula frente a 2-30 s de
Paddle en CPU, con la máquina cargada). Extremo a extremo en página no se midió a Paddle. **Limitaciones:** las fórmulas en línea quedan fuera; el detector S marca fórmulas con precisión 0.54 y recall 0.48
(V3 0.74/0.55, pero 50 veces más lento); cuesta ~1 s por fórmula y 120 MB de modelo; 2 de 15 páginas de control recibieron
regiones de fórmula espurias. **Reproducir:** `benchmark/formulas/` (`e2e_omnidoc.py`, `medir_recorte.py`,
`medir_unimer.py`).

### C.3 Sellos (texto curvo)

**Qué se midió** (`benchmark/sellos/RESULTADOS.md`): 40 páginas sintéticas con 49 sellos (circulares, ovalados,
rectangulares, tinta azul/roja/violeta/negra, giros, 150 y 300 dpi, limpios y degradados). CER de bolsa de palabras.

| Vía | Recall | CER (hallados) | CER total | Radicado / fecha exactos |
|---|---|---|---|---|
| **Legere** (`sellos.py`: tinta de color, polares, det/rec propios; opt-in) | **0.98** | **0.284** | **0.293** | 17/34, 25/39 |
| Paddle: seal_det + rectificador + rec v5 server, sobre nuestras cajas | 0.98* | 0.813 | 0.816 | 5/34, 9/39 |
| Paddle: pipeline de sellos completo (su layout marca los sellos) | **0.08** | 0.795 | 0.983 | 0/34, 1/39 |

\* es el recall de nuestro localizador: Paddle no localiza solo. Techo: **—** (sin verdad real). **Por qué gana:** el seal_det
de Paddle se entrenó con sellos redondos chinos; sobre texto latino agrupa líneas enteras en polígonos de 76-84 puntos y su
rectificador falla («calibration loss … Using get_rotate_crop_image»). Lo que hace mejor a Legere son tres decisiones
geométricas: aislar la tinta de color, desenrollar el anillo por polares y leer cada trozo en los dos sentidos. Con la
tinta aislada, la vía de Paddle solo baja de 0.813 a 0.773. **Limitaciones:** banco sintético; tinta negra sobre texto
negro (CER 0.47, recall 0.89); arcos < 12 px; sellos de forma libre no se localizan; en el corpus real, 25 sellos
localizados en 128 páginas, 16 con texto leído, **precisión no verificada** (sin verdad).

**Con datos ajenos** (`benchmark/verificacion/imagen/RESULTADOS.md`). Un generador nuevo con 48 sellos y 30 páginas
sin sello: tintas roja, violeta, azul, verde y negro-azulada; sellos completos, parciales, girados 30-90 grados y
con firma encima.

- Localización: recall **0.67**, frente a 0.40 antes de la segunda pasada de cierre ancho. Mejora
  significativa: +0.27, IC95 +0.15..+0.40.
- Lectura: CER total 0.70 (0.84 antes).
- Por variante: los parciales se quedan en 0.25 y la tinta negro-azulada en 0.11.
- Falsos positivos: 4 de las 30 páginas sin sello, por logos de color.
- En páginas reales escaneadas: de los candidatos que se revisaron, ninguno era un sello; eran logos, enlaces o
  marcas de agua. Por eso la función es opt-in.

Mejora posterior de la localización (logos, parciales, tinta negro-azulada, sellos rectangulares), en el banco de
confirmación del propio autor (semillas nuevas, una sola medición): recall 0.675 a 0.892 (+0.217, IC95
[+0.142, +0.292]); falsos por página sin sello 0.821 a 0.304 (-0.518, IC95 [-0.696, -0.339]); parciales 5/30 a 22/30;
negro-azulado 6/24 a 19/24. Sigue opt-in. **Con datos reales la evidencia es escasa:** en 1865 páginas revisadas a ojo
(1936 candidatos agrupados por parecido) solo hay 4 estampas negras de caucho (de 2 documentos), 8 emblemas
institucionales y **ningún sello de color**. La mejora, tal cual, perdía las 4 estampas (4/4 a 0/4) aunque bajaba los
falsos por página de 0.494 a 0.022; un ajuste posterior (en tinta oscura admite más relleno y 5 trazos o más sin
lectura) las recupera, 4/4, con +0.0064 falsos por página (IC95 [+0.0022, +0.0113]). Ese umbral se ajustó sobre los
mismos 4 positivos y no tiene confirmación aparte: el recall real no está confirmado (n=4) y el de los sellos de color
reales es desconocido. Siguen pasando enlaces azules y marcas de agua con texto.

**Lectura del arco (20-oct, `benchmark/sellos/RESULTADOS-arco-oct20.md`).** La lectura nueva lee cada banda entre anillos
(perfil radial), endereza el centro según el giro del sello y aísla la tinta de dos maneras, quedándose por zona con la de
más peso. `leer_sello(..., clasico=True)` conserva la lectura anterior. CER de bolsa (lo no hallado cuenta 1.0) frente a la
lectura clásica: banco de 49 sellos 0.368 → 0.299 (−0.061 [−0.117, −0.007]); banco de confirmación (96 sellos, semillas
nuevas, medido una vez) 0.580 → 0.474 (−0.106 [−0.150, −0.063]). Una tercera pasada para tinta desvaída va encendida dentro
del opt-in (`LEGERE_SELLOS_TENUE=0` la apaga). Costo: 1.75-2.4 veces la lectura clásica. **Verificación independiente**
(`benchmark/verificacion/sellos/RESULTADOS.md`; 150 sellos y 40 páginas sin sello, otras fuentes y estilos): 0.552 → 0.401
(−0.151 [−0.190, −0.113]); ninguno de 33 estratos empeora; la pasada tenue localiza 121 → 131 de 150 (CER −0.039
[−0.066, −0.016]) sin falsos nuevos; con los sellos apagados la salida es idéntica (18 páginas). Brecha que queda: el arco
sigue lejos del texto recto (0.096); un sello rojo sobre texto arrastra líneas del cuerpo, y la tinta negra desvaída no se
localiza. En 314 páginas reales los tres modos dan lo mismo (7 sellos en 6 páginas): la evidencia real es mínima.

Paddle no se corrió sobre este banco. **Reproducir:**
`benchmark/sellos/sintetico_sellos.py`, `medir.py` y `paddle_sellos.py` (ver su RESULTADOS).

### C.4 Gráficos a tabla

**Estado en Legere: existe y está medida, siempre opt-in.** Dos modos (ver
`benchmark/graficos/LEEME.md`):

- **F2, lector clásico** (`analizar(graficos=True)`, `Legere().leer_grafico(img)`, `LEGERE_GRAFICOS=1`): barras, barras
  horizontales, agrupadas, apiladas y sectores por color y geometría, con los ejes leídos por OCR. Solo CPU, sin modelo.
- **Híbrido** (`Legere(graficos="hibrido")` o `LEGERE_GRAFICOS=hibrido`): F2 y, si F2 no cubre el gráfico (líneas) o sale
  vacío o dudoso, un PP-Chart2Table propio (0.58 B, Apache-2.0, ONNX con decodificador de 4 bits; instalación con
  `python -m legereocr.graficos.c2t_modelo`, sha256 fijado). Puerta de anclaje (`LEGERE_GRAFICOS_ANCLAJE`) contra tablas
  inventadas sobre fotos y diagramas.

No es defecto: no cumple la compuerta (+0.10 RMS-F1 sobre F2 y menos de 10 s por gráfico).

| Banco (RMS-F1, IC95) | n | Legere F2 | Legere híbrido | Modelo propio solo | Paddle PP-Chart2Table | Techo |
|---|---|---|---|---|---|---|
| ChartQA val (real; probable dato de entrenamiento) | 36 | 0.714 | 0.861 | 0.937 | **0.953** (pareado, `RESULTADOS-g4-oct22.md`); 0.976 en 60 (`RESULTADOS-f2-oct21.md`; F2 − Paddle −0.243 [−0.332, −0.148]) | 0.948 (Legere) / 0.959 (con Paddle) |
| Sintético, alcance de F2 (semilla 50001) | 233 | 0.826 | 0.894 (+0.068 [+0.041, +0.099]; PRUEBA +0.049 [+0.017, +0.086]) | 0.679 | sin medición pareada | oráculo clásico 0.975; mejor de F2/modelo 0.915 |
| Sintético, reserva (semillas 2 y 3) | 406 | 0.803 | — | — | sin medir | oráculo 0.971-0.977 |
| ChartQA test / val reales, solo F2 | 398 / 370 | 0.789 / 0.776 (inventado 3.5 / 2.8 %) | — | — | — | — |
| Sintético semilla 0, F0 | 60 | — (oráculo clásico 0.958 en las 300) | — | — | 0.584 (0.477-0.690); inventa 23 % | oráculo − Paddle +0.387 [+0.280, +0.493] |
| PlotQA real, barras | 86 | 0.856 | 0.856 (no llama al modelo) | 0.832 | sin medir | 0.918 |
| Líneas (F2 no las lee), sintético / PlotQA | 67 / 100 | 0.000 | 0.684 / 0.734 estricta [0.66, 0.805] (0.939 posicional, generosa) | igual | sin medir | oráculo 0.851 (sintético) |

Dos aclaraciones sobre la comparación: (a) el único cara a cara con la misma métrica y los mismos gráficos es ChartQA, y
Paddle pudo entrenar con él; (b) en PlotQA y en el sintético Paddle no se midió pareado con F2 (un primer intento con el
punto de control equivocado salió ilegible y se descartó; el de F0 es un subconjunto distinto).

**Costo** (todo con la máquina cargada; no son cifras publicables):

| Ruta | Tiempo por gráfico | RAM |
|---|---|---|
| F2 | mediana 0.24 s, p95 ~0.7 s | normal |
| Híbrido | sintético: media 1.8 s, p95 13 s; ChartQA: mediana 0.3 s, p95 27.5 s (llama al modelo en 11-17 %) | pico ~4.3 GB |
| Modelo propio solo | 9-12 s (sintético y PlotQA), 27 s (ChartQA) | pico ~4.3 GB |
| Paddle PP-Chart2Table nativo | mediana 50.9 s, p95 116 s en esta corrida; 83 s de media y 70-100 s en F0 | pico 7.45 GB |

**Demanda y límites.** Solo ~11 % de las cajas `chart` de OmniDocBench local son gráficos de datos (1 que imprime sus
valores de 9; n pequeño), y en el corpus real casi todas son falsos positivos del detector (30 cajas, 1 gráfico real). El
modelo solo inventa 13.5-15.3 % de las celdas; el híbrido, 2.8 %. La puerta de anclaje (segunda versión) baja a 0 los
diagramas sintéticos que el modelo convertía en tabla (de 35 a 0 de 48), a costa de −0.018 [−0.031, −0.006] de RMS-F1
frente a no tener puerta.

**Gana:** Paddle en calidad sobre ChartQA; Legere en costo (F2 cuesta ~200 veces menos tiempo) y en leer sin modelo; el
modelo propio de Legere empata con Paddle en ChartQA a la mitad del tiempo. Fuera de ChartQA, sin medición cara a cara.

**Reproducir:** `benchmark/graficos/medir_f2.py`, `real_chartqa.py medir`, `g4_medir.py tabla`,
`paddle_chart2table.py` (en el venv de Paddle, bajo `benchmark/con_tope.py --gb 8`).

### C.5 Casillas marcadas

**Qué se midió** (`benchmark/casillas/RESULTADOS.md`): 864 casillas sintéticas en 48 páginas (150/300 dpi, limpio, medio,
fuerte; cuadradas y redondas; vacía, X, visto, rellena, tachón). Paddle PP-OCRv5 y PP-StructureV3: una casilla cuenta como
leída si una línea de su OCR cubre el centro y empieza por un glifo.

| Motor | Casillas leídas | Exactitud vacía/marcada | P marcada | R marcada | F1 marcada |
|---|---|---|---|---|---|
| **Legere** `detectar_casillas` (opt-in) | **0.987** | 1.000 | 1.000 | 0.987 | **0.993** |
| Paddle PP-OCRv5 | 0.068 | 0.983 | 0.960 | 0.036 | 0.069 |
| Paddle PP-StructureV3 | 0.068 | 0.898 | 1.000 | 0.013 | 0.026 |

**Por qué gana:** el detector de Paddle deja la casilla fuera de la línea de texto (emite un glifo en el 7 % de los casos)
y su API no tiene el estado de la casilla, ni tachado ni tipo de marca; Legere usa un MLP de numpy (~100 KB,
`legereocr/casillas.py`) con propuestas geométricas. **Techo:** optimista (el banco es el mismo del que se ajustó el
detector). **Limitaciones:** sintético; la «O» inicial de una línea (casilla redonda leída como letra) no se cuenta; el
desempeño en tinta real de formularios escaneados no está medido.

**Con datos ajenos** (`benchmark/verificacion/expediente/RESULTADOS.md`). Dos verificaciones independientes, con
generadores que el ajuste no vio: trazos con temblor, glifos ☐☑☒✘✔√, tenues, JPEG y casillas en formularios y
tablas.

- Segunda verificación, 69 páginas y 1725 casillas: detección **0.73** y estado correcto **0.68**.
  - El arreglo posterior (conservar la X/O suelta) subió la detección desde 0.55, una mejora significativa.
  - Por condición: limpia 0.84, degradada 0.72, tenue 0.62.
- Casillas de una celda tenue con desenfoque y JPEG: 0.18.
- Tachón de tres rayas: casi siempre mal.
- Falsos positivos: en texto corrido con «O»/«X» sueltas aparecen hasta 21 casillas `dudosa` en 16 páginas
  adversas. La regla de la «O» suelta se aplicó después (ver abajo).

**Regla de la «O» suelta, verificada por separado.**

- Hueco entre la marca y su línea (verificación independiente, 160 páginas, 150 y 200 dpi, mitad degradadas): falsos en
  prosa 155 a 50 (-2.62 por página, IC95 [-4.30, -1.12]); en tablas 47 a 4 (-1.07, IC95 [-1.95, -0.30]) con el recall
  igual (0.943). **Tiene coste:** en formularios apretados el recall baja de 0.454 a 0.430 (-0.024, IC95
  [-0.031, -0.017], significativo; el caso típico es «Si (O) No» pegado). Un umbral de 0.4 no quita falsos y uno de
  0.9 cuesta -0.047. En 70 PDFs reales (74 páginas con casillas) las detecciones pasan de 114 a 107; las 7 que se van
  eran la «o» de una conjunción, ninguna era una casilla.
- Forma de la marca (apoyo en la línea base de 3 o más vecinas): mejora **pequeña**. Verificada de forma independiente
  (224 páginas, 7 familias): recall en apretados 0.248 a 0.255 (+0.007, IC95 [+0.004, +0.011]) y falsos por página sin
  cambio. En 123 páginas reales (71 con casillas) las detecciones son idénticas. Tamaño, grosor, circularidad, aspecto y
  relleno no separan una «O» de un ○ o ◯. La «O» tipográfica usada como casilla («Sí O No O») queda en 0.032 en los tres
  estados: ninguna regla la distingue de una letra.

Paddle no tiene estado de casilla y no se corrió sobre estos bancos. Techo: sin dato.

**Red v2 y verdad real (20-oct, `benchmark/casillas/RESULTADOS-casillas-oct20.md`).** Banco ajeno nuevo (generador con
semillas 60000+, 8124 casillas): con `LEGERE_CASILLAS_V2=1` la detección pasa de 0.350 a 0.523 (+0.173 [+0.165, +0.182]),
el estado correcto de 0.321 a 0.513 y los falsos por página con casillas de 1.91 a 0.64; en el banco del verificador
anterior, que la red no vio, detección 0.722 → 0.825 y estado 0.671 → 0.820. Oráculo con las cajas de la verdad: estado
0.607 → 0.819 (el cuello son los candidatos, no la clasificación). Coste: en el banco propio los tachones densos caen de
0.98-1.00 a 0.82-0.90 (la red los confunde con relleno). **Verdad real: la precisión es muy baja en cualquier modo.**
En 159 páginas reales revisadas a mano hay solo 2 casillas; las detecciones son 167 (actual), 147 (v2) y 256 (v2 sin el
filtro de «brazos»): precisión 1.2 %, 1.4 % y 0.8 %. El recall real (2 de 2) no distingue nada. Por eso la función sigue
opt-in y v2 también.

**Falsas reales y tercer generador (20-oct, `benchmark/casillas/RESULTADOS-casillasfp-oct20.md`).** En las 159 páginas
reales, las falsas de v2 son:
- 93 logos o iconos (el 60 % según el oráculo);
- 21 manchas de imagen;
- 18 de ruido;
- 13 letras.

Filtros por contexto, opt-in, que se aplican después de elegir las casillas:

| Config | Falsas (159 págs etiquetadas) | Falsas (91 págs nuevas) | Recall en el banco ajeno |
|---|---|---|---|
| v2 | 147 | 100 | — |
| v2 + `LEGERE_CASILLAS_FP=1` | 58 | 50 | −0.005 [−0.007, −0.004] |
| v2 + `LEGERE_CASILLAS_FP=2` (estricto) | 29 | 33 | −0.019 |

Las 2 casillas ciertas se conservan siempre. La precisión real sigue baja: un icono redondo no se distingue de una casilla
redonda marcada. Con un tercer generador independiente (224 páginas, semillas 70000+), v2 sube la detección de 0.405 a
0.584: +0.179 [+0.135, +0.228], mejor en todas las familias salvo el escaneo fuerte (+0.043). Falta un corpus real con
casillas.

El 0.993 de arriba es el techo optimista del banco propio; con datos ajenos, la cifra a citar es 0.73. Paddle no se
corrió sobre estos bancos, pero en el propio no lee la casilla (0.068). **Reproducir:** `benchmark/casillas/paddle_banco.py`,
`medir.py`, `sintetico.py`.

## 6. D. Salidas

### D.1 Markdown (ensamblado por región de V3)

**Qué se midió** (`benchmark/markdown/RESULTADOS.md`): evaluador oficial de OmniDocBench 1.6.0 sobre el Markdown de
`benchmark/comparativa/paddle_estructura.py` (Paddle = PP-StructureV3 con ONNX Runtime) y el de Legere; ajuste de 62 páginas
(donde se afinó) y prueba de 129 (solo se confirma). Sin fórmulas/CDM. Sin tiempos (había otra corrida simultánea).

| Conjunto | Motor | Texto ED | Orden ED | TEDS | TEDS-estr. |
|---|---|---|---|---|---|
| ajuste (62) | Legere geometría | 0.172 | 0.254 | 62.2 | 67.7 |
| ajuste (62) | **Legere regiones de V3** | **0.083** | **0.211** | 67.2 | |
| ajuste (62) | PP-StructureV3 | **0.078** | 0.247 | **69.0** | **82.9** |
| prueba (129) | Legere geometría | 0.157 | 0.240 | 38.1 (63.8 con V3, C.1) | 43.0 (75.5 con V3) |
| prueba (129) | **Legere regiones de V3** | **0.075** | **0.190** | 63.8 | 75.5 |
| prueba (129) | PP-StructureV3 | 0.091 | 0.236 | 47.7 | 58.2 |
| ajuste (62) | **Legere + `inline_formula` no roba la línea** (20-oct) | **0.073** | **0.203** | 67.2 | |
| prueba (129) | **Legere + `inline_formula` no roba la línea** (20-oct) | **0.060** | **0.184** | 63.8 | |
| Techo | | 0.0675 de contenido con segmentación ideal; 0.089 con un párrafo por región de la verdad (ajuste, superado) | 0 con el orden de la verdad | 68.6 | 80.5 |

**Por qué gana el que gana.** La premisa anterior («la brecha de texto es de OCR») quedó **refutada**: el texto leído es
igual o mejor (error de contenido con segmentación ideal 0.0675 frente a 0.0710). La brecha de prueba (0.1565 - 0.0909 =
0.0656) es de ENSAMBLADO en bloques: 46 % bloques con fórmula en línea, 46 % texto latino mal partido en bloques, 9 %
chino, 1 % texto vertical. Por tipo de error: sobran caracteres en el bloque emparejado (+0.0478), faltan (+0.0186),
sustituidos (-0.0038: aquí Legere lee mejor). En 34 de 126 páginas Legere gana. Paddle agrupa por región del layout
(`layout_parsing`), Legere por geometría de líneas (`legereocr/salidas/markdown.py`, `post/parrafos.py`). Un párrafo por
región de PP-DocLayout_plus-L cerraba el 50 % de la brecha en prueba (0.157 a 0.124). Lo integrado (`salidas/md_regiones.py`) usa las regiones de PP-DocLayoutV3, en la MISMA inferencia que ya hacen tablas y orden (sin costo extra de
layout): un párrafo por región, orden de V3 solo si confirma columnas, listas y formularios por geometría. Prueba: texto
0.157 a **0.075** y orden 0.240 a **0.190**, ambos por delante de PP-StructureV3 (0.091 / 0.236). Partir líneas que
cruzan regiones resultó neutro y queda como opción. En 51 páginas reales se perdieron 9 de 15 678 palabras.
Orden y tablas: ver B.2 y C.1.

**Limitaciones:** en ajuste Paddle sigue 0.005 por delante en texto y gana TEDS (69.0 frente a 67.2). Quedan las fórmulas
en línea (46 % de la brecha antigua) y el chino. Las fórmulas en línea como LaTeX se probaron el 20-oct y no cierran
la brecha (techo −0.011 de ED y peor orden, `benchmark/formulas/RESULTADOS-forlinea-oct20.md`): en las páginas con
fórmula, 3 páginas explican 0.071 de 0.094 (una en chino, una de matrices que se giraba por error, ya corregida por la
compuerta de masa, y texto dentro de una tabla de V3); sin ellas Legere 0.026 frente a 0.037 de Paddle (n.s.). Texto pequeño y denso,
páginas con chino y páginas giradas pesan. Solo 191 páginas en inglés. La fila de tablas se mueve mientras el código de
`legereocr/tablas/` esté en cambio (una corrida del arnés de Markdown dio TEDS 56.9 en ajuste por esa causa, `benchmark/titulos/RESULTADOS.md`): el
número a citar es el de la versión congelada. **Reproducir:** `benchmark/markdown/analizar.py`; `medir.py legere
--variante NOMBRE --particion ajuste|prueba`; `medir.py paddle --carpeta DIR` (Paddle necesita ~14 GB de tope en páginas
grandes); `brecha.py` para la descomposición.

#### D.1.1 Bancos públicos completos (29-oct; no mezclar con las muestras anteriores)

Se ejecutó el evaluador oficial 1.6.0 de **OmniDocBench v1.6 sobre las 1651 páginas**, con el árbol integrado y todos
los idiomas:

| Text Edit ↓ | Orden Edit ↓ | TEDS ↑ | TEDS-estructura ↑ | Fórmula Edit ↓ | s/página |
|---:|---:|---:|---:|---:|---:|
| **0.10755655** | **0.19916532** | **73.70** | **85.41** | **0.77639173** | 3.4 |

Fuente: `benchmark/externos/datos/omnidocbench/resultados/completo_base/resumen.json` (evaluador nativo en Windows).
**Corrección del 31-oct:** el CDM sí se ejecutó (contenedor `legere-cdm:v1`, `benchmark/externos/cdm/`). El mismo evaluador
en Linux da Text Edit 0.10709 y TEDS 73.72 (en Windows `safe_latex_to_text` falla en silencio en 30 páginas), CDM 0.3253 y
**Overall oficial 65.18**; con el módulo de fórmulas opt-in (`LEGERE_FORMULAS=1`): Text Edit 0.10666, TEDS 73.72, orden 0.1772,
fórmula Edit 0.3554, CDM 0.6574 y **Overall 76.26**. Tabla completa en `benchmark/externos/LEEME.md`. Esta variante y su
configuración no son directamente comparables con las muestras de Paddle de la tabla anterior.

También se completó **olmOCR-bench: 1403 PDF y 8413 pruebas por variante**:

| Variante | Overall | absent | baseline | math | order | present | table |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | **45.0 % ± 1.0 %** | 32.0 | 99.9 | 0.1 | 57.8 | 53.8 | 64.2 |
| rasterizada | **46.7 % ± 0.9 %** | 30.1 | 100.0 | 0.0 | 63.5 | 56.2 | 69.1 |

Fuentes: `benchmark/externos/datos/olmocr_bench/resultados/completo_base.txt` y `completo_raster.txt`. El rasterizado
tiene IC95 [45.8, 47.6]. Los contadores `paginas_con_error` solo representan la última invocación porque no persistían
entre tandas: no acreditan cero errores OCR globales. Método, licencias y comandos: `benchmark/externos/LEEME.md`.

### D.2 Word

**Qué se midió** (`docs/WORD-EXCEL.md` §6): 24 páginas sintéticas (12 documentos, limpio y degradado) con verdad del
PDF original. Paddle = PP-StructureV3 3.7 (ONNX Runtime, tablas activadas), sus `.docx` tal cual (6.43 s/pág, 3.9 GB de
pico).

| Métrica | Legere limpio | Paddle limpio | Legere degradado | Paddle degradado |
|---|---|---|---|---|
| Páginas iguales al original | 1.00 | 0.92 | 1.00 | 0.92 |
| Error de posición, mediana (pt) | **1.9** | 123 | **4.3** | 139 |
| Error de tamaño de letra (pt) | 0.13 | 1.63 | 0.29 | 1.88 |
| Negrita F1 | 0.83 | 0.45 | 0.72 | no comparable |
| Imágenes presentes / IoU | **1.00 / 0.80** | 0 / 0 | **1.00 / 0.75** | 0 / 0 |
| TEDS de tablas / estructura | **0.99 / 1.00** | 0.83 / 0.87 | **0.99 / 1.00** | 0.25 / 0.85 |
| CER del texto del Word | 0.057 | 0.075 | 0.057 | 0.58 |

Techo: **—**. Seguimiento (`docs/WORD-EXCEL.md` §8): `foto_tabla_1` vuelve a 1 página; sello y firma de
color como PNG flotante con alfa (IoU 0.43 a 0.77); páginas reales 0.94 a 1.00. Con 13 documentos sintéticos limpios:
posición 0.70 / p90 5.5 pt, TEDS 0.99, CER 0.050; degradado 3.5 / 8.9 pt.

**Por qué gana:** Paddle escribe Times 12 en flujo y sin imágenes; Legere hace una maqueta geométrica
(`legereocr/salidas/word.py`, `figuras_doc.py`) con tablas nativas, títulos `Heading 1..n` sin cambiar la apariencia y
figuras ancladas. **Limitaciones:** el sintético es el corpus contra el que se afinó la maqueta, así que el margen es
optimista; la muestra real (sin verdad, referencia = OCR de Legere) apunta igual (páginas 0.94 contra 0.31, imágenes 0.62
contra 0); `xl` no ayuda en Word (TEDS 0.99 a 0.95); abiertos: escudo fundido con la cinta en un escaneo, sellos y firmas de
tinta negra, `real_texto_2` (corte de líneas en página inclinada), fotos de documento. **Maqueta de columnas, verificada de
forma independiente** (corpus propio de 28 PDF limpios y degradados, 56 pares): el CER de la prosa a varias columnas baja
0.297 (IC95 [−0.42, −0.17]) y tablas y listas no cambian; la negrita de los títulos de un renglón pasa de 5 a 9 de 9 en
limpio sin negritas falsas (en degradado, 2 de 9). Quedan mal tres páginas de 3 columnas justificadas (el OCR pega palabras
a través del medianil) y en 9 de 56 pares el p90 de posición empeora más de 20 pt; en 15 páginas reales, sin cambio
significativo. **Reproducir:**
`benchmark/word_excel/generar.py`, `correr.py`, `medir.py` (`docs/WORD-EXCEL.md` §4).

### D.3 Excel

**Qué se midió** (`docs/WORD-EXCEL.md` §6): las mismas 24 páginas. Paddle: `.xlsx` de StructureV3 (tablepyxl, todo texto).

| Métrica | Legere | Paddle | Techo |
|---|---|---|---|
| Números tipados | **99 %** (96.3-97.2 % en los grupos de §7-§8) | 0 % | — |
| Celdas F1 (con / sin posición) | **0.99 (0.99)** | 0.66 (0.85) | — |
| Celdas F1, degradado | 0.98-1.00 | 0.00 | — |
| Real (18 archivos, sin verdad) | 95.1 % tipados | — | — |

**Por qué gana:** Legere escribe datos tipados con hojas Índice / Texto / Campos; Paddle pasa todo como texto.
**Limitaciones:** mismo sintético afinado que D.2; en real no hay verdad de celdas; `xl` baja el F1 de 0.99 a 0.91.
**Reproducir:** igual que D.2.

### D.4 JSON y salida para LLM

Legere entrega JSON canónico con bloques, campos y relaciones (etiqueta a valor) y anclaje; Paddle entrega bloques del
layout. El cara a cara es una tarea de extracción ciega con un LLM sobre derivados reales (`benchmark/tarea/LEEME.md`):
**sin fuente pública**: no hay cifra publicable porque los derivados son documentos reales y las corridas viven en carpetas
gitignoradas. Gana: sin dato público.

### D.5 PDF buscable, transcrito, hOCR, ALTO

Legere produce PDF buscable (fiel, presentable con MRC-lite y PDF/A-2B validado con veraPDF, transcrito), hOCR 1.2 y ALTO
v4. **Paddle no tiene estas salidas.** No hay cara a cara; la verificación del PDF/A es de estructura (veraPDF), no de
calidad frente a Paddle. Funciones nuevas relacionadas: índice del PDF (9).

## 7. E. VLM y LLM, y F. Despliegue

### E.1 Documento con VLM

Paddle: PaddleOCR-VL 0.9B (prompt por clase, unión de páginas). Legere: **consenso con un VLM local, opt-in**
(`legereocr/consenso/vlm.py`, `Legere(vlm=URL)`): para los renglones con campos críticos (fecha, monto, código) pide una
segunda lectura a PaddleOCR-VL-1.6 GGUF (Apache-2.0, llama.cpp en Docker/WSL) y deja la discrepancia en el JSON sin quitar
texto (`benchmark/RESULTADOS-VLM.md`).

| Medida | Resultado |
|---|---|
| 13 casos reales | 9/13 a 10/13 (+1: una fecha con letra corregida; sobre 4 casos consultados, no es estadística) |
| Falsas alarmas en 15 páginas limpias | 6 de 110 recortes (5.5 %) a 1 de 98, y la que queda es un error real |
| Costo | 34.9 s por recorte, 228 s por página densa (CPU compartida con otras cargas) |

**Paddle-VL como función completa de documento: sin medir** (CER GT y s/pág en CPU sin medir). Gana: sin dato.
No es un default de Legere. **Reproducir:** `benchmark/vlm/recolectar.py` y `medir.py`; servicio: `servicios/vlm/LEEME.md`.

### E.2 Extracción de campos con LLM

Paddle: PP-ChatOCRv4 (recuperación + prompts; exige un LLM). Legere: capa relacional y anclaje (9, D.4); el LLM va fuera.
Sin cara a cara (requiere un endpoint de LLM). Gana: sin dato.

### E.3 Traducción con layout

**Estado en Legere: existe y está medida, opt-in** (`docs/TRADUCCION.md`, extra `[traducir]`; `import legereocr` no la
carga). Flujo: un OCR, `segmentos_traducibles`, traducción local y `reinsertar` en la geometría original (Markdown, JSON,
Word, PDF transcrito, hOCR, ALTO; celdas de tablas incluidas). Se activa con `Legere().traducir(ruta, a="en")` o
`legere traducir RUTA -o salida --a en`. Motor: Opus-MT tc-big (Marian) en ONNX Runtime, pares es→en y en→es, sin torch.
Protege cifras, fechas, códigos y referencias compuestas con marcadores; si no puede conservarlas, deja el segmento sin
traducir.

**Paddle: PP-DocTranslation** es PP-StructureV3 más un `chat_bot` configurado como LLM **remoto**
(salida Markdown). No hay traducción local en Paddle, y PP-DocTranslation no se
corrió (exige un endpoint de LLM). **Sin medición cara a cara; no se declara ganador**: son cosas distintas (local, sin red
y sin datos que salgan del servidor, frente a un LLM remoto).

| Medida (PRUEBA disjunta, 260 segmentos, chrF++, `benchmark/traduccion/RESULTADOS-t2c-oct22.md`) | Legere int8 | Legere fp32 | Referencia LLM | Legere int8 − LLM [IC95] |
|---|---|---|---|---|
| es→en, todo | 65.04 | 65.48 | 70.67 | −5.64 |
| es→en, FLORES / JRC / sintético | 57.16 / 70.34 / 68.50 | 57.50 / 71.38 / 68.13 | 62.42 / 76.00 / 74.68 | −5.26 [−7.0, −3.6] / −5.65 [−9.3, −2.6] / −6.18 [−10.1, −2.4] |
| en→es, todo (con glosario es-legal) | 64.77 (62.84 sin él) | 63.01 sin glosario | 69.69 | −4.92 |
| Cifras alteradas | 0 en todas las corridas | 0 | — | — |

La «referencia LLM» son traducciones de un LLM hechas para el banco, no el LLM de Paddle. La compuerta propia
(LLM − 5 chrF++ por banco, 0 cifras alteradas) **no se cumple completa**: sirve para traducir sin alterar cifras, no
sustituye al LLM en redacción libre. El glosario legal en→es cierra el 51 % de la brecha en el sintético, que tiene
circularidad; en 120 pares de texto legal paralelo real la verificación independiente midió −4.73 chrF++ [−6.20, −3.44]
con él (`docs/TRADUCCION.md`), por eso es opt-in. Ida y vuelta con identidad sobre 43 imágenes del banco GT: 0
diferencias en las seis salidas (`benchmark/traduccion/RESULTADOS-t1-oct21.md`).

**Costo** (con carga, no publicable): INT8 1.3 s por página sintética y 0.97 GB de pico; fp32 3.2-3.8 s y 2.18 GB; la
diferencia INT8 − fp32 no es significativa (−0.44 [−1.52, +0.30] es→en; −0.17 [−1.19, +0.53] en→es).

**Límites:** solo es↔en; el PDF transcrito usa Helvetica (otros alfabetos salen «?»); los ONNX convertidos no están
alojados para descarga (decisión abierta: el alojamiento depende de la publicación).

**Gana:** sin dato cara a cara.

**Reproducir:** `benchmark/traduccion/t2c_medir.py`, `t2c_puntuar.py`, `ida_vuelta.py` (bajo `benchmark/con_tope.py --gb 8`).

### F.1 Servicio HTTP

Paddle trae un servicio básico (`paddlex --serve`) que atiende en serie y sin tope de cola. Legere
tiene `legereocr/servicio/` (extra `[servicio]`, Starlette + uvicorn): trabajos asíncronos y síncronos, lotes, cola
con 429, plazo por trabajo, reciclado y tope duro de memoria por proceso, token, `/metricas` de Prometheus y un
servidor MCP por stdio (variables en `docs/CONFIGURACION.md` §9; seguridad en `SEGURIDAD.md` §VECTOR 7, auditada en
A4 de la auditoría de seguridad). Medido con `benchmark/servicio/medir.py` (páginas sintéticas A4 a 200 dpi, una por petición
síncrona, bajo `con_tope --gb 8`, máquina con otras cargas):

| Clientes | Legere, 1 proceso: p50 / p99, pág/min | Legere, 3 procesos | PaddleX 3.7.2 serving |
|---|---|---|---|
| 1 | 1.86 / 1.87 s, 33.3 | 1.78 / 1.90 s, 33.9 | 3.98 / 4.00 s, 15.2 |
| 2 | 3.78 / 3.83 s, 32.4 | 2.75 / 2.84 s, 44.1 | 7.94 / 7.98 s, 15.1 |
| 4 | 6.53 / 7.39 s, 36.0 | 4.32 / 7.96 s, 45.3 | 15.55 / 15.90 s, 15.4 |
| 8 | 11.71 / 13.70 s, 39.9 | 11.82 / 13.89 s, 41.8 | 36.78 / 38.17 s, 13.7 |

No son los mismos modelos (Paddle con sus defectos: PP-OCRv6 medium en ONNX Runtime, orientación activa): se comparan
los servicios tal como vienen; 0 errores en los tres. Gana Legere en rendimiento y en límites; la diferencia de
modelos explica parte de la de latencia. Limitación: una sola corrida con el máquina con otras cargas.

### F.2 Backend acelerado

Paddle: HPI elige OpenVINO, ONNX Runtime o TensorRT. Legere: extra `rapido` (OpenVINO), opt-in, 0.67 s/pág; extra `gpu`
(DirectML/CUDA). Con `enable_hpi=True` (ultra-infer 1.2.0, OpenVINO, solo Linux) el reconocedor de Paddle no compila en
PaddleOCR 3.7.0 (error de traducción ONNX en nodos Reshape): ver 10.1.5. Gana Paddle en catálogo de backends; en el único
backend medido en esta máquina, Legere con `rapido` va por delante (10.1).

### F.3 Idiomas

Legere: `idioma=` acepta **113 códigos** (antes 83; cubren los ~106 idiomas que Paddle asigna a sus reconocedores
PP-OCRv5 multilingües, más alias de región); **88 están medidos** y **62 llegan a nivel A** (CER <= 0.03 en limpia y <= 0.10
en fuerte). Texto sintético de dominio público (Declaración Universal de Derechos Humanos, `unicode-org/udhr`), unos 400-800
caracteres por idioma (`benchmark/RESULTADOS-IDIOMAS.md`, `benchmark/idiomas/RESULTADOS-idiomas-oct20.md`). Sin medir, por
falta de texto público: av, ba, ce, sd, dar, inh, lki, lez, tab, mhr, mo, udm, bua, xal, ang, sck, new, gom, bgc, bal, pi.
Los reconocedores multilingües son los oficiales PP-OCRv5 de PaddlePaddle; Paddle no tiene más modelos que estos 12. Para
lv, mt, ro, lt, is, tr, az y vi Legere usa el ONNX oficial vigente de `latin_PP-OCRv5_mobile_rec` (836 letras, `rec_latin_ext`),
que trae letras que el espejo usado antes no tenía (ā ē ģ ķ ļ ņ, ċ ġ ħ, ă ș ț, ơ ư): lv pasó de 0.111 a 0.002 en limpia.
Paddle declara 100+ idiomas ([README](https://github.com/PaddlePaddle/PaddleOCR)) y 106 en los reconocedores PP-OCRv5 multilingües
([documentación](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.md)). **Sin cara a cara:** son los mismos modelos.
**Verificación independiente** (`benchmark/verificacion/idiomas/RESULTADOS-idiomas-v2.md`, texto y fuentes propios, 24 idiomas):
sin regresión (texto idéntico en el GT, XFUND y 8 idiomas que no cambian, 787 corridas); los 8 de `rec_latin_ext` mejoran en
limpia y media (−0.049 [−0.053, −0.045]) y no empeoran en fuerte. El nivel A se sostiene en limpia y media, pero el umbral de
fuerte depende de la fuente: con otras fuentes ro (0.118), is (0.180), kv (0.177) y oc (0.103) lo pasan. Léase «nivel A» como
«A en el banco UDHR».

Debilidades medidas: CJK con ruido fuerte, zh-tw 0.259 y japonés 0.220. Chino limpio ya no lo es: era 0.315 y pasó a
0.000 (21-oct, `benchmark/idiomas/RESULTADOS-cjk-oct20.md`; la bandera de ruido y el corte por reglas rompían los
ideogramas nítidos). En páginas de 7 líneas, Legere 0.0007 / 0.0065 / 0.0000 (zh / zh-tw / ja), igual a su techo, frente
a 0.0021 / 0.0079 / 0.0023 de Paddle; vietnamita 0.157 en limpia (las letras con punto debajo, ạ ệ ọ…, no están en
ningún diccionario de Paddle: piso ~12 %); azerí sin la ə (61 de 738 letras) y osético sin la ӕ, que el modelo nunca emite
(sustituirlas por letras parecidas no cambió nada); árabe/persa/urdu requieren reordenamiento (no combinar con `beam`). Alfabetos sin modelo oficial ONNX (hebreo, bengalí, georgiano,
armenio) quedan fuera. **Reproducir:** `benchmark/idiomas/medir.py`.

## 8. Lo que Paddle tiene y Legere no

Dicho tal cual:

- **PaddleOCR-VL y el flujo completo con VLM** (prompt por clase, unión de páginas): Legere solo ofrece un consenso opt-in
  en renglones con campos críticos (E.1), sin medir contra VL.
- **Gráficos a tabla** (PP-Chart2Table): Legere los lee, opt-in (F2 clásico y modo híbrido con modelo propio); Paddle sigue por delante en
  calidad sobre ChartQA (0.953-0.976 frente a 0.861 del híbrido) a 51-83 s por gráfico (C.4).
- **Traducción de documento con layout** (PP-DocTranslation): Legere tiene traducción local opt-in (es↔en, chrF++ 65.04 y 64.77, E.3);
  Paddle traduce con un LLM remoto y no se midió cara a cara. Ya no es brecha de función.
- **Extracción con LLM empaquetada** (PP-ChatOCRv4): en Legere el LLM va fuera.
- **Un catálogo mayor de backends** (HPI con TensorRT); Legere tiene ONNX Runtime y OpenVINO (`rapido`).
- **Layout de 20 clases con los modelos grandes** como defecto: Legere usa S (5 MB) por defecto y V3/L opcionales.
- **Fórmulas con PP-FormulaNet por defecto**: Legere usa Pix2Text por defecto (más liviano, peor en fórmulas complejas)
  y ofrece el mismo FormulaNet exportado a ONNX como opción, sin descarga alojada (C.2).
- **Idiomas:** ya no es brecha de cobertura (113 códigos con los mismos reconocedores, F.3). Con el idioma indicado, CJK
  limpio queda a la par de Paddle o por delante (0.0007 frente a 0.0021 en zh). Falta detectar el idioma por página:
  sin `idioma=`, una página china sale basura; vietnamita queda en nivel B (0.157) con el mismo modelo.

## 9. Lo que ninguno de los dos tenía y Legere añadió

Funciones nuevas ya implementadas. Ningún otro OCR abierto leído las trae (cada ficha dice qué se
leyó). Los números son del propio Legere (sin cara a cara posible), con las fuentes citadas por función.

| Función | Qué hace | Número medido | Estado |
|---|---|---|---|
| Anclaje y verificación de valores (`anclaje.py`, `legere ubicar`) | dice si un valor está en el documento y dónde | limpio: P/R estricta 1.000/1.000, IoU de caja 0.84; fuerte: 1.000/0.800; 0/180 valores fabricados anclan como exactos (2 docs reales, conteos) | implementado |
| Control de calidad por página (`calidad.py`) | puntaje, causas, página en blanco o duplicada | P/R 1.00/1.00 en 78 páginas sintéticas con causa conocida; AUC 1.0 (3 mal leídas frente a 23 bien leídas); duplicadas 7/7 sin falsos positivos | implementado |
| Manifiesto de integridad (`manifiesto.py`, `legere verificar`) | sha256 de origen, salidas y modelos, parámetros | 30 pruebas: 1 byte alterado se detecta; 15 nombres hostiles rechazados | implementado |
| Firmas digitales del PDF (`ingesta/firmas.py`) | detecta `/Sig`, avisa antes de invalidarlas | 22 pruebas con PDFs sintéticos; validación criptográfica pendiente | implementado |
| Foliación (`foliacion.py`) | folio impreso, saltos, repetidos, desorden | 300 docs lógicos: lectura P 0.989 / R 0.944; con OCR real en 52 PDFs: P 0.997 / R 0.929; salto 13/13, repetido 13/13, desorden 10/13 | implementado |
| QR y códigos de barras (`codigos.py`, extra `[codigos]`) | decodifica y localiza | recall 1.00 / precisión >= 0.95 en limpio, 0.5x, giro 12° y ruido; caso duro: QR 0.65, PDF417 0.00 | implementado, opt-in |
| Casillas con estado (`casillas.py`) | vacía, marcada, tachada, dudosa | F1 de «marcada» 0.993 frente a 0.069 de Paddle (C.5) | implementado, opt-in |
| Sellos con texto en arco (`sellos.py`) | localiza y lee sellos | CER 0.284 frente a 0.813 de Paddle (C.3) | implementado, opt-in |
| Anonimización fase 1 (`anonimizar.py`) | reconstruye el PDF con zonas quemadas y lo verifica | 25 pruebas; PoC independiente 0 hallazgos frente a 10 vías en el origen; 0 residuos en 2 docs reales | implementado; pendiente de una revisión de seguridad independiente |
| Índice del PDF y metadatos (`salidas/indice_pdf.py`) | marcadores jerárquicos, título, idioma | último medido: precisión 0.965, recall 0.769, nivel 0.855, página 1.00 en sintético con OCR real, 1.5 ms por documento (la fuente es el mensaje del commit; `benchmark/pdf_indice/medir.py`). Opción con layout (opt-in), verificada de forma independiente en 22 documentos: marcadores a la página correcta 210/210, hallados 210/216, PDF válido en dos lectores 22/22, sin layout avisa y no falla; tras alinear la medida de nivel con la del Markdown, nivel correcto 91 a 124/216 y coincidencia con el Markdown 128 a 193/216. Paddle no tiene la función | implementado; la opción con layout, opt-in |
| Firmas en expediente (rótulo con o sin firma) | `si`, `dudoso` o `no` por rótulo | verificada de forma independiente: la alerta en rótulos vacíos baja de 0.296 a 0.202 (-0.095, IC95 [-0.138, -0.051]) sin perder alerta en firmadas (-0.019, no significativo; coste: `si` en firmadas 38 a 32). Regla de letra alta con ajuste: precisión de `si` 0.942 (IC95 [0.89, 0.98]) en el escenario realista, **recall 0.36** (las rúbricas largas quedan en `dudoso`); en el escenario adverso 0.870, nunca llega a 0.9; en real, 3 `si`, los 3 firmas a ojo (n chico). Segunda verificación (20-oct, `benchmark/expediente/RESULTADOS-expediente-oct20.md`, banco nuevo de 816 bloques en 1, 2 y 3 columnas): el arreglo de la zona no toca `si` (P 0.960, R 0.225) y baja la falsa alarma −0.078 [−0.121, −0.040] con recall de alerta +0.056. **Límite real:** en 14 rótulos reales los 4 firmados salen `dudoso`, ninguno `si`: la firma toca las rayas o el sello y el clasificador de componentes no la ve (límite conocido). Paddle no tiene la función. Techo: sin dato | implementado |
| Comparar versiones (expediente) | agregado, quitado o `incierto` | con OCR de por medio, un cambio cuyas palabras ya están al otro lado pasa a `incierto`. 24 páginas reales, una medición: precisión 0.629 a 0.684 (IC95 [0.000, +0.146]) y 0.628 a 0.730 (IC95 [0.000, +0.214]); recall igual (0.830 y 0.862); falsos 42 a 32 y 40 a 30. **Tendencia, no significativa** (el IC95 toca 0); se queda porque no baja nada. 20-oct (`benchmark/expediente/RESULTADOS-expediente-oct20.md`): 48 casos benignos (reflujo, guiones, formato de cifras, ruido) dan 0 falsos; opt-in `LEGERE_COMPARAR_CABECERA=0.15` baja los falsos por página −0.30 [−0.50, −0.10] en ajuste y −0.20 [−0.40, −0.05] en confirmación, sin perder recall. Quedan ~1.2–2.5 falsos por página de nativo contra escaneo: texto de imágenes del cuerpo (límite conocido). Paddle no tiene la función. Techo: sin dato | implementado |
| Consenso con VLM (`consenso/vlm.py`) | segunda lectura de campos críticos | 10/13 casos (E.1) | implementado, opt-in |
| Partir un lote en documentos (`segmentacion.py`, `legere cortes`) | propone dónde empieza cada documento de un lote escaneado (no escribe nada) | verificada de forma independiente: generador ajeno (40 lotes, 154 cortes) F1 0.757 a 0.761 sin pérdida; falsos cortes en anexos 28 a 9; tras corregir «Anexo a la resolución…», F1 0.806 a 0.887 (IC95 [+0.048, +0.120]) en una partición nueva. Real: 55 PDF, 297 páginas, 60 documentos, F1 0.733. Abiertos: cartas continuadas con «Ref.» o «Asunto» en la segunda hoja. Paddle no tiene la función. Techo: sin dato | implementado |
| Pliegues (`LEGERE_PLIEGUES=1`; `=uvdoc` el modo anterior) | rectificar por columnas las páginas con líneas quebradas | fuerte 0.1112 a 0.0391 (A.5); verificado −0.028 en deformaciones propias | implementado, opt-in |

Pendientes con ficha pero sin código: sellos visuales como hecho,
manuscrito, PDF/UA, show-through.

## 10. Velocidad

Hoy solo se midió una cosa: el OCR de página (10.1). Lo demás se lista en 10.2.

### 10.1 Medición de OCR de página (antes «Recursos»)

**Condiciones.** Remedido el 18-oct-2026 en UNA sola sesión, con el equipo sin otros procesos de desarrollo
(sus servicios ajenos seguían corriendo). Legere en una versión congelada (copia aparte; ya trae el
reconocedor acelerado por lotes de píxeles), Paddle en la misma sesión. Windows, procesos independientes
lanzados con `benchmark/comparativa/medir_proceso.py`: afinidad fija a 8 núcleos físicos (`0x5555`) para TODOS,
8 hilos de cómputo (`LEGERE_INTRA=8, LEGERE_WORKERS=1`; Paddle `intra_op_num_threads=8`), tope duro de memoria
de 8 GB por proceso (Job Object) y, además, la corrida entera dentro de `benchmark/con_tope.py --gb 8`; 20
páginas de la muestra fija de velocidad (1 de cada 9 del corpus) con calentamiento, 3 rondas con las celdas
**intercaladas** y mediana de las rondas. Host con más de 30 GB libres antes de cada bloque; ningún proceso pasó
de 3.6 GB (Paddle server) y todos los códigos de salida fueron 0 salvo lo anotado en 10.1.3. CPU-s = usuario +
kernel de todo el proceso; RAM pico = working set del árbol (muestreo cada 50 ms), incluye la carga de modelos.
Paddle usa el brazo `-1600` (el de defecto no cabe en el tope, ver A.1.4). Las celdas `-tiny` fijan
`LEGERE_DET_MODELO=det_v6_tiny` sobre el mismo perfil (calidad: `benchmark/catalogo/VALIDACION-DET-V6-TINY.md`).
Las cifras de la corrida anterior (la versión congelada, máquina más cargada) quedan superadas: no se mezclan.
Paddle v6 y el motor nativo NO se remidieron (siguen siendo mucho más lentos; ver 10.1.5).

**Re-medido tras el cambio de RAM (19-oct-2026).** La RAM pasó de 2 × 32 GB a 5600 MT/s a 2 × 48 GB a 5200 MT/s,
con ~7 % menos de ancho de banda teórico. Se repitió 10.1.1 con la misma versión, las mismas 10 celdas, 3 rondas
y el equipo sin otras cargas de desarrollo. Resultado: ninguna celda empeora.

- ONNX Runtime: entre 5 y 9 % más rápido (`equilibrado` + tiny 1.34 → 1.25 s/pág).
- OpenVINO: entre −1 y +2 %.
- Paddle: v5-mobile 0.80 → 0.76 s/pág, v5-server 1.56 → 1.54.

Las cifras de la tabla siguen valiendo y son, si acaso, conservadoras; no se reemplazan, para no mezclar sesiones.
Datos en `benchmark/comparativa/resultados/tiempos_estable_5200mts.json`.

**Re-medido con el mismo runtime en los dos lados (21-oct-2026): velocidad y estabilidad.** ONNX Runtime 1.31.0
en Legere y en Paddle; en las celdas `rapido`, OpenVINO 2026.4.1 (la última) con ORT 1.31. Legere en una versión congelada. Mismas 20 páginas, 8 núcleos físicos (`0x5555`), 8 hilos, celdas intercaladas. Cuatro corridas en el
mismo día: 3 rondas con prioridad por debajo de lo normal, y 3, 5 y 8 rondas con prioridad normal. La de 8 rondas
solo midió Legere `equilibrado` (ORT) y Paddle v5-mobile. El equipo siguió con sus servicios ajenos. Cifras sobre todas las
rondas de cada celda:

| celda | rondas | s/pág mediana | mejor ronda | peor ronda | peor/mejor | CPU-s/pág | RAM pico MB |
|---|---|---|---|---|---|---|---|
| Legere equilibrado (ORT) | 19 | 1.05 | 0.97 | 1.17 | 1.20 | 2.9 | 746 |
| Legere maximo (ORT) | 11 | 1.09 | 0.97 | 1.16 | 1.20 | 3.2 | 744 |
| Legere equilibrado + `rapido` | 11 | **0.84** | 0.78 | 0.97 | 1.25 | 3.0 | 2554 |
| Legere maximo + `rapido` | 11 | 0.86 | 0.71 | 1.04 | 1.46 | 3.3 | 2550 |
| Paddle v5-mobile (ORT) | 19 | 1.26 | 0.84 | 1.92 | **2.27** | 9.8 | 1583 |
| Paddle v5-server-1600 (ORT) | 11 | 2.14 | 1.67 | 3.68 | **2.21** | 16.4 | 3614 |

- **Paddle puede ser más rápido, pero es muy sensible.**
  - En su mejor ronda Paddle v5-mobile (0.84 s/pág) le gana a Legere con ORT (0.97); su 0.80 del 18-oct solo se
    reproduce en rondas limpias.
  - Su peor ronda tarda 2.27× la mejor, y entre corridas su mediana fue de 0.92 a 1.46.
  - Gasta 6.5–14.7 s de CPU por página, más cuanto más lenta la ronda.
- **Legere es estable.**
  - Con ORT su peor ronda es 1.20× la mejor y su CPU por página casi no se mueve (2.6–3.1).
  - Sobre todas las rondas, Legere con ORT (1.05) va por delante de Paddle v5-mobile (1.26), y `maximo` (1.09) tarda la
    mitad que Paddle v5-server (2.14).
  - Con `rapido`, la mediana de Legere (0.84) iguala la mejor ronda de Paddle v5-mobile y su mejor ronda (0.78) la supera.
  - En la corrida más limpia (5 rondas) las medianas fueron:

    | celda | s/pág |
    |---|---|
    | Paddle v5-mobile | 0.92 |
    | Legere ORT | 1.07 |
    | Legere `rapido` | 0.79 |

- **El spinning explica buena parte de la diferencia (experimento, 5 rondas).** Paddle deja activo el spin-wait de
  ORT, el valor por defecto; Legere lo apaga en todos los perfiles porque compite con los demás servicios del host
  (`legereocr/perfiles.py`). En la misma corrida, con `LEGERE_SPINNING=1`:

  | celda | s/pág | peor/mejor | CPU-s/pág |
  |---|---|---|---|
  | Legere ORT con spinning | 0.93 | 1.23 | 4.4–6.1 |
  | Paddle v5-mobile | 1.05 | 1.24 | 6.8–8.6 |

  En la corrida de 5 rondas, sin spinning, Legere había marcado 1.07 y 1.09. Con spinning Legere va más rápido que
  Paddle, pero se vuelve tan variable como él y gasta casi el doble de CPU. Para una máquina dedicada
  `LEGERE_SPINNING=1` es una opción; en un máquina con otras cargas conviene el defecto.
- **Qué interfiere (monitor por núcleo y por proceso, corrida de 8 rondas, una muestra cada ~10 s).**
  - Un antivirus del sistema estuvo activo en 97 de cada 100 muestras, con ~30 % de un núcleo de media.
  - Un servicio de base de datos ajeno aparece de forma intermitente, ~18 % de un núcleo cuando está.
  - Con spinning, Paddle tiene los 8 núcleos medidos al 82 % aun esperando. Cuando cualquiera de esos procesos cae en
    un núcleo medido o en su hermano SMT, los 8 hilos esperan al más lento.
- **Qué cifra mirar.** En un máquina con otras cargas, el caso real, importan la mediana y la estabilidad; en una máquina
  dedicada, la mejor ronda. Se publican las dos.

Datos en `benchmark/comparativa/resultados/`:
- `tiempos_estable_ort131.json`: prioridad baja;
- `tiempos_estable_ort131_pnormal.json`: normal;
- `tiempos_ort131_5r.json`: 5 rondas;
- `tiempos_ort131_8r.json`: 8 rondas;
- `tiempos_ort131_spin.json`: el experimento del spinning.

**RAM.** El pico de Legere subió respecto del 18-oct: con ORT, 454 → ~745 MB; con OpenVINO, 1.56 → ~2.55 GB. **No es
de ORT 1.31.** El paquete del 18-oct, con el mismo ORT 1.31, da 490 MB con ORT y 1.54 GB con OpenVINO.
Lo subió algo integrado después. **Causa:** PP-DocLayoutV3, el orden de lectura por red, que se abre en las páginas con columnas sospechosas: en ORT son +245 MB de sus activaciones y en OpenVINO +950 MB. **Arreglo**: V3 siempre en ORT, también con `rapido`; el pico de `rapido` baja a ~1.8 GB con texto idéntico. Paddle no tiene orden de lectura por red en este camino; con `LEGERE_ORDEN=heuristica` Legere vuelve a ~490 MB.

**Re-medido después de los dos cambios (21-oct-2026, tarde,).** Los cambios son V3 en ORT y `maximo` escalando
por regiones. Mismas 20 páginas y núcleos, 5 rondas intercaladas, prioridad normal, sin otros procesos propios corriendo. Un
monitor anotó cuánta CPU gastaba lo ajeno en cada ronda: el antivirus, un servicio de base de datos y dos procesos Python ajenos a
~1 núcleo cada uno. La CPU ajena varió entre 0.5 y 2.4 núcleos según la ronda, así que además de la mediana se da el
tiempo estimado con carga ajena cero: una recta de s/pág contra la CPU ajena de cada ronda, leída en cero. Es
indicativo, con 5 puntos por celda (13 en las de `rapido`).

| celda | s/pág mediana | rango | con carga ajena 0 | s/pág por núcleo ajeno | CPU-s/pág | RAM pico MB |
|---|---|---|---|---|---|---|
| Legere equilibrado (ORT) | 1.06 | 0.98–1.17 | 0.96 | +0.09 | 2.8 | 789 |
| Legere maximo (ORT) | 1.08 | 1.06–1.17 | 1.04 | +0.04 | 3.3 | 1735 |
| Legere equilibrado + `rapido` | 1.03 | 0.83–1.07 | 0.78 | +0.14 | 3.7 | 1801 |
| Legere maximo + `rapido` | 0.90 | 0.82–1.06 | 0.74 | +0.15 | 3.8 | 2892 |
| Paddle v5-mobile (ORT) | 1.36 | 0.99–1.64 | 1.10 | +0.21 | 10.6 | 1582 |
| Paddle v5-server-1600 (ORT) | 2.19 | 2.10–2.41 | 1.99 | +0.20 | 16.9 | 3615 |

- **Sensibilidad medida.** Cada núcleo que ocupa otro proceso le suma a Paddle ~0.20 s por página. A Legere con ORT
  le suma 0.04–0.09 s, y con `rapido` ~0.14 s. Es la misma conclusión de arriba, ahora con un número.
- **Escalada de `maximo` (por defecto desde).**
  - Tiempo: frente a `equilibrado` en la misma ronda tarda 1.03× (mediana; 1.00–1.08). Antes de la escalada era
    1.04×, así que en esta muestra no se ve costo.
  - RAM: el pico con ORT sube de 744 a 1735 MB, porque el detector de la escalada (det_server) se abre en cuanto
    una página escala. Es el mismo +1 GB que en el peor caso de GT (2.07 → 3.22 GB), y se ataca aparte.
  - **Atacado:** la escalada detecta por franjas de 640 px con solape de 192, a la misma resolución;
    las activaciones (~0.5 KB por píxel de entrada) eran el +1 GB. Pareado A-B-B-A, 6 pares por motor:

    | `maximo` | RAM pico MB, región entera → franjas | CPU-s/pág, razón (IC95) | reloj, razón (IC95) |
    |---|---|---|---|
    | ORT | 1735 → **923** | 1.00 [0.93, 1.08] | 1.04 [0.94, 1.16] |
    | `rapido` | 2910 → **2139** | 1.03 [0.95, 1.11] | 1.04 [0.91, 1.21] |

    El reloj se midió con carga fuerte (1.5–2.8 s/pág entre rondas): no hay diferencia demostrable, y la CPU por
    página no cambia. CER GT de `maximo` 0.0444 → 0.0431 (`benchmark/fase0/RESULTADOS-escram-oct21.md`).
- **V3 en ORT con `rapido`, pareado A-B-B-A.** Dos copias del paquete que solo difieren en dónde corre V3,
  8 pares adyacentes:
  - tiempo ORT/OpenVINO 0.985× (mediana; IC95 0.87–1.02), sin costo;
  - RAM 2567 → 1803 MB.
  - El +6–18 % que se había visto con la máquina cargada no se reproduce.
- **`LEGERE_OV_LIBERAR=run` (libera las activaciones de OpenVINO tras cada inferencia), pareado A-B-B-A, 6 pares por
  celda.**
  - Tiempo: +5 % con `equilibrado` (IC95 +0.5 a +9 %) y +7 % con `maximo` (IC95 +3 a +11 %).
  - RAM: 1800 → 1417 MB y 2918 → 2451 MB.
  - Es un intercambio, no una ganancia: queda como opción para quien tenga poca memoria. `rapido` está para ser
    rápido.
- **`LEGERE_OV_PROPS=CPU_RUNTIME_CACHE_CAPACITY=8` (caché de formas de OpenVINO más chica), pareado igual, pero con
  la máquina cargada.**
  - Tiempo: +12 % con `equilibrado` (IC95 0.99–1.31) y +16 % con `maximo` (IC95 1.07–1.23).
  - RAM: −260 MB y −230 MB.
  - Queda como opción, por la misma razón.

Datos de esta re-medición: `benchmark/comparativa/resultados/tiempos_quieto_oct21.json` (las 5 rondas, el pareado
de liberar y el de V3).

#### 10.1.1 Estable: 20 páginas, 8 núcleos físicos

| celda | s/pág | CPU-s/pág | pared total s | RAM pico MB | pág/min |
|---|---|---|---|---|---|
| Legere equilibrado (ORT) | 1.51 | 5.86 | 34.8 | 462 | 38.9 |
| Legere equilibrado + det_v6_tiny (ORT) | 1.34 | 5.15 | 32.4 | 454 | 42.3 |
| Legere equilibrado + `rapido` | 0.70 | 2.54 | 17.5 | 1520 | 84.7 |
| Legere equilibrado + det_v6_tiny + `rapido` | 0.67 | 2.41 | 17.2 | 1563 | 86.3 |
| Paddle v5-mobile (ORT) | 0.80 | 6.05 | 20.8 | 1495 | 68.0 |
| Legere maximo (ORT) | 2.41 | 11.94 | 54.9 | 1665 | 24.1 |
| Legere maximo + det_v6_tiny (ORT) | 1.40 | 5.21 | 32.3 | 497 | 42.1 |
| Legere maximo + `rapido` | 1.77 | 9.34 | 41.3 | 2259 | 32.6 |
| Legere maximo + det_v6_tiny + `rapido` | 0.66 | 2.56 | 17.0 | 1551 | 88.4 |
| Paddle v5-server-1600 (ORT) | 1.56 | 12.16 | 38.7 | 3528 | 34.4 |

"s/pág" es la mediana por página de la corrida; "pared total" incluye imports, carga de modelos y calentamiento.
El CPU-s/pág es alto en todos porque los hilos de ONNX Runtime esperan activos; sirve para comparar, no como
tiempo de trabajo útil. Pares de modelos equivalentes: equilibrado/v5-mobile y maximo/v5-server. Con el
reconocedor acelerado Legere pasó de 2.56 a 1.51 s/pág (`equilibrado`, ORT) y de 4.65 a 2.41 (`maximo`), pero
la corrida anterior estaba más cargada, así que la mejora exacta no se puede separar del ruido; lo comparable es
lo medido dentro de esta tabla. `maximo` + `det_v6_tiny` queda a la par de `equilibrado` + `det_v6_tiny` en
tiempo y RAM: lo caro de `maximo` es el detector grande.

#### 10.1.2 Arranque en frío (una página, sin calentar; pared desde el lanzamiento hasta la primera página lista; 3 rondas)

| celda | pared s | RAM pico MB |
|---|---|---|
| Legere equilibrado (ORT) | 3.97 | 330 |
| Legere equilibrado + det_v6_tiny (ORT) | 3.96 | 261 |
| Legere equilibrado + `rapido` | 3.23 | 702 |
| Legere equilibrado + det_v6_tiny + `rapido` | 3.31 | 752 |
| Paddle v5-mobile (ORT) | 4.12 | 981 |
| Legere maximo (ORT) | 5.17 | 1286 |
| Legere maximo + det_v6_tiny (ORT) | 4.00 | 247 |
| Legere maximo + `rapido` | 4.42 | 1339 |
| Legere maximo + det_v6_tiny + `rapido` | 3.22 | 737 |
| Paddle v5-server-1600 (ORT) | 5.06 | 2234 |

#### 10.1.3 Throughput con N procesos (8 núcleos físicos compartidos; hilos = 8/N por proceso; 6 págs por proceso; mediana de 2 rondas)

| celda | N=1 | N=2 | N=4 | RAM pico suma con N=4 (MB) |
|---|---|---|---|---|
| Legere equilibrado (ORT) | 35.6 | 42.7 | 41.9 | 1864 |
| Legere equilibrado + det_v6_tiny (ORT) | 32.2 | 46.0 | 48.6 | 1586 |
| Legere equilibrado + `rapido` | 84.3 | 119.0 | 155.3* | 3840 |
| Legere equilibrado + det_v6_tiny + `rapido` | 87.1 | 120.5 | 156.0* | 4050 |
| Paddle v5-mobile (ORT) | 44.0 | 52.7 | 50.6* | 4622 |

Unidades: páginas por minuto. Con N procesos la RAM se suma (cada proceso carga sus modelos). **\*** Las celdas con
N=4 de `rapido` y de Paddle v5-mobile quedaron INCOMPLETAS: la suma de memoria comprometida de los 4 procesos
(~9 GB) chocó con el tope agregado de 8 GB de `con_tope.py`; faltaron 1-7 de las 24 páginas y un proceso salió
con código distinto de 0 en 2 de las 6 corridas afectadas. Son cifras indicativas (no medibles limpiamente
bajo el tope), no definitivas; el orden `rapido` >> ORT y la distancia con Paddle no dependen de ellas (N=2 está
completo). No se repitió sin tope: el tope de memoria de las corridas lo impide. `maximo` y Paddle server no se midieron
en este modo (no se pidió).

**Lectura.** Con ONNX Runtime ambos, Paddle v5-mobile rinde más que Legere con N=2 (52.7 frente a 42.7-46.0
pág/min); con `rapido`, Legere rinde 2.3 veces más que Paddle con N=2 (119-121 frente a 52.7).

#### 10.1.4 Tamaños

| concepto | Legere | Paddle |
|---|---|---|
| Instalado con pip (todas las dependencias; venv limpio, Python 3.12, Windows, 7-dic-2026) | 331 MB (`pip install legereocr` 0.3.2); 583 MB con `[rapido]` (OpenVINO pesa 252 MB instalado) | 891 MB (`paddleocr` 3.7.0 + `paddlepaddle` 3.3.1: `paddle` 393 MB, OpenCV contrib 122, pandas 76, modelscope 62, ...) |
| Modelos que baja el primer uso de 0.3.2 (camino por defecto; antes de 0.3.2, a mano) | 245 MB (det v6 tiny 1.7 + rec latín 7.5 + orientaciones 7.5 + UVDoc 30.2 + PP-DocLayoutV3 124.5 + rec v6 medium 73.0) | — |
| Modelos en disco, equivalente a v5 mobile | 19.6 MB (det mobile 4.6 + rec latín 7.5 + orientación línea 1.0 + orientación doc 6.5) | 27 MB (det 5 + rec 8 + orientación línea 7 + orientación doc 7) |
| Modelos, equivalente a v5 server | 99 MB | 107 MB |
| Modelos v6 | 59 MB det v6 (opcional) | 148 MB (det 60 + rec 74 + orientaciones 14) |

#### 10.1.5 Caminos rápidos oficiales de Paddle que se probaron

| camino | resultado |
|---|---|
| `engine="onnxruntime"` (PaddleOCR 3.7; modelos `*_onnx` oficiales, descarga automática) | **Funciona y es el más rápido**; es la base de los brazos de arriba. |
| oneDNN en Linux (Linux sobre WSL, `paddlepaddle 3.2.2`; en 3.3.1 falla con `ConvertPirAttribute2RuntimeAttribute`) | Funciona con 3.2.2. En una página (8 vCPU del VM, lado 1600): v5 mobile 1.3-1.7 s, v6 5.4-5.9 s, frente a ~1.4 y ~2.9 s de ONNX Runtime en Windows. No supera a ONNX Runtime. Una sola página: indicativo. |
| `enable_hpi=True` (ultra-infer 1.2.0, backend OpenVINO, solo Linux) | **No funciona** en PaddleOCR 3.7.0 + ultra-infer 1.2.0: el reconocedor (v6 y v5 latín) no compila en OpenVINO (error de traducción ONNX en nodos Reshape). |
| Motor nativo en Windows, oneDNN | No disponible (bug de `paddlepaddle 3.3.1`); motor nativo sin oneDNN: 56 s/pág. |

#### 10.1.6 Cierre: árbol integrado, 29-oct-2026

Tres rondas intercaladas, 20 páginas por ronda, los mismos 8 núcleos (`0x5555`), ORT 1.31.0 en ambos lados y tope de
8 GB. OpenVINO 2026.4.1 en las celdas `rapido`; Paddle `paddlepaddle 3.3.1`, `paddleocr 3.7.0`, `paddlex 3.7.2`.
RAM = máximo del working set entre las tres rondas. Las tablas anteriores conservan sus corridas históricas.

| Celda | s/página, mediana | Rango | CPU-s/página | RAM máx. |
|---|---:|---:|---:|---:|
| Legere equilibrado ORT | **0.844** | 0.831–0.868 | 3.008 | **538.2 MB** |
| Legere máximo ORT | 0.851 | 0.834–0.859 | 3.508 | 935.3 MB |
| Legere equilibrado OpenVINO | 0.695 | 0.687–0.700 | 2.789 | 1664.7 MB |
| Legere máximo OpenVINO | **0.658** | 0.642–0.668 | 3.031 | 2190.2 MB |
| Paddle v5-mobile ORT | 0.880 | 0.877–0.902 | 6.711 | 1496.1 MB |
| Paddle v5-server ORT | 1.736 | 1.726–1.758 | 13.258 | 3530.4 MB |

En esta corrida Legere ORT fue ligeramente más rápido que Paddle mobile; no se extrapola a otro hardware ni a las
funciones pendientes de §10.2. El histórico «Paddle 0.80 frente a Legere 1.34» pertenece a §10.1.1 y no es la cifra
vigente. Evidencia: los archivos `velocidad_r1.json`, `velocidad_r2.json`, `velocidad_r3.json` y sus logs, en la carpeta de evidencia de la compuerta final.

**`rec_conc=2` con OpenVINO:** reloj 0.979×, IC95 [0.954, 1.017]; CPU 1.028× [1.005, 1.059]; 60/60 salidas idénticas.
No hay mejora de reloj significativa ni motivo para cambiar el defecto (`reccon_ov.json` y `.log` en la misma carpeta).

### 10.2 Perfil, funciones, tipos de página, latencia y costo (29–30 oct)

Mediciones nuevas sin otra carga de benchmark. Evidencia consolidada y datos crudos: no se publican (solo los agregados de este documento). Son una sola máquina y muestras pequeñas: no se extrapolan a otro hardware.

1. **Perfil por etapa.** E0 de Legere equilibrado ORT, 20 páginas: rec ONNX 306.8 ms, det ONNX 158.9 ms, preprocesado
   129 ms e ingesta 51 ms por página. El `?>ort_run` de 281.3 ms pertenece al contexto de instrumentación y no se presenta
   como etapa del producto. Paddle mobile, perfil repetido sin carga: 2049.4 ms totales instrumentados, 754.7 ms de rec y
   1050.0 ms de det/cls; no comparar este total con las celdas estables porque el arnés y el detector difieren.
2. **Funciones sobre las mismas páginas.** Tres repeticiones, OCR completo incluido; PDF escaneado / tabla densa, segundos:
   OCR plano 0.5488/0.3546; estructura 0.7163/0.5303; Markdown 0.7314/0.5245; Word 2.7684/1.6902; Excel 1.6418/0.7669;
   PDF buscable 0.5485/0.3692. PP-StructureV3 no se repitió aquí: al entorno Paddle le faltan dependencias opcionales;
   su dato histórico no se mezcla con estas celdas. Arnés: `benchmark/comparativa/medir_funciones.py`.
3. **Tipo de página**, mediana de tres: limpio denso 0.8722 s; degradación media 0.8529; fuerte 1.1034; foto sintética
   con sombra 1.5004; PDF nativo 0.0086; tabla densa 0.3440; PDF escaneado 0.5583.
4. **Escalado por CPUs lógicas**, una ronda de 20 páginas por celda, un worker e hilos = CPUs: 1 → 1.466 s/pág y 1.469
   CPU-s/pág; 2 → 1.388/2.391; 4 → 0.942/2.477; 8 → 0.811/3.094; 16 → 0.828/5.086. En esta muestra 16 no mejora a 8.
   E1 de workers/intra: `1x8s` 0.949 s, `1x8` 0.950, `2x4` 0.748 y `4x2` 0.702, dos rondas ABBA; pico 1.72 GB.
5. **Latencia y costo.** p50/p90/p99 de Legere equilibrado ORT 0.868/1.431/2.302 s, 1.062 CPU-h/1000; OpenVINO
   0.695/1.068/1.928 y 0.929; Paddle mobile 0.902/1.507/2.177 y 2.149; Paddle server 1.726/2.419/3.575 y 4.162.
   Hay 20 latencias crudas por configuración aunque el costo agrega tres rondas: p99 es exploratorio.
6. **Pareto.** CER/s por página: Legere equilibrado ORT 0.04733/0.844; OpenVINO 0.04733/0.695; Paddle mobile
   0.15376/0.880; Paddle server 0.11776/1.736. CER y tiempo provienen de corridas distintas con la misma configuración.
   CSV: `pareto.csv` de la corrida de rendimiento.
7. **Script único:** `benchmark/comparativa/informe_rendimiento.py` (`medir` e `informe`) genera latencias, CPU-h/1000,
   RAM y Pareto; no exige OpenVINO, VNNI ni GPU. Los intérpretes se pasan por opción y Paddle es opcional.

## 11. Limitaciones del núcleo y de la medición

1. El GT fase 0 descartó las páginas nativas en que Legere sobre la imagen limpia daba CER > 0.15 (GT sucio
   presunto): puede favorecerlo en CER absoluto. Las sintéticas nunca se descartaron. XFUND es la lectura limpia.
2. Paddle se midió con orientación ON y UVDoc apagado; los defaults completos (UVDoc ON) cuestan ~100 s/pág.
3. Las corridas históricas usaron ONNX Runtime 1.26.0 en Legere y 1.31.0 en Paddle (sus propios venvs). La medición final
   de §10.1.6 sí igualó ambos lados en 1.31.0; las cifras antiguas conservan aquella limitación.
4. Los brazos Paddle `-1600` son un ajuste razonable mío, no el defecto de PaddleOCR; ambos se muestran. No se
   buscó un ajuste más fino de Paddle (umbrales del detector).
5. Los s/img de las corridas de calidad (172 imágenes, horas y carga distintas) NO son comparables entre
   motores y no se usan; solo cuentan los A/B de la sección 10.1.
6. Las corridas de calidad de los brazos de defecto se hicieron antes de existir el tope de 8 GB; los picos que
   superaron ese tope (server 17.0 GB, v6 10.4 GB, mobile 4.7 GB) son medidas de aquellas corridas. Desde entonces
   toda corrida va con tope duro.
7. Equipo compartido con otras cargas: otras cargas ajenas contaminan los tiempos (por eso la mediana de rondas
   intercaladas); medido una sola vez en esta máquina.
8. Legere una corrida por perfil (determinista). Throughput: 6 páginas por proceso, 2 rondas; las ventanas de
   procesos no empiezan exactamente a la vez.
9. XFUND: solo 30 documentos por idioma (los primeros del split `val`); métricas libres de orden, no comparables
   en valor absoluto con el CER del GT fase 0.
10. El Paddle nativo con oneDNN no se pudo medir en Windows (bug) y en WSL se probó con una sola página.

## 12. Reproducir (núcleo y recursos)

Los datos públicos y los corpus no están en el repo. Las rutas que dependen de su entorno van entre corchetes.

```
# Entornos: .venv (Legere, ORT) ; [<venv-ov>] (Legere + openvino) ;
#           [<venv-paddle>] (paddlepaddle==3.3.1 paddleocr==3.7.0 onnxruntime paddle2onnx psutil)
# Copia congelada de Legere: una copia aparte del repositorio en la versión que se quiera medir
#                             (LEGERE_MODELOS_DIR=...\modelos)

# Calidad GT fase 0 (172)
correr_legere.py --perfil equilibrado|maximo --configs legere-nivel2 --sin-repeticiones --salida X.json --jsonl X.jsonl
PP_ENGINE=onnxruntime [PP_DET_LADO=1600:max PP_SUFIJO=_ort1600] python benchmark/fase0/correr_paddle.py --config mejor|servidor|v6sinuv
comparar_vs_paddle.py --legere equilibrado=a.json maximo=b.json --paddle mejor=...jsonl servidor=...jsonl v6=...jsonl --salida s.json
# 13 casos
PYTHONPATH=<copia-del-repo> python benchmark/validacion/<casos>/probar.py --perfil equilibrado|maximo --modelos modelos   # no publicado
PP_ENGINE=onnxruntime python benchmark/fase0/correr_paddle_casos.py --config mejor|servidor|v6sinuv

# Recursos (siempre con tope: medir_proceso.py impone 8 GB; la corrida del 18-oct, además, dentro de benchmark\con_tope.py --gb 8)
# LEGERE_PAQUETE=<tmp>\wt_tiempos (copia aparte del repositorio); celdas -tiny: --solo legere-equilibrado-tiny ...
python benchmark/comparativa/correr_recursos.py --modo estable|frio|rendimiento --rondas 3 --paddle-lado 1600:max --salida X.json
python benchmark/comparativa/resumen_recursos.py DIR      # tablas de la sección 10.1
python benchmark/comparativa/tamano_instalado.py [dist ...]   # sección 10.1.4

# XFUND (ver A.1.6 para descarga, sha256)
python -I benchmark/publico/preparar_xfund.py DIR_JSON DIR_IMGS trabajo.json --n 30
python benchmark/publico/correr_legere_trabajo.py trabajo.json out.jsonl --perfil equilibrado|maximo --motor ort
PP_TRABAJO=trabajo.json ... python benchmark/fase0/correr_paddle.py --config mejor|servidor|v6sinuv
python benchmark/publico/puntuar_xfund.py trabajo.json nombre=a.jsonl ... --salida s.json
```

Cifras agregadas de esta comparativa: `benchmark/comparativa/resultados/` (`comparacion172.json`,
`xfund_puntuacion*.json`, `rec_*.json` de la corrida anterior; `tiempos_estable.json`, `tiempos_frio.json`, `tiempos_rendimiento.json` de la corrida del 18-oct). Los textos reconocidos no se
versionan.

## 13. Datos públicos y licencias

Verificado el 19-oct-2026 contra la página oficial de cada banco. Es un resumen técnico, no asesoría legal. «Cifras» son
métricas agregadas (CER, F1, TEDS): ningún banco ajeno se redistribuye en este repositorio.

| Banco | Licencia y fuente | ¿Cifras? | ¿Redistribuir datos o derivados? | Restricción comercial |
|---|---|---|---|---|
| OmniDocBench | Sin licencia SPDX en la tarjeta; declaración de copyright: «The dataset is for research purposes only and not for commercial use»; el código es Apache-2.0. [GitHub](https://github.com/opendatalab/OmniDocBench), [Hugging Face](https://huggingface.co/datasets/opendatalab/OmniDocBench) | Sí (la licencia no las regula) | No: «Content that is not allowed for distribution has been removed»; nada se copia | Sí: solo investigación |
| CORD | CC BY 4.0. [GitHub](https://github.com/clovaai/cord) | Sí | Sí, con atribución; el autor retiró algunas etiquetas por razones legales de Indonesia | No |
| XFUND | CC BY-NC-SA 4.0. [GitHub](https://github.com/doc-analysis/XFUND) | Sí | Solo bajo la misma licencia (SA) y sin uso comercial; aquí no se redistribuye | Sí: no comercial |
| FinTabNet | CDLA-Permissive-1.0 en el origen ([IBM](https://developer.ibm.com/exchanges/data/all/fintabnet)). La copia OTSL de IBM Research ([Hugging Face](https://huggingface.co/datasets/ds4sd/FinTabNet_OTSL)) solo dice «license: other» | Sí | La CDLA permite compartir y modificar conservando el texto de la licencia y la atribución. De la copia OTSL, no verificable: usar el origen | La CDLA no la restringe |
| PubTabNet | Anotaciones: CDLA-Permissive-1.0; IBM «does not own the copyright of the images», que se rigen por los términos del subconjunto de acceso abierto de PubMed Central (colección de uso comercial). [GitHub](https://github.com/ibm-aur-nlp/PubTabNet); copia OTSL ([Hugging Face](https://huggingface.co/datasets/ds4sd/PubTabNet_OTSL)): «other» | Sí | Anotaciones sí (CDLA); imágenes según PMC; copia OTSL no verificable | La CDLA no la restringe; la colección de PMC es de uso comercial |
| SmartDoc-QA (el que se usa) | CC BY 4.0, citar a Nayef y otros, CBDAR 2015. [Zenodo](https://zenodo.org/records/5293201). El SmartDoc 2015 Challenge 1 (no se usa) también es CC BY 4.0: [Zenodo](https://doi.org/10.5281/zenodo.1230217) | Sí | Sí, con atribución | No |
| DocLayNet-v1.2 | CDLA-Permissive-1.0. [Hugging Face](https://huggingface.co/datasets/docling-project/DocLayNet-v1.2); la tarjeta no da términos aparte para las imágenes de página | Sí | La CDLA lo permite; términos de las imágenes de origen no declarados | No |
| TabRecSet | CC BY-SA 4.0 (README del repositorio, no CC BY). [GitHub](https://github.com/MaxKinny/TabRecSet), DOI [figshare](https://doi.org/10.6084/m9.figshare.20647788); el artículo es CC BY 4.0 ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9950383/)) | Sí | Con atribución y la misma licencia | No |
| UniMER-Test | Apache-2.0 según la tarjeta; agrega CROHME, HME100K y pix2tex sin declarar sus términos. [Hugging Face](https://huggingface.co/datasets/wanderkid/UniMER_Dataset) | Sí | No se redistribuye | No declarada para los orígenes |
| UVDoc (benchmark) | Código MIT; los datos no declaran licencia. [GitHub](https://github.com/tanguymagne/UVDoc) | Sí | No: sin licencia, se asume todos los derechos reservados | Sin declarar |
| UDHR (`unicode-org/udhr`) | El repositorio no declara licencia ([GitHub](https://github.com/unicode-org/udhr)); sus fuentes son traducciones de la ONU. No se pudo abrir la página del proyecto `efele.net/udhr` | Sí | Sin licencia verificada | Sin declarar |

Puntos de riesgo:

1. **OmniDocBench (solo investigación) y XFUND (no comercial, SA).** Publicar cifras no redistribuye datos, pero la medición es un
   uso de los datos: si Legere se distribuye con fines comerciales, conviene que el titular lo confirme. Ninguno se copia al repo.
2. **Copias OTSL de FinTabNet y PubTabNet** declaran «other»; el origen sí es permisivo. Para redistribuir, bajar del origen.
3. **UVDoc y UDHR** no declaran licencia de los datos.
4. **PubTabNet:** las imágenes no son de IBM.

**Verificación de lo versionado** (`git ls-files`, 705 archivos): no hay imágenes, anotaciones ni textos de ningún banco ajeno.
Solo hay (a) los cuatro PDF de `ejemplos/`, sintéticos y propios; (b) resultados con métricas agregadas o por identificador de
muestra (`benchmark/comparativa/resultados/xfund_puntuacion*.json`, `benchmark/fotos/resultados_ablacion/cord.json` y `smartdoc_qa.json`,
`benchmark/formulas/resultados/unimer_mfr15_*.json`, `benchmark/paddle_a_fondo/resultados/res_dln*.json` y `res_omni.json`), sin contenido de las muestras;
y (c) scripts de preparación y puntuación que no incluyen datos. **Hallazgo:** `benchmark/idiomas/textos.json` guarda extractos
de la Declaración Universal de Derechos Humanos (de 400 a 800 caracteres por idioma, ~84 KB) cuya licencia no está verificada
(ver UDHR arriba). No se borró; queda para decisión.
