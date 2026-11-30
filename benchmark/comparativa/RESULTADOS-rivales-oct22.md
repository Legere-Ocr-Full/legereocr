# Legere frente a los demás motores de OCR: RapidOCR, Docling, Tesseract y Surya (22-oct-2026)

**Alcance:** mediciones de calidad de los cuatro motores en el GT fase 0 (172 imágenes) y en XFUND (150 documentos).
Surya, solo sobre muestra declarada (25 imágenes GT, 15 documentos XFUND) y con el lado de la imagen acotado (ver §5).
**No medido:** cell-F1 de tablas (§7), el OCR con VLM chico (opcional, no se intentó), el Surya v2 (§5), y la velocidad
con la máquina quieta (las celdas están listas en `correr_recursos.py`, §8).

Todo con el MISMO método y los MISMOS bancos de la comparativa con Paddle (`docs/COMPARATIVA-PADDLEOCR.md` §2 y A.1):
CER micro con orden del GT fase 0, XFUND libre de orden, bootstrap pareado por documento (1000 remuestras, semilla 42),
delta = rival − Legere (positivo = peor el rival), «S» si el IC95 no contiene 0. Legere es `equilibrado` con los defaults
vigentes (`det_v6_tiny`), esta versión, ONNX Runtime 1.31.0; esta corrida reproduce la cifra publicada
(CER 0.0477; XFUND F1 laxo 0.9220 y CER libre 0.0673, antes 0.9221 y 0.0672).

## 1. Resultado en una tabla

CER del GT (menor es mejor), F1 laxo y CER libre de XFUND. «mejor» = su mejor configuración razonable (§4 y §6).

| Motor (configuración) | CER GT 172 | Δ vs Legere (IC95) | XFUND F1 laxo | XFUND CER libre | Licencia (código / modelos) | s/pág indicativo, con carga |
|---|---|---|---|---|---|---|
| **Legere equilibrado** | **0.0477** | — | **0.9220** | **0.0673** | por definir / PP-OCR Apache-2.0 | 5.1 (mediana 4.2) |
| RapidOCR 3.10.0, defecto (PP-OCRv6 small) | 0.1390 | +0.0914 [+0.0757, +0.1076] S | 0.9047 | 0.1043 | Apache-2.0 / Apache-2.0 | 10.6 |
| RapidOCR, PP-OCRv6 medium (límites por defecto) | 0.1628 | +0.1151 [+0.0976, +0.1332] S | 0.9193 | 0.0886 | idem | 5.6 |
| RapidOCR, PP-OCRv5 server det + rec latino | 0.1537 | +0.1060 [+0.0927, +0.1206] S | 0.9179 | 0.0946 | idem | 4.3 |
| RapidOCR, PP-OCRv5 mobile + rec latino | 0.1809 | +0.1333 [+0.1132, +0.1532] S | 0.9026 | 0.1206 | idem | 4.5 |
| RapidOCR, v6 medium con detector a 1600 px | 0.1794 | +0.1317 [+0.1117, +0.1521] S | 0.9075 | 0.1074 | idem | 15.8 |
| Docling 2.142.0, defecto + OCR de página completa forzado | 0.3718 | +0.3241 [+0.2460, +0.4110] S | 0.8733 | 0.2388 | MIT / ver §6 | 8.8 |
| Docling, mejor (cada celda de tabla una vez) | 0.2584 | +0.2107 [+0.1740, +0.2505] S | 0.8872 | 0.1445 | idem | 6.8 |
| Tesseract 5.3.4, spa+eng, `tessdata_fast` (apt) | 0.1750 | +0.1274 [+0.0934, +0.1640] S | 0.8444 | 0.1375 | Apache-2.0 / Apache-2.0 | 4.0 (WSL, 1 hilo: no comparable) |
| Tesseract, `tessdata_best`, mejor | 0.1727 | +0.1251 [+0.0915, +0.1618] S | 0.8451 | 0.1304 | idem | 5.0 (idem) |
| Surya 0.17.1, CPU, lado ≤ 2000 px, **muestra** | 0.0719 (n=25; Legere en esa muestra 0.0311) | +0.0408 [+0.0182, +0.0686] S | 0.9428 (n=15; Legere en esa muestra 0.9095) | 0.0870 (Legere 0.0634) | **GPL-3.0** / pesos Open Rail-M con restricción comercial | 134 a 218 (CPU, ~7.5 GB) |

Para situar: en el mismo GT, Paddle (medición anterior, otra revisión del código y otro ORT, no repetido aquí) dio 0.1404 con v6 por
defecto y 0.1178 con v5-server a 1600 px. RapidOCR con sus defaults (0.1390) queda al nivel del Paddle v6 por defecto, y
ningún brazo de RapidOCR alcanza al mejor Paddle. En XFUND, Paddle v6-1600: F1 laxo 0.9190, CER libre 0.0880; RapidOCR
v6 medium da 0.9193 y 0.0886: son el mismo motor de lectura.

Los tiempos NO son una cifra: la máquina estuvo compartida con otros procesos y la CPU rondó el 100 % durante toda la
medición (medido al arrancar), y la corrida duró horas con carga variable. Sirven solo para ordenar de lejos (Surya es
dos órdenes de magnitud más lento). Tesseract corre en WSL, un hilo, y no es comparable. La medición buena va en §8.

## 2. GT fase 0 con orden (CER)

| motor | n | global | limpia | leve | media | fuerte | nativo | sintético | WER |
|---|---|---|---|---|---|---|---|---|---|
| **Legere equilibrado** | 172 | 0.0477 | 0.0261 | 0.0271 | 0.0264 | 0.1112 | 0.0534 | 0.0267 | 0.1047 |
| rapidocr-defecto | 172 | 0.1390 | 0.0812 | 0.0871 | 0.0996 | 0.2883 | 0.1502 | 0.0985 | 0.1982 |
| rapidocr-v6-medium | 172 | 0.1628 | 0.0873 | 0.0974 | 0.1274 | 0.3390 | 0.1653 | 0.1534 | 0.2144 |
| rapidocr-v5-server | 172 | 0.1537 | 0.0984 | 0.0984 | 0.1278 | 0.2902 | 0.1592 | 0.1336 | 0.2047 |
| rapidocr-v5-mobile | 172 | 0.1809 | 0.1105 | 0.1334 | 0.1439 | 0.3359 | 0.1901 | 0.1474 | 0.2314 |
| rapidocr-v6-medium-1600 | 172 | 0.1794 | 0.0970 | 0.1305 | 0.1448 | 0.3454 | 0.1837 | 0.1638 | 0.2336 |
| docling (defecto) | 172 | 0.3718 | 0.3461 | 0.3201 | 0.3489 | 0.4722 | 0.4371 | 0.1340 | 0.3956 |
| docling-mejor | 172 | 0.2584 | 0.2023 | 0.1966 | 0.2084 | 0.4263 | 0.2960 | 0.1215 | 0.3077 |
| tesseract (fast) | 172 | 0.1750 | 0.0894 | 0.0915 | 0.1531 | 0.3662 | 0.1921 | 0.1128 | 0.2610 |
| tesseract-best | 172 | 0.1727 | 0.0881 | 0.0908 | 0.1510 | 0.3610 | 0.1903 | 0.1089 | 0.2587 |
| surya, 25 imágenes | 25 | 0.0719 | 0.0787 | 0.0944 | 0.0356 | 0.0940 | 0.0921 | 0.0094 | 0.1190 |
| Legere en esas 25 | 25 | 0.0311 | 0.0182 | 0.0258 | 0.0272 | 0.0606 | 0.0408 | 0.0010 | 0.0952 |

Todos los deltas globales y los de «fuerte» son significativos a favor de Legere (cifras completas, con IC95 por estrato,
en `benchmark/comparativa/resultados/rivales_gt172.json`). La muestra de Surya es 1 de cada 7 imágenes del GT (cubre los
cuatro niveles).

**Libre de orden** (mismo GT, métrica de XFUND: separa leer de ordenar; por nivel = F1 laxo/CER libre):

| motor | F1 laxo | CER libre | fuerte | leve | limpia | media | ΔCER libre vs Legere (IC95) |
|---|---|---|---|---|---|---|---|
| **Legere equilibrado** | 0.9421 | 0.0621 | 0.881/0.112 | 0.965/0.044 | 0.964/0.044 | 0.957/0.048 | — |
| rapidocr-defecto | 0.8864 | 0.1499 | 0.795/0.277 | 0.919/0.102 | 0.913/0.115 | 0.911/0.106 | +0.0878 [+0.0709, +0.1065] S |
| rapidocr-v6-medium | 0.8883 | 0.1655 | 0.769/0.331 | 0.928/0.105 | 0.927/0.106 | 0.916/0.120 | +0.1034 [+0.0838, +0.1240] S |
| rapidocr-v5-server | 0.9067 | 0.1373 | 0.844/0.229 | 0.933/0.098 | 0.923/0.113 | 0.923/0.108 | +0.0752 [+0.0599, +0.0906] S |
| rapidocr-v5-mobile | 0.8799 | 0.1782 | 0.775/0.320 | 0.911/0.132 | 0.916/0.126 | 0.907/0.134 | +0.1161 [+0.0973, +0.1356] S |
| rapidocr-v6-medium-1600 | 0.8767 | 0.1865 | 0.764/0.343 | 0.910/0.135 | 0.922/0.119 | 0.899/0.149 | +0.1244 [+0.1023, +0.1464] S |
| docling (defecto) | 0.8535 | 0.3145 | 0.760/0.393 | 0.890/0.268 | 0.887/0.299 | 0.865/0.297 | +0.2524 [+0.2085, +0.2985] S |
| docling-mejor | 0.8647 | 0.1877 | 0.759/0.334 | 0.902/0.132 | 0.899/0.139 | 0.887/0.146 | +0.1256 [+0.1026, +0.1512] S |
| tesseract (fast) | 0.8676 | 0.1725 | 0.702/0.384 | 0.936/0.079 | 0.940/0.069 | 0.881/0.159 | +0.1104 [+0.0838, +0.1414] S |
| tesseract-best | 0.8717 | 0.1677 | 0.714/0.371 | 0.937/0.077 | 0.943/0.067 | 0.883/0.156 | +0.1056 [+0.0797, +0.1368] S |
| surya, 25 imágenes | 0.9455 | 0.0689 | 0.960/0.069 | 0.962/0.047 | 0.900/0.121 | 0.964/0.033 | +0.0053 [−0.0060, +0.0191] ns |
| Legere en esas 25 | 0.9408 | 0.0636 | 0.933/0.062 | 0.964/0.042 | 0.914/0.103 | 0.954/0.041 | — |

Lectura: quitar el orden NO cambia la conclusión (la brecha de CER libre es de la misma magnitud que la del CER con
orden), salvo en Docling, donde el orden y la exportación explican parte (§4). Con Surya, sin orden, el empate con
Legere sobre 25 imágenes no es distinguible (IC95 incluye 0).

## 3. XFUND (150 documentos, 45 954 palabras, el mismo `trabajo` que con Paddle)

Por idioma = F1 laxo / CER libre.

| motor | F1 estricto | F1 laxo | CER libre | de | es | fr | it | pt | ΔF1 laxo (IC95) | ΔCER libre (IC95) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Legere equilibrado** | 0.8956 | 0.9220 | 0.0673 | 0.945/0.034 | 0.953/0.042 | 0.884/0.107 | 0.896/0.092 | 0.933/0.061 | — | — |
| rapidocr-defecto | 0.8782 | 0.9047 | 0.1043 | 0.907/0.093 | 0.933/0.072 | 0.878/0.126 | 0.895/0.124 | 0.906/0.105 | −0.0173 [−0.0272, −0.0063] S | +0.0370 [+0.0260, +0.0484] S |
| rapidocr-v6-medium | 0.8977 | 0.9193 | 0.0886 | 0.933/0.067 | 0.946/0.057 | 0.897/0.106 | 0.901/0.117 | 0.921/0.089 | −0.0027 [−0.0107, +0.0057] ns | +0.0213 [+0.0121, +0.0306] S |
| rapidocr-v5-server | 0.8916 | 0.9179 | 0.0946 | 0.934/0.076 | 0.942/0.070 | 0.879/0.116 | 0.910/0.110 | 0.921/0.100 | −0.0041 [−0.0123, +0.0046] ns | +0.0273 [+0.0182, +0.0372] S |
| rapidocr-v5-mobile | 0.8755 | 0.9026 | 0.1206 | 0.915/0.105 | 0.925/0.090 | 0.865/0.145 | 0.893/0.142 | 0.910/0.119 | −0.0194 [−0.0290, −0.0086] S | +0.0533 [+0.0407, +0.0660] S |
| rapidocr-v6-medium-1600 | 0.8853 | 0.9075 | 0.1074 | 0.922/0.086 | 0.931/0.081 | 0.893/0.113 | 0.886/0.140 | 0.911/0.107 | −0.0145 [−0.0240, −0.0054] S | +0.0401 [+0.0290, +0.0514] S |
| docling (defecto) | 0.8079 | 0.8733 | 0.2388 | 0.866/0.261 | 0.908/0.196 | 0.867/0.223 | 0.884/0.204 | 0.835/0.318 | −0.0487 [−0.0722, −0.0291] S | +0.1715 [+0.1250, +0.2367] S |
| docling-mejor | 0.8607 | 0.8872 | 0.1445 | 0.895/0.120 | 0.914/0.110 | 0.868/0.173 | 0.894/0.144 | 0.860/0.179 | −0.0348 [−0.0512, −0.0214] S | +0.0772 [+0.0588, +0.1005] S |
| tesseract (fast) | 0.8059 | 0.8444 | 0.1375 | 0.842/0.082 | 0.907/0.104 | 0.757/0.276 | 0.878/0.121 | 0.807/0.136 | −0.0776 [−0.0913, −0.0637] S | +0.0702 [+0.0544, +0.0901] S |
| tesseract-best | 0.8072 | 0.8451 | 0.1304 | 0.848/0.075 | 0.909/0.099 | 0.750/0.270 | 0.878/0.113 | 0.809/0.127 | −0.0769 [−0.0910, −0.0631] S | +0.0631 [+0.0482, +0.0824] S |

Surya, 15 documentos (3 por idioma, 1 de cada 10 del mismo `trabajo`), comparado con Legere en esos mismos 15:

| motor | F1 estricto | F1 laxo | CER libre | de | es | fr | it | pt | ΔF1 laxo | ΔCER libre |
|---|---|---|---|---|---|---|---|---|---|---|
| Legere (15 docs) | 0.8823 | 0.9095 | 0.0634 | 0.961/0.021 | 0.977/0.033 | 0.858/0.127 | 0.915/0.058 | 0.856/0.093 | — | — |
| surya | 0.9016 | 0.9428 | 0.0870 | 0.964/0.016 | 0.961/0.129 | 0.917/0.184 | 0.958/0.065 | 0.916/0.102 | +0.0333 [−0.0006, +0.0591] ns | +0.0236 [+0.0007, +0.0689] S |

Con 15 documentos el F1 laxo a favor de Surya no es concluyente (el IC95 roza 0) y su CER libre es peor y significativo:
reconoce más palabras bien pero comete más errores de carácter y más inserciones.

## 4. Docling: diagnóstico (¿configuración o motor?)

El CER de 0.372 es sospechoso para páginas limpias (0.346), y se investigó antes de publicarlo:

1. **Motor de OCR que usó:** `OcrAutoOptions` resuelve a **RapidOCR con backend torch y PP-OCRv6 small** (los modelos
   quedaron en `RapidOcr/` dentro de los artefactos de Docling; sin ellos falla con «RapidOCR artifacts not found»). Es
   decir, el mismo reconocedor que el brazo `rapidocr-defecto`; la diferencia está en lo que Docling hace alrededor.
2. **`force_full_page_ocr`:** sí, activo. En imágenes no hay texto nativo, así que con o sin forzar sale lo mismo
   (probado: 6871 frente a 6859 caracteres en una página).
3. **Qué pierde o duplica:**
   - **Exportación por defecto (`export_to_text`)**: las tablas salen serializadas con las celdas combinadas repetidas.
     En las 3 páginas limpias de peor CER el texto exportado mide de 2.0 a 4.6 veces el del GT (p. ej. 6871 caracteres
     para un GT de 1495), con 0 a 2 textos duplicados fuera de tablas: el exceso es de las tablas (3-4 por página). Es
     un problema de exportación, no de lectura.
   - **Texto en regiones «picture»:** en esas páginas las imágenes ocupan 1 a 4 % del área; no explican la pérdida.
   - **Orden:** tras corregir la exportación, el largo del texto coincide con el del GT (relación mediana 0.94) y el CER
     sigue en 0.20 en limpias. El CER libre de orden en limpias baja de 0.299 (defecto) a 0.139 (mejor) y la diferencia
     con el CER con orden (0.202) es el orden de lectura por regiones de su layout.
4. **Mejor configuración razonable (`docling-mejor`):** el mismo pipeline, pero el texto sale de los elementos en orden de
   lectura y de cada tabla se toma el texto de cada celda UNA vez. Cifras: **defecto 0.3718, mejor 0.2584** (CER GT);
   XFUND CER libre 0.2388 y 0.1445. Sigue siendo el peor en las páginas nativas (0.296) y significativamente peor que
   Legere. Docling no es un motor de OCR de página: su valor es la estructura (layout, tablas, Markdown/JSON), que esta
   comparativa no mide aquí. Lo que sí mide: su OCR de página es peor que el de RapidOCR suelto con los mismos modelos
   (CER libre 0.188 frente a 0.150 en el GT), por el recorte por regiones del layout.

## 5. Surya: lo que se pudo correr

- **Surya 0.22.1 (la última) no se corrió.** Su OCR es ahora un VLM (`datalab-to/surya-ocr-2`, en GGUF) que arranca un
  servidor `llama-server` de llama.cpp; no se montó un VLM así en este máquina de pruebas. Dato de la comparativa:
  la versión vigente de Surya no es un OCR clásico de CPU.
- **Se midió Surya 0.17.1**, la última con detector y reconocedor propios en PyTorch (CPU). Requirió fijar `transformers
  4.57.1` (con la 5.x falla en `pad_token_id`) y añadir `requests` (dependencia no declarada).
- **No cabe en 8 GB con la página entera.** Con las imágenes a tamaño completo (2480×3508 en XFUND, hasta 9 MPx en el GT)
  murió dos veces en la detección con el tope de 8 GB (pico 7.70 y 7.63 GB, código 3221225477 = violación de acceso al
  agotar la memoria), también con `DETECTOR_BATCH_SIZE=1`. Se reintentó con las condiciones siguientes, que **cambian la
  condición de la medición y se declaran**: lado mayor acotado a **2000 px** (reducción LANCZOS antes del OCR),
  `DETECTOR_BATCH_SIZE=1`, `RECOGNITION_BATCH_SIZE=4`, sin layout ni tablas. Así corrió, con un pico de **7.53 GB**
  (casi en el tope). Es una medición en condición ventajosa para memoria y desventajosa para texto pequeño.
- **Muestra:** 25 imágenes GT (1 de cada 7) y 15 documentos XFUND (1 de cada 10); 134 s (mediana 129) por imagen GT y 218 s
  por documento XFUND, con carga de la máquina. Las 172+150 completas habrían tomado más de 18 horas.

## 6. Licencias

| Motor | Código | Modelos / pesos | Nota |
|---|---|---|---|
| Legere | por definir (publicación pendiente) | PP-OCR de PaddlePaddle, Apache-2.0; sha256 fijado | — |
| RapidOCR 3.10.0 | Apache-2.0 (metadatos del paquete) | los PP-OCR convertidos a ONNX (v4, v5, v6): Apache-2.0 de PaddlePaddle; se bajan de ModelScope con sha256 verificado | sin dependencia de Paddle; mismo ONNX Runtime 1.31.0 que Legere |
| Docling 2.142.0 | MIT | layout `docling-layout-heron`: Apache-2.0; `docling-models` (TableFormer) y `CodeFormulaV2`: CDLA-Permissive-2.0; `DocumentFigureClassifier`: MIT; OCR: RapidOCR/PP-OCRv6 (Apache-2.0) | las tarjetas de los modelos en Hugging Face declaran esas licencias |
| Tesseract 5.3.4 | Apache-2.0 | `tessdata_fast` (apt de Ubuntu, `spa` 2.3 MB) y `tessdata_best`: Apache-2.0 | corrió en una distro de WSL, nada instalado en `Program Files` |
| Surya 0.17.1 | **GPL-3.0-or-later** (metadatos de 0.17.1); la 0.22.1 declara Apache-2.0 | **modified AI Pubs Open Rail-M**: gratis para investigación, uso personal y startups bajo cierto ingreso (2 M USD en el README de 0.17.1, 5 M USD en el de 0.22.1); más allá exige licencia comercial de los pesos | restricción comercial en los pesos y, en 0.17.1, copyleft en el código. Es parte de la comparativa |

Es un resumen técnico leído de los metadatos y las tarjetas de modelo, no asesoría legal. Los bancos conservan sus propias
licencias (XFUND CC BY-NC-SA 4.0): no se redistribuyen y aquí solo hay cifras.

## 7. Dónde gana cada rival

- **RapidOCR:** en calidad de lectura no gana a Legere en ningún banco con significancia. Se acerca en XFUND: con los
  modelos PP-OCRv6 medium (F1 laxo 0.9193 frente a 0.9220, ns) y con v5 server (0.9179, ns); y supera a Legere por F1
  laxo en francés (v6 medium 0.897 frente a 0.884) e italiano (v5 server 0.910 frente a 0.896), sin significancia
  probada por idioma. Su ventaja real es otra: es una dependencia chica (ONNX Runtime + OpenCV, Apache-2.0 de punta a
  punta, sin Paddle), con un solo `pip install`, y entrega las cajas y textos sin más. Un hallazgo: sus modelos «más
  fuertes» NO mejoran el GT (v6 medium 0.1628 frente a 0.1390 de los small por defecto); el detector a 1600 px empeora aún
  (0.1794). No se investigó por qué.
- **Tesseract:** no gana en ningún banco. Lo más cerca: en el GT libre de orden en limpias y leves llega a 0.94 de F1 laxo
  (frente a 0.964), y en el CER del GT sintético a 0.1089 (Legere 0.0267). Gana en lo que no es calidad: un hilo, memoria
  mínima, Apache-2.0, ubicuo; flojea en francés (F1 laxo 0.75) y en fotos degradadas.
- **Docling:** no gana en OCR de página (§4). Su terreno es la estructura de documento, no medida aquí; las tablas
  (TableFormer) quedaron sin medir, §8.
- **Surya (0.17.1):** es el único rival con una posible ventaja de lectura: en la muestra de 15 documentos de XFUND saca
  F1 laxo 0.9428 frente a 0.9095, con IC95 que roza 0, y en las 25 imágenes GT empata libre de orden (+0.005, ns). Pierde
  con orden (+0.041 [+0.018, +0.069] S) y en CER libre de XFUND. Cuesta 130 a 220 s por página en CPU, casi 7.5 GB, y trae
  GPL + pesos con restricción comercial. Con una muestra tan chica sirve para decir «lee tan bien como Legere sobre este
  banco», no «lee mejor».

## 8. Lo que falta y lo que dejé listo

- **Tablas, cell-F1:** no medido. Solo Docling entrega estructura de tablas entre los rivales; el banco sintético de
  `benchmark/tablas/medir.py` necesita un adaptador de celdas por motor. La comparativa con Paddle tampoco midió cell-F1
  (usó TEDS en cuatro bancos públicos y OmniDocBench); queda pendiente para el equipo.
- **OCR con VLM chico (PaddleOCR-VL 0.9B):** no se intentó (Surya 0.22 ya mostró que ese camino no cabe sin llama.cpp
  ni GPU; no se corren VLM grandes en esta máquina).
- **Velocidad con la máquina quieta:** las celdas están en `benchmark/comparativa/correr_recursos.py`:
  `rapidocr-defecto`, `rapidocr-v6-medium`, `rapidocr-v6-medium-1600`, `rapidocr-v5-server`, `rapidocr-v5-mobile`,
  `docling`, `docling-mejor`, `surya`, `tesseract`. Variables: `COMPARATIVA_PY_RAPIDOCR`, `COMPARATIVA_PY_DOCLING`,
  `COMPARATIVA_PY_SURYA`, `COMPARATIVA_PY_TESSERACT`, `RIVALES_MODELOS`, `DOCLING_ARTIFACTS_PATH`, `TESSERACT_CMD`
  (y para Surya `RIVALES_LADO_MAX=2000 DETECTOR_BATCH_SIZE=1 RECOGNITION_BATCH_SIZE=4`). Los hilos de cómputo salen de
  `--hilos` vía `RIVALES_HILOS` (RapidOCR: `intra_op_num_threads`; Docling y Surya: `torch.set_num_threads`; Tesseract
  queda en 1 hilo por `OMP_THREAD_LIMIT=1` dentro de su comando y por correr en WSL no es comparable).
- Los modelos de RapidOCR vienen de ModelScope por su descargador (sha256 verificado por la librería); los de Docling de
  Hugging Face con `docling-tools models download`. Todo se bajó a la carpeta local de datos
  («found no threats»); los paquetes pip se descargaron primero a la carpeta local de datos, se escanearon y se instalaron sin red.

## 9. Techo publicado (cifras citadas de los README oficiales, leídas el 22-oct-2026; no reverificadas)

Ni RapidOCR, ni Docling, ni Tesseract, ni Surya figuran en las tablas oficiales de estos dos bancos. Lo publicado:

**OmniDocBench v1.6_full** (todos los idiomas; Overall con CDM; Text Edit ↓):

| Modelo | Overall | Text Edit | Fórmulas CDM | Tablas TEDS | Orden |
|---|---|---|---|---|---|
| TeleOCR (1.2B) | 96.91 | 0.0267 | 96.59 | 96.82 | 0.118 |
| PaddleOCR-VL-1.6 (0.9B) | 96.34 | 0.0326 | 97.53 | 94.76 | 0.128 |
| MinerU2.5-Pro (1.2B) | 95.75 | 0.036 | 97.45 | 93.42 | 0.120 |
| Gemini 3 Pro | 92.91 | 0.064 | 95.99 | 89.15 | 0.165 |
| **MinerU-Pipeline** (clásico) | 86.47 | 0.055 | 83.07 | 81.88 | 0.153 |
| Marker | 78.44 | 0.157 | 85.24 | 65.77 | 0.243 |

**olmOCR-bench** (Overall; ArXiv · tablas · escaneos viejos · multicolumna): Chandra OCR 0.1.0 83.1; olmOCR v0.4.0 82.4;
PaddleOCR-VL 80.0; Marker 1.10.1 76.1; DeepSeek-OCR 75.7; MinerU 2.5.4 75.2; Mistral OCR API 72.0.

Cifras propias de Legere en estos bancos: `benchmark/externos/LEEME.md` y la comparativa con Paddle (OmniDocBench
«prueba», 129 páginas en inglés: texto ED 0.060, orden 0.184 en Markdown). No son el leaderboard completo (la lectura
latina de Legere no cubre el chino, 46 % de OmniDocBench), así que no se ponen en la misma tabla.

## 10. Limitaciones

- **Un solo banco de páginas degradadas** (el GT) y uno limpio (XFUND). El GT descartó páginas nativas dudosas (A.1 de la
  comparativa con Paddle); XFUND no tiene ese sesgo.
- **Configuraciones:** cada motor se corrió con su defecto y con la mejor variante razonable que se encontró; no es un
  barrido exhaustivo (p. ej. Tesseract sin preprocesado ni `--psm` por tipo de página, Docling sin su pipeline VLM).
- RapidOCR toma el rec **multilingüe** v6 por defecto; las variantes v5 usan el rec latino. Paddle no se repitió en esta
  corrida.
- Los casos reales (casos13) NO se pasaron por ningún rival (regla del proyecto).
- Surya: muestra chica y lado acotado (§5).

## 11. Reproducir

Cada motor en su propio venv; paquetes bajados a la carpeta local de datos, escaneados e instalados con `--no-index`:
RapidOCR `rapidocr==3.10.0 onnxruntime==1.31.0`; Docling `docling==2.142.0` (+ `docling-tools models download`);
Surya `surya-ocr==0.17.1 transformers==4.57.1 requests`; Tesseract `apt install tesseract-ocr tesseract-ocr-spa
tesseract-ocr-eng` en WSL (o `tessdata_best` por `TESSDATA_PREFIX`).

```
# listas de trabajo (el corpus GT es gitignorado: LEGERE_REPO_PRINCIPAL apunta al repo que lo tiene)
python -I benchmark/comparativa/preparar_trabajo_gt.py trabajo_gt.json
python -I benchmark/comparativa/preparar_trabajo_gt.py trabajo_gt_palabras.json --palabras
python -I benchmark/publico/preparar_xfund.py DIR_JSON DIR_IMGS trabajo_xfund.json --n 30     # §A.1.6 de la comparativa
# un motor (siempre con tope): python -I benchmark/con_tope.py --gb 8 -- <python del venv> -I benchmark/comparativa/correr_rival.py \
#     MOTOR trabajo_X.json salida_X.jsonl [--paso N]
#   MOTOR = rapidocr-defecto | rapidocr-v6-medium | rapidocr-v6-medium-1600 | rapidocr-v5-mobile | rapidocr-v5-server |
#           docling | docling-mejor | tesseract | surya
# Legere: benchmark/publico/correr_legere_trabajo.py trabajo.json out.jsonl --perfil equilibrado --motor ort
python -I benchmark/comparativa/comparar_rivales.py --legere equilibrado=L_gt.jsonl --rival m=m_gt.jsonl ... --salida s_gt.json
python -I benchmark/publico/puntuar_xfund.py trabajo_xfund.json equilibrado=L_x.jsonl m=m_x.jsonl --base equilibrado --salida s_x.json
python -I benchmark/publico/puntuar_xfund.py trabajo_gt_palabras.json equilibrado=L_gt.jsonl m=m_gt.jsonl --base equilibrado
python -I benchmark/comparativa/tabla_rivales.py --gt s_gt.json --xfund s_x.json --gt-libre s_gt_libre.json
```

Resultados agregados (solo cifras): `benchmark/comparativa/resultados/rivales_gt172.json`, `rivales_xfund.json`,
`rivales_xfund_surya_muestra15.json`, `rivales_gt172_libre_orden.json`, `rivales_gt_libre_orden_surya_muestra25.json`.
Los textos reconocidos no se versionan.
