# VLM por API frente a Legere + LLM de texto: calidad y costo REAL (22-oct-2026)

Corrida real contra las APIs (aprobada por el dueño), solo con bancos públicos: 230 páginas, 920 llamadas,
0 errores y **0.985 USD** gastados. El arnés está en `benchmark/comparativa/vlm_api/` (comando exacto en su `LEEME.md`)
y las cifras agregadas en `resultados/vlm_api_oct22.json`.

Configuración común: temperatura 0, sin modo thinking (MiMo facturó 0 tokens de razonamiento), el mismo prompt por
tarea salvo la modalidad. Imagen a ~150 DPI equivalentes. Legere `equilibrado`; el LLM recibe Markdown en T1 y
layout-texto en T2.

USD por millón de páginas con precios de lista (`costo_pagina.py`), sobre los tokens FACTURADOS. En las pilas con
Legere se suman 121 USD/M de CPU. El espacio de Qwen usado es Frankfurt; su precio puede diferir del de lista.

Las latencias se midieron con 4 hilos y la máquina con carga: son indicativas, no publicables.

## Pilas

| clave | pila |
|---|---|
| a | Legere solo (CPU) |
| b | Legere → qwen3.7-plus (texto) |
| c | Legere → mimo-v2.6-pro (texto) |
| d | qwen3-vl-plus leyendo la imagen |
| e | qwen3.7-plus leyendo la imagen |

## Resultados

| banco (n) | métrica | a | b | c | d | e |
|---|---|---|---|---|---|---|
| OmniDocBench limpio (50) | CER medio / mediana ↓ | 0.230 / 0.078 | 0.202 / 0.075 | 0.226 / 0.072 | 0.143 / 0.049 | **0.138** / 0.054 |
| idem | F1 de palabras sin orden ↑ | 0.917 | — | 0.900 | 0.930 | **0.938** |
| XFUND degradado `fuerte` (30) | CER medio ↓ | **0.127** | 0.212 | 0.208 | 0.163 | 0.158 |
| CORD recibos (100) | F1 de campos laxo ↑ | — | 0.704 | 0.723 | 0.802 | **0.918** |
| XFUND pares clave→valor (50) | F1 ↑ | — | 0.553 | **0.565** | 0.466 | 0.524 |
| invento, T2 CORD | valores que no están ni en la verdad ni en el OCR | — | 0.7 % | **0.6 %** | 2.5 % | 1.1 % |
| invento, T2 XFUND | idem | — | 0.8 % | **0.5 %** | 5.2 % | 2.8 % |
| costo, CORD | USD por millón de páginas | — | 580 | **393** | 698 | 831 |
| costo, XFUND pares | idem | — | 1 095 | **713** | 1 300 | 1 589 |
| costo, OmniDocBench | idem | **121** | 2 163 | 1 451 | 1 865 | 2 422 |

Diferencias pareadas con IC95 (bootstrap); S = significativa:
- **OmniDocBench:** a − d +0.086 [−0.009, +0.228] ns; a − e +0.092 [+0.004, +0.231] S.
- **XFUND degradado:** a − d −0.035 [−0.078, −0.001] S; a − e −0.031 [−0.067, −0.004] S; a − c −0.081 [−0.134, −0.037] S.
- **CORD:** c − d −0.079 [−0.125, −0.036] S; c − e −0.195 [−0.240, −0.152] S.
- **XFUND pares:** c − d +0.099 [+0.051, +0.159] S; c − e +0.042 [+0.003, +0.087] S; b − d +0.086 [+0.036, +0.147] S.

## Veredicto por hipótesis

| hipótesis | resultado |
|---|---|
| H1: en limpio el VLM transcribe ≈ Legere; en degradado gana Legere | **Confirmada, con matiz.** Degradado: Legere gana con significancia a los dos VLM. Limpio: el CER del VLM es menor (0.14 vs 0.23; S solo contra e), pero sin orden la diferencia es chica (F1 de palabras 0.917 vs 0.930/0.938). La brecha en limpio es sobre todo orden de lectura y formato, no lectura. |
| H2: en CORD el VLM ≥ Legere+LLM; en XFUND al revés | **Confirmada en los dos sentidos.** CORD: el VLM gana por mucho (0.918 con qwen3.7-plus leyendo la imagen). XFUND, formularios en es/de: Legere + LLM gana a los dos VLM. |
| H3: el VLM inventa más | **Confirmada en todos los bancos.** En XFUND pares, 5.2 % (qwen3-vl-plus) frente a 0.5 % (Legere + MiMo): diez veces más. |
| H4: los tokens de imagen facturados difieren de la estimación | **Refutada.** Coinciden con la fórmula: 2 156.3 facturados frente a 2 156 estimados en OmniDocBench, y 1 058.7 frente a 1 059 en CORD. |

## Hallazgos

1. **Pasar el texto por el LLM para "transcribir" empeora la lectura:** en XFUND degradado, de 0.127 a 0.21 de CER.
   El LLM reorganiza y reescribe. Para transcribir, Legere solo es la pila buena y la más barata (121 USD/M).
2. **El VLM gana en recibos fotografiados (CORD).** Descomposición: el 83 % de los valores de la verdad aparecen
   literales en el OCR de Legere (89 % sin puntuación); 17 de 100 recibos quedan bajo el 70 %. Hay dos fuentes de
   pérdida:
   - ~11–17 puntos de lectura en fotos de recibo: letra chica, puntuación «,» por «.», palabras pegadas;
   - ~12 puntos que el LLM pierde al asociar cantidades y precios con su ítem desde el layout-texto.

   Es la palanca abierta más clara de Legere frente a un VLM.
3. **En formularios no ingleses (XFUND es/de), Legere + LLM gana en calidad y en costo, e inventa mucho menos.**
   Legere + MiMo cuesta 713 USD/M frente a 1 300 de qwen3-vl-plus.
4. **qwen3.7-plus lee imágenes** (no estaba confirmado) y es el mejor VLM aquí, pero el más caro.
5. **Costo real:** en extracción, Legere + MiMo es el más barato en los dos bancos (393 y 713 USD/M), entre 1.8 y 2.2
   veces menos que los VLM. Legere + Qwen 3.7 Plus queda entre 1.2 y 1.5 veces menos.

## Límites

- Bancos chicos (30 a 100 páginas) y un solo prompt por tarea; no se afinó el prompt de ninguna pila.
- OmniDocBench: 50 páginas en inglés sin tablas ni fórmulas; algunas tienen verdad incompleta (por eso la mediana).
- CORD es indonesio; XFUND pares usa la verdad de enlaces de XFUND con F1 al 80 % de similitud.
- Precios de lista de Singapur y MiMo overseas del 22-oct; el espacio de Frankfurt puede facturar distinto.
