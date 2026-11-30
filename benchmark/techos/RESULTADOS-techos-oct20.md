# Techos del marcador de la comparativa (20-oct-2026)

Cubre 17 de 19 filas con techo medido o documentado. No medido: sellos curvos con techo medido en el MISMO banco
(solo hay el desglose por forma ya publicado) y el techo de texto de Word (CER del OCR sobre esas 24 páginas, sin
correr). Todo sale de re-puntuar resultados por ítem ya guardados; la única corrida nueva fue la fotometría (18 imágenes,
2 min). No se tocó la comparativa.

Tipos de techo: **O** = oráculo (lo mejor alcanzable eligiendo CON LA VERDAD, por ítem o por clase, entre configuraciones
ya corridas; cota optimista: sin un selector real no se alcanza); **R** = referencia (la misma página limpia, la forma
fácil del mismo objeto, la verdad de una etapa anterior); **S** = SOTA publicado; **T** = techo teórico de la métrica.

## Tabla fila por fila

| Función | Legere | Paddle | Techo | Tipo | Fuente / comando | Brecha Legere-techo (número y en llano) |
|---|---|---|---|---|---|---|
| GT 172, CER global | 0.0477 | 0.118 (mejor), 0.140 | **0.0418** (mejor de 6 configs de Legere por ítem); **0.0389** (Legere+Paddle) | O | `python benchmark/techos/oraculo_gt172.py REPO salida.json` (con el python del `.venv`, por `rapidfuzz`) -> `oraculo_gt172.json` | 0.006-0.009. Elegir bien la configuración página a página bajaría el error un 12-18 %; en 84 de 172 ítems otra config de Legere gana, en 58 algún Paddle. Alcanzable hoy: casi nada, no hay selector. |
| GT 172, página limpia | 0.0261 | 0.032-0.039 | 0.0190 (L+P por ítem); 0.0230 (solo Legere) | O | ídem | 0.007. Parte es ruido de la verdad. |
| GT 172, leve / media | 0.0271 / 0.0264 | 0.050 / 0.073 | 0.0209 / 0.0212 (L+P); 0.0235 / 0.0242 (Legere) | O | ídem | 0.006 / 0.005 |
| GT 172, fuerte | 0.1112 | 0.31-0.42 | oráculo 0.0947 (L+P), 0.0964 (Legere); **referencia 0.0260** (las mismas páginas limpias, medido aquí) | O y R | ídem | A la referencia: 0.085, el 77 % del error de `fuerte` es daño no revertido. Al oráculo: 0.015. Alcanzable con lo existente: `LEGERE_PLIEGUES=1` ya baja a 0.0794 (opt-in); quedan 0.053 sobre la limpia, sin método probado. |
| XFUND F1 laxo | 0.9221 | 0.919 (v6-1600) | 0.928 (Legere, por documento); 0.9434 (L+P) | O | `python -I benchmark/techos/oraculo_xfund.py REPO TRABAJO.json out.json` | 0.006-0.021. Cota baja: XFUND tiene palabras que ningún motor lee. Sin SOTA comparable: lo publicado de XFUND (LayoutXLM, arXiv 2104.08836, no abierto en esta sesión) mide entidades/relaciones, no lectura de palabras. |
| XFUND CER libre de orden | 0.0672 | 0.088 | 0.0589 (Legere); 0.0500 (L+P) | O | ídem | 0.008-0.017 (12-26 % del error). Alcanzable: nada sin selector. |
| 13 casos (pasa/falla) | 10/13 | 9/13 (v5 mobile) | **11/13** (L+P: c04d lo pasa Paddle); 13/13 teórico | O / T | tabla A.1.5 de la comparativa | 1 caso con lo existente (c04d: Legere falla, los tres Paddle pasan); c04b y c04e fallan en TODOS los motores y variantes (2 casos sin solución conocida). |
| Orientación de página, acierto | 24/24 por giro | 24/24 | 24/24 | T | A.2 | 0: alcanzado. |
| Orientación de página, CER | 0.030 / 0.029 / 0.028 / 0.033 (giros 0/90/180/270) | 0.058 / 0.057 / 0.063 / 0.050 | 0.030 (las mismas páginas sin girar) | R | A.2, `benchmark/orientacion/` | <= 0.003 (solo a 270 grados): girar ya casi no cuesta lectura. |
| Orientación de línea, recall | 1.000 | 0.271 | 1.0 | T | A.3 | 0: alcanzado. |
| Fotos UVDoc (CER) | 0.081 | 0.321 (0.131 contra la plana de Paddle) | 0 por construcción (la verdad es la lectura plana de Legere) | R | `benchmark/fotos/RESULTADOS-FOTOS.md` | No informativo: banco sintético con verdad = lectura de Legere, no sirve de techo absoluto. |
| Fotos SmartDoc-QA (n 30, ablación `maximo`) | `todo` 0.0713 micro / 0.1795 por imagen | 0.251 (tabla pública, otro perfil) | 0.0662 micro / 0.167 por imagen: mejor camino por foto de {nada, uvdoc, persp, persp+sombras, todo} | O | `benchmark/fotos/resultados_ablacion/smartdoc_qa.json` re-puntuado | 0.005 / 0.013: la mejor variante por foto casi coincide con `todo`; poco por ganar. |
| Fotos CORD (n 100, ablación `maximo`) | `todo` 0.2052 micro / 0.214 | 0.229 (tabla pública, 30 tickets) | 0.155 micro / 0.163 por imagen (mejor camino por foto) | O | `resultados_ablacion/cord.json` | 0.05 micro: el 24 % del error se evitaría eligiendo bien el camino por foto, pero ninguna señal lo predice (solidez: r 0.04, `RESULTADOS-ABLACION.md` (no publicado)). No alcanzable sin señal nueva. |
| Fotos fase0 fuerte (n 43) | 0.1289 (`todo`) | 0.31-0.42 | 0.1286 (mejor camino por página) | O | `resultados_ablacion/fase0_fuerte.json` | 0.0003: los caminos de foto están agotados; el techo está en otra parte (pliegues). |
| Fotometría extrema (132 sint.) | 0.0063 | 0.0251 | **0.0002**: las 6 páginas sin daño (0.0002) y su render c30 con la misma cadena de desenfoque + JPEG (0.0002); medido aquí | R | `fotometria_banco_techo.py` y `fotometria_puntuar_techo.py`, sobre `benchmark/restauracion/fotometria/banco.py` y `medir_banco.py`; 18 imágenes (6 págs x {orig, c30, c225}) | 0.0061. La cadena (desenfoque, 0.6x, JPEG) no cuesta nada: toda la brecha es información perdida por el daño o recetas. El grueso está en poca luz extrema (ll18 0.075) y tinta casi del color del papel (c225 medido aquí: 0.0185). Lo ya probado (niveles por zona) se agotó; DocRes y Retinex refutados. |
| Layout DocLayNet, mAP@0.5 | 0.496 (S) | 0.646 (L); V3 0.727 | 0.736 (oráculo por clase entre S, M, L, L_pipe, V3); 0.738 en OmniDocBench | O | `benchmark/paddle_a_fondo/resultados/res_dln.json`, `res_omni.json` re-puntuados por clase | 0.24 al oráculo. **0.231 se alcanza con lo existente cambiando a V3** (0.727, ya en catálogo y usado en tablas) pagando 0.59 s/pág frente a 0.027. SOTA: DocLayout-YOLO entrenado en DocLayNet, mAP 79.7 / AP50 93.4 ([arXiv 2410.12628, tabla 2](https://arxiv.org/html/2410.12628v1)): 11 clases y entrenado en el train de DocLayNet; aquí los modelos van sin entrenar y con 8 grupos, NO comparable; solo indica que entrenar en el dominio daría ~93 de AP50. |
| Orden de lectura (Omni, ED/línea) | 0.216 (`auto`) | 0.301 | 0.190 (V3 siempre, medido); 0 con el orden de la verdad | O / T | comparativa B.2 | 0.026 a lo medido, y V3 siempre ya existe. |
| Niveles de título (sonda 21) | 20/21 | 17/21 | 21/21 (`es-legal`) | O | B.3 | 1 lista (convención jurídica, ya en el dominio). **Aviso**: contra la capa nativa de PDF reales la regla acierta 198/296 pares pero solo 1/94 de los pares de tamaño distinto: casi no separa niveles. El 21/21 de la sonda NO es el techo real. |
| Párrafos (Omni ajuste / prueba, ED de texto) | 0.172 / 0.157 (párrafos + tablas-prosa) | 0.078 / 0.091 (página completa, no aislado) | 0.123 / 0.124 (un párrafo por región de L); 0.0675 de contenido con segmentación ideal | O | `benchmark/markdown/RESULTADOS.md` | 0.049 / 0.033 al oráculo realista. La comparativa cita 0.083 con regiones de V3 + desguionado (posterior a esta tabla). |
| Texto página completa (Omni prueba, ED) | 0.075 | 0.091 | 0.0675 (contenido con segmentación ideal) | O | D.1 | 0.0075: queda poco. Tablero v1.6 de OmniDocBench: mejor 0.0265, un VLM ([repositorio](https://github.com/opendatalab/OmniDocBench)); otro corte y versión, NO comparable con las 129 páginas de prueba. |
| Tablas recortadas, TEDS media 4 bancos | 0.700 | ver C.1 por banco | 0.768 (oráculo por tabla entre defecto, xl, auto); `auto` 0.725 | O | `benchmark/tablas/RESULTADOS-EXTERNOS.md` | 0.068 al oráculo; `auto` (opt-in) ya recoge 0.025. SOTA: TableFormer 98.5 (simples) y 95 (complejas), resumen del artículo ([arXiv 2203.01017](https://arxiv.org/abs/2203.01017)); NO comparable (texto de celda dado, otro corte). |
| Tablas, escaneo simulado | 0.540 (0.688 con `xl`) | 0.530 / 0.577 | solo estructura: oráculo de los 3 modelos 0.970 (Legere defecto 0.807, `xl` 0.948) | O | RESULTADOS-EXTERNOS líneas 138-143 | Estructura: 0.163 (defecto), 0.022 (`xl`). Alcanzable ya: `xl`/`auto` opt-in, cuesta 368 MB y 2-4 s por tabla. |
| Tablas en página (Omni prueba, TEDS) | 63.8 | 47.7 | 68.6 (cajas de la verdad); 100 | R / T | C.1 | 4.8 por detección; 31.4 al 100 (19.5 estructura, 11.9 texto de celda). Mejor TEDS del tablero v1.6: 96.8 (TeleOCR), otro corte: NO comparable. |
| Fórmulas en página (Omni 55 págs, ED bloque) | 0.400 | sin medir | 0 (T); tablero v1.6: CDM 97.5 (PaddleOCR-VL-1.6) | T / S | `benchmark/formulas/` | 0.40; CDM es otra métrica que ED, no se mezcla. `formulanet_m` no se midió en página (hueco). |
| Fórmulas recortadas (UniMER ED) | 0.084 (`formulanet_m`); 0.150 (Pix2Text) | 0.094 (plus-M), 0.099 (plus-L) | 0 (T); el mejor medido es el de Legere | T | C.2 | 0.084; sin techo práctico propio. |
| Sellos (CER hallados) | 0.284 | 0.813 | 0.096 (rectangulares de texto recto del MISMO banco) | R | `benchmark/sellos/RESULTADOS.md` línea 23: circular 0.298, ovalado 0.445, rectangular 0.096 | 0.19: el sello curvo se lee tres veces peor que el recto; el problema es el arco, no el reconocedor. No hay vía de desenrollado distinta medida. |
| Casillas (F1 marcada) | 0.993 | 0.069 | 1.0 (T); realista con generador ajeno: detección 0.73, estado 0.68 | T / R | C.5 | 0.007 en el banco propio (optimista); 0.27-0.32 con datos ajenos: esa es la brecha honesta. |
| Word (posición mediana / TEDS / imágenes) | 1.9 pt / 0.99 / 1.00 | 123 pt / 0.83 / 0 | 0 pt / 1.0 / 1.0 | T | D.2 | 1.9 pt (~0.7 mm); 0.01 de TEDS. CER del texto 0.057, cuyo techo es el CER de la lectura OCR de esas páginas (no corrido). Banco afinado: optimista. |
| Excel (celdas F1 / tipados) | 0.99 / 99 % | 0.66 / 0 % | 1.0 / 100 % | T | D.3 | 0.01. |
| Velocidad (s/pág, 8 núcleos) | 1.34 (eq + tiny, ORT) | 0.80 | **0.66-0.67** (maximo o equilibrado + tiny + `rapido`) | O (el más rápido medido) | 10.1.1 | 0.67 s (50 %). **Alcanzable hoy con `rapido` (OpenVINO, opt-in)** a costa de ~1.1 GB más de RAM (1.56 frente a 0.45 GB). Más rápido que eso no hay medido: falta el perfil por etapa (10.2). El mismo CER con `rapido` no se re-midió aquí. |

## Brechas mayores

1. Fuerte del GT: 0.085 hasta la página limpia (0.053 tras los pliegues opt-in).
2. Layout: 0.24 de mAP al oráculo por clase; 0.23 ya disponible con V3 pagando 20 veces el tiempo.
3. Casillas con datos ajenos: ~0.3, frente a 0.007 del banco propio.
4. Sellos curvos: 0.19 sobre su propio recto.
5. Velocidad: 0.67 s/pág, ya cogido por `rapido`.

Después: tablas escaneo (estructura 0.16 por defecto, 0.02 con `xl`), fotos CORD (0.05, sin señal), GT global (0.006-0.009, sin selector).

## Notas de método

- El oráculo del GT mezcla 6 configuraciones de Legere (2 vigentes, 4 anteriores) y 6 de Paddle; reproduce las cifras públicas
  (0.0477, 0.1178, 0.1404, 0.1478, 0.2283). Elegir por ítem con la verdad sobre ruido de medida lo infla: es cota, no meta.
- XFUND: por documento, la config de menor distancia (CER) o mayor F1 laxo, y se re-agrega. El `TRABAJO.json` es un archivo local
  de trabajo (no versionado).
- Fotos y layout: re-puntuación de crudos de ablación (perfil `maximo`, otros n que la tabla pública).
- Las cifras SOTA se leyeron de resúmenes automáticos de las páginas citadas (la de TableFormer, del resumen del artículo, no de
  su tabla por banco). Sin verificar de forma independiente.
- Sin pytest: solo se añadieron scripts y documentación bajo `benchmark/techos/`.
