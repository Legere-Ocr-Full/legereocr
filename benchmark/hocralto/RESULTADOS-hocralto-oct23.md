# hOCR y ALTO al techo: cajas de palabra a la tinta, renglones visuales, HYP

**Alcance: H1, H2, H3. Sin hacer: que `api.py` pase las imágenes ya corregidas a `hocr()`/`alto()` (hoy cargan el
archivo de origen, +0.045 s/pág de decodificado), la decisión del espacio por defecto (`corregida` vs `original`) y la
prueba de PDF escaneado de varias páginas en el banco.**

Código: `legereocr/salidas/geometria_palabras.py` (nuevo), `hocr.py`, `alto.py`. Pruebas:
`tests/test_geometria_palabras.py` (20). Apagable con `LEGERE_AJUSTE_TINTA=0`; espacio opcional `LEGERE_ESPACIO_SALIDAS=original`.

## Descomposición del error y techo
Las cajas de palabra salen del CTC (cuadros de 4 px del reconocedor, alto del renglón del detector: ~1.6x demasiado altas en
sint). El escritor no ve píxeles. Techo medido (caja ideal de cada palabra emparejada, `iou_palabras`): 0.928 global
(sint 0.959, sint_deg 0.946, xfund 0.894, cord 0.878). Agrupar renglones con la regla de la verdad: +0.01 sint, +0.002 a
+0.012 xfund, 0 cord; solo `sint_dos_columnas_limpio` gana mucho (0.824 -> 0.949).

## Ideas y resultados (todas las páginas con Legere, hocr, media; ajuste n=14, prueba n=25)
| Idea | Resultado | Veredicto |
|---|---|---|
| H1 ajuste a la tinta (Otsu por renglón, banda de filas del centro, quitar rayas, segmentos por palabra, guardas de área) | prueba `iou_palabras` 0.523 -> 0.623 [+0.032,+0.173] SIG+; `iou_lineas` 0.636 -> 0.706 [+0.023,+0.121] SIG+ | adoptada |
| Umbrales (solo en ajuste): contraste mínimo 40 -> 100, crecimiento máx 2.2 -> 1.3, reducción 0.30 -> 0.20, fusión de filas 0.12 -> 0.06, margen vertical 0.35 -> 0.20 | ajuste 0.614 -> 0.628 palabras; 0.717 -> 0.749 líneas | adoptados; hueco de letra, cercanía, kernel de rayas, margen x/banda: planos, sin cambio |
| Relleno de la tinta (0.05/0.10 de alto) | sint cae 0.76 -> 0.68/0.63, xfund/cord suben (+0.07/+0.06): la verdad humana es holgada, la de sint es ceñida; global neto negativo | refutada con 0 (cajas ceñidas) |
| H2 unir trozos de la misma línea base (hueco < 1.5 alturas, sin cruzar rayas ni guiones) | ajuste `iou_lineas` 0.7491 -> 0.7535; hueco 3.0 baja cord 0.737 -> 0.663 | adoptada (ganancia pequeña) |
| Partir cajas de dos renglones | las líneas fusionadas por guion (139 de 5801) salen como sus renglones reales; `f1_palabras` todo 0.852 -> 0.866 [+0.007,+0.022] SIG+ | adoptada |
| H3 ALTO: `HYP`, `SUBS_TYPE/SUBS_CONTENT`, `SP` con ancho real, WC=confianza | `valido` 74/74 = 1.0 (XSD 4.4) | adoptada |
| Espacio `original` (invierte enderezado y giro de 90) | prueba `iou_palabras` 0.643 [+0.056,+0.189] SIG+ (+0.02 sobre `corregida`); xfund rotados +0.12 a +0.16 | opcional, decide el equipo |

## Antes y después con IC95 pareado (hocr; alto idéntico, dif <= 0.001)
Prueba: `iou_palabras` 0.523 -> 0.623; `iou_lineas` 0.636 -> 0.706; `f1_palabras` 0.8825 -> 0.8914 [+0.002,+0.018] SIG+;
`valido` 1.0 -> 1.0. Ajuste: 0.527 -> 0.628 [-0.004,+0.217], 0.643 -> 0.754 SIG+, f1 +0.021 SIG+.
Contra tesseract (mismas páginas, alto): `iou_palabras` antes -0.186 [-0.256,-0.118] (perdía), ahora -0.002
[-0.017,+0.011] prueba (empate); con espacio original +0.006 [-0.007,+0.017] (empate); en ajuste +0.018 [+0.004,+0.035]
gana. `iou_lineas` prueba +0.184 [+0.086,+0.295] gana. No se llegó a ganar `iou_palabras` en prueba: lo que falta está
en palabras mal leídas o ausentes, no en geometría (sint limpias 0.907 vs techo 0.959).

## Fallas a la vista
- Fila «con verdad»: `iou_palabras` 0.925 -> 0.728 (SIG-). Es un artefacto: ahí las cajas ya SON la verdad (humana,
  holgada en xfund/cord) y el ajuste las ciñe a la tinta. En sint limpio con verdad el ajuste empata (+0.004 a +0.019).
  Quien necesite la convención holgada debe apagar el ajuste.
- xfund y cord (palabras): 0.538 -> 0.467 y 0.616 -> 0.562 por la misma razón; el global sube por sint.
- sint_deg: 0.46-0.56 con cualquier opción: la verdad viene del gemelo limpio (marco distinto).
- Tiempo (A/B, 40 páginas): con las imágenes en memoria +0.016 s/pág; leyendo el archivo de origen +0.060 (decodificado
  0.045). Meta +0.05 cumplida solo si `api.py` pasa las imágenes.
- Páginas nativas de PDF no se ajustan (sus cajas ya son medidas). PDF escaneado: carga por `ingesta.iterar_paginas`.

## Reproducir
```
python -I -X utf8 benchmark/hocralto/cachear_docs.py --banco BANCO --salida DOCS
python -I -X utf8 benchmark/hocralto/evaluar.py --banco BANCO --docs DOCS --salida GEN --resultados res.json
python -I -X utf8 benchmark/hocralto/comparar.py antes.json res.json --tipo hocr
```
(`LEGERE_REPO_PRINCIPAL`, `LEGERE_ALTO_XSD`; `antes.json` se genera con `LEGERE_AJUSTE_TINTA=0`.)
