# Sellos con texto en arco: resultados del 20-oct-2026

**Alcance: 8 piezas; las tres de la segunda tanda (localizar, sellos negros, centro) quedan medidas: una mejora parcial opt-in (tinta tenue) y dos resultados negativos con causa. Sin mediciones pendientes; abiertas solo las ideas de la sección 8.**

Opt-in `sellos=True` / `LEGERE_SELLOS=1`; no cambia ningún valor por defecto.

## Punto de partida

Corpus sintético de 49 sellos: CER de bolsa de palabras 0.284 (circular 0.298, oval 0.445, rectangular con texto recto 0.096 = techo de referencia). Paddle 0.813. Lo no localizado cuenta 1.0.

## 1. Descomposición del error

- **Geometría descartada.** Con la elipse estimada, el centro queda a 0.005 R de la verdad y los ejes a ~1 % (parciales, 2-7 %). Oráculo de geometría (centro, ejes y ángulo de la verdad): c49 0.368 -> 0.363; banco a80 -0.031 [-0.061, +0.001], n.s. RANSAC y log-polar no tienen margen: el problema es de reconocimiento, no de geometría.
- **Oráculo de segmentación** (trozos de arco tomados de la verdad): arco c49 0.337 -> 0.199; a75 arco 0.467. Es el techo de lo que se gana cortando mejor.
- Causas reales halladas: (a) solo se leía un anillo, así que los sellos de dos anillos de texto fallaban; (b) el texto del centro va girado como el sello; (c) tinta desvaída pierde trazos con el aislado por croma; (d) en sellos parciales el perfil radial se rompe; (e) los sellos negros arrastran texto de la página (sin resolver).

## 2. Qué se construyó (`legereocr/sellos.py`)

- Lectura por bandas entre anillos detectados con perfil radial (umbral 0.5, margen de banda 0.02 R, máscara de visibilidad para sellos cortados).
- Centro enderezado por su giro (máxima varianza del perfil de filas), CLAHE, radio 220 px.
- Doble aislado de tinta: croma clásico y `tinta_proyectada` (densidad óptica proyectada sobre la dirección de croma del sello); por zona gana el de mayor peso (confianza^4 x letras). La segunda tinta solo se prueba si la primera no dio lectura suficiente (confianza media >= 0.93 y >= 8 letras).
- `leer_sello(..., clasico=True)` conserva la lectura anterior.

## 3. Ideas medidas

| idea | resultado |
|---|---|
| Hipótesis de segmentación por programación dinámica (varios huecos) | sin ganancia frente a un solo hueco (0.35 ~ multi-hueco); retirada |
| Escalas de arco 1, 1.5, 2, 3 elegidas por confianza | sin palanca (0.540 vs 0.552) |
| Umbral radial 0.35 / 0.25 | mucho peor (arco 0.72 / 0.90); 0.6 -> 0.540; 0.7 -> 0.574; 0.5 es el óptimo |
| Margen de banda 0.01 / 0.02 | 0.01 malo; 0.02: arco c49 0.34 -> 0.244 |
| Centro: radio 160 / 220 / 320 px | 0.466 / mejor conjunto / 0.544 |
| Centro sin aislar | arrastra texto de página (1.27) |
| Oráculo de giro del centro | 0.560 -> 0.533 (poca ganancia: el giro estimado no es el cuello principal) |
| Aislado por luminancia (iso3) | peor que el clásico |
| Aislado proyectado para todo (sin doble) | peor (0.433 vs 0.368): la imagen blanda rompe anillos y trozos |
| Mascara de visibilidad en parciales | arco parcial 0.885 -> 0.749 |
| Quitar líneas de 1-2 letras del arco | sin efecto |
| Doble aislado por peso con compuerta (adoptada) | ver abajo |
| Ingeniería inversa de PaddleX seal | ya hecha (RESULTADOS.md): seal_det entrenado en sellos chinos redondos fusiona líneas; no se repite |

## 4. Resultado final (CER de bolsa, lo no hallado = 1.0, bootstrap pareado IC95 sobre sellos)

| banco | clásico | nuevo | delta |
|---|---|---|---|
| c49 (sintético original) | 0.368 | 0.299 | -0.061 [-0.117, -0.007] * |
| a75 (ajuste, 96 págs, semillas 75000+) | 0.618 | 0.474 | -0.144 [-0.184, -0.105] * |
| **a80 (confirmación, semillas 80000+, medido una vez)** | 0.580 | 0.474 | **-0.106 [-0.150, -0.063] *** |
| v3 (generar_sellos_v3, incluye rectangulares, localización) | 0.591 | 0.566 | -0.025 [-0.046, -0.004] * |

En a80: arco -0.119, centro -0.055; firme -0.123 *, desvaída -0.072 *, parcial -0.051 n.s., circular -0.095 *, oval -0.117 *. Se localizan 84 de 96 sellos; los 12 no localizados aportan ~0.125 al CER (el oráculo muestra que es de localizar, no de leer).

## 5. Vigilancia

- **Falsos por página sin sello** (banco v3, 48 páginas): 7 antes y 7 después (0.146/pág), delta 0.000. Recall 0.908 igual. `localizar_sellos` no se tocó.
- **Corpus real** (solo conteos): 33 archivos, 128 páginas, 4 con sello, 5 sellos (1 circular, 3 ovalados, 1 rectangular), 2 leídos, 0 con fecha; idéntico antes y después.
- **OCR de página:** la capa de sellos solo escribe `diagnostico['sellos']` (`api.py`, `anotar_pagina`); el texto de la página no se toca.
- **Costo (con carga, no publicable):** lectura de sello ~1.8x a 2.4x el clásico (a80: 0.35 -> 0.82 s/sello). Sin la compuerta (`prod_full`) es más lento y peor.

## 6. Veredicto

Mejora significativa y confirmada en un banco no usado para ajustar, sin pérdida en localización ni falsos. Como ya es opt-in, se entrega como la lectura por defecto DENTRO del opt-in (`clasico=True` conserva la anterior). No toca perfiles ni el default de `Legere()`.

## 7. Segunda tanda (bancos nuevos, semillas 85000+, una sola medición)

Bancos: `a85` (arco, 96 págs), `v385` (v3, 168 págs con 48 sin sello) y, para sellos negros, `n75` (ajuste, 75500+) y `n86` (86000+, no medido aún; ver 7.2).

### 7.1 Los 12 sellos no localizados

Tenían en común: tinta DESVAÍDA (10 de 12), croma bajo (p95 de croma 17-29 frente al umbral 28) y 7 de 12 verdes; 5 eran parciales. Además, dos sellos rojos firmes en estilo envolvente salían como `dudoso` (letras pegadas al aro: 2 trazos) y el laboratorio no los pedía (`dudosos=True`), que sí lo hace el pipeline real: el laboratorio subestimaba la localización. Con `dudosos=True` el recall del laboratorio pasa de 84/96 a 86/96 (a80) sin tocar el código.

Pieza nueva: tercera pasada de localización con croma >= 14 (`tenue=True` o `LEGERE_SELLOS_TENUE=1`), apagada si más del 3 % de la página pasa ese croma. Barrido del umbral (a80+a75+v3): 12, 14, 17, 20 casi iguales; se queda 14.

| banco (confirmación, una vez) | sin tenue | con tenue |
|---|---|---|
| a85: sellos localizados | 87/96 (11 no hallados con el laboratorio viejo) | 91/96 |
| a85: CER de bolsa, localizador viejo -> nuevo | 0.486 | 0.470 (d -0.015 [-0.039, -0.001] *) |
| v385: recall | 0.875 (105/120) | 0.883 (106/120) |
| v385: páginas sin sello con falso | 10/48 (0.250 falsos/pág) | 13/48 (0.312/pág); d +0.062 [0.000, +0.146] n.s. |

Veredicto: gana poco y cuesta falsos; queda como opt-in `LEGERE_SELLOS_TENUE=1` documentado en `docs/CONFIGURACION.md`, apagado por defecto. En a85 la lectura nueva frente a la clásica da otra confirmación: todo 0.616 -> 0.470 (d -0.145 [-0.189, -0.104] *; arco -0.165 *, centro -0.087 *).

### 7.2 Sellos negros sobre texto de página

Se añadió al generador `--solo-negra` (sellos de caucho negros sobre el texto de la página, `n75`: 48 sellos). Resultado de base: CER todo 0.97 (clásico 0.99): el sello es prácticamente ilegible. Idea medida: apertura de grises para quitar los trazos finos del texto de página (kernel 3, 4, 5, 7 px): empeora (todo 0.92, 0.92, 0.94, 0.99 frente a 0.90 del `prod` sobre las mismas filas halladas; solo la de 7 px sale `*` y es peor). No hay separación por color (el sello negro y el texto comparten tono) y el grosor del trazo del sello (~3 px tras el desenfoque) se solapa con el del texto. No se probó la supresión por filas fuera del disco: borra también el texto del sello en esas filas. Veredicto: sin ganancia; el banco de confirmación `n86` queda generado sin medir porque ninguna variante pasó el ajuste.

### 7.3 Giro del centro y centro vacío

El centro sale vacío en 15 de 84 sellos hallados (12 de 22 `dos_anillos`). Causa: techo de resolución, no de giro. El anillo interior queda a ~0.4 R (R de 100-140 px) y el texto del centro mide menos de ~7 px de alto en la imagen original; con la rotación de la VERDAD, tres escalas (160, 220, 320 px) y lectura directa por filas sin detector no se lee en 3 de 4 casos probados (en el cuarto sale `0004 8020` por `04-04-2026`, conf 0.79). El giro estimado es correcto salvo el sentido (módulo 180, ya cubierto porque `_leer_recto` lee a 0 y 180). Sin cambio de código.

## 7bis. Verificación página a página

Con `Legere(sellos=False)` frente a `sellos=True` (7 páginas de a85 y v385, con y sin sello): líneas de página idénticas (texto y caja) en 7 de 7.

## Reproducir

```
python -I benchmark\sellos\generar_sellos_arco.py DIR --por-celda 3
python -I benchmark\sellos\arco_lab.py correr DIR clasico prod --salida r.json
python -I benchmark\sellos\arco_lab.py comparar clasico prod r.json
python -I benchmark\sellos\medir_localizacion.py correr DIR out.json ; ... puntuar DIR a.json b.json
```
Corridas pesadas bajo `benchmark\con_tope.py --gb 8`.
