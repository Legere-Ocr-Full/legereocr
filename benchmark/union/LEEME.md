# Unión entre páginas: cómo reproducir y qué se midió

Corpus sintético (`generar.py`): conjunto de AJUSTE (59 documentos: 44 originales + 15 adversos `adv_*`) y conjunto de
PRUEBA (59 documentos con sufijo `_pr`: otras semillas y otra combinación de columnas/sangría; `generar.py --prueba
--v0 7`). Los umbrales se afinaron SOLO con el ajuste; la prueba se corrió una vez después.

    generar.py [--solo ...] | generar.py --prueba --v0 7
    con_tope.py --gb 8 -- python -I benchmark/union/correr.py [--reusar] [--conjunto ajuste|prueba]
    python -I benchmark/union/ablacion.py     # aporte de cada señal/veto (usa cache_ocr, sin OCR)

`RESULTADOS.md` = ajuste; `RESULTADOS-prueba.md` = prueba. `--reusar` solo hace OCR de lo que falta en `cache_ocr`.

## Números (P/R sobre los saltos; limpio y degradado dan lo mismo salvo donde se indica)

| | Legere antes | Legere ahora (ajuste / prueba) | Paddle (ajuste / prueba) |
|---|---|---|---|
| Tablas | 1.00 / 0.88 | 1.00 / 1.00 (ambos) | 0.52 / 1.00 (une 15 de 15 tablas distintas con igual columnado, por variante) |
| Párrafos | 1.00 / 0.74 | 1.00 / 1.00 · 1.00 / 0.95 | 0.81 / 0.91-0.96 · 0.78 / 0.95-1.00 |

Fusiones falsas de tablas distintas: Legere 0; Paddle 15 por variante y conjunto.

## Causas de los fallos (antes)

* Legere, tablas: tabla partida sin cabecera repetida y de puro texto: solo `reticula` (1 señal; la regla exigía 2).
* Legere, párrafos: renglones de largo fijo. El margen derecho se estimaba con el percentil 90 de toda la página y los
  renglones del párrafo terminaban 5-10 % antes: "no llega al margen" descartaba la unión aunque la siguiente
  empezara en minúscula. También bloqueaba el bloque mal tipado `tabla` (párrafo tras una tabla) aunque el renglón
  estuviera fuera de toda caja de tabla.
* Paddle, tablas: `can_merge_tables` solo compara número de columnas y anchos; une cualquier par.
* Paddle, párrafos: une todo primer bloque sin sangría, aunque el anterior cerrara con punto o fuera un ítem sin punto.

## Señales nuevas y aporte (ablación, TP/FP/FN de ajuste+prueba)

* `columnas_compatibles` (forma de las celdas de columnas regulares: cola de la 1.ª frente a cabeza de la 2.ª): sin ella
  se pierden las 8 uniones de tablas de texto sin cabecera (recall 0.88).
* Veto `columnas_incompatibles` (una columna regular cambia de tipo): sin él, 12 fusiones falsas (tipos distintos).
* Veto `reticula_distinta` (fronteras desplazadas > 4 % del ancho): sin él, 12 fusiones falsas (anchos de columna distintos).
* Veto `cabecera_propia_distinta` (la 2.ª abre con una cabecera que desentona con su cuerpo y no es la de la 1.ª): sin él,
  10 fusiones falsas.
* Párrafos: minúscula inicial con peso 2 (estaba subordinada a "renglón lleno"): 4 uniones más; ahora el renglón lleno
  (por margen o por ancho >= 90 % del típico de la página) y el cierre abierto suman pero no hacen falta en este corpus
  (aporte 0 medido; se conservan por el caso lleno + cierre abierto + mayúscula).
* Descartada: sangría de la primera línea como convención del documento (aporte 0; se retiró). Numeración consecutiva y
  marca de continuación ya existían. No se probaron último-renglón-sin-total ni paso de fila (el corpus no los separa).

## Límites declarados

* Dos tablas distintas con igual retícula, igual tipo de columnas, sin cabecera propia, sin título, total ni numeración
  que reinicie son indistinguibles de una partida: se unirían. No hay caso así en el corpus (no es separable por geometría).
* Renglón que cierra con `;` o `:` se toma como fin de frase (lista): 1 FN en la prueba (`parrafo_partido_10_pr`, cierra con
  `;` y sigue en minúscula). Paddle lo une. No se cambió tras verlo en la prueba.
* Corpus sintético en LibreOffice: texto de LOREM; no demuestra el comportamiento en documentos reales.
* Consumidores (Excel/JSON): sin cambios necesarios; el contrato de `analizar` solo añade `puntaje` interno al par evaluado
  y las señales `columnas_compatibles` y los motivos de rechazo nuevos (`reticula_distinta`, `columnas_incompatibles`,
  `cabecera_propia_distinta`).
