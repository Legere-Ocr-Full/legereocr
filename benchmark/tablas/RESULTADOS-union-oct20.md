# Unión de tablas entre páginas: descomposición de fallos y mejora (20-oct-2026)

Cubre: descomposición, señales nuevas, métricas con IC95, interruptor y pruebas. No medido: más documentos reales
(solo se pudieron procesar 8 por el costo del OCR con la máquina cargada; no hay verdad por salto en documentos reales).
Código: `legereocr/post/union_paginas.py`. Medidor sin OCR: `benchmark/union/senales.py`.

## Bancos (todos con verdad por salto; la unión se mide sobre OCR guardado, el mismo en «antes» y «después»)

| Banco | Qué es | Uso |
|---|---|---|
| `aj` | 66 docs, 35 continuaciones y 31 distintas (`segunda/generar_union.py` (no publicado), semilla 30000) | SELECCIÓN de señales |
| `cf` | 44 docs, 29 continuaciones y 15 distintas (semilla 32000) | confirmación |
| `ad` | 90 docs adversos de 2 columnas, 44 continuaciones y 46 distintas (`generar_adverso_union.py` (no publicado), semilla 40000) | confirmación (precisión) |
| `casa` | arnés propio de 118 docs (`benchmark/union`), limpio y degradado: 32 continuaciones, 96 saltos sin unión | confirmación |
| reales | 8 documentos reales (160 páginas, 75 fronteras con tabla a ambos lados) | solo conteos |

Los tres bancos ajenos se regeneraron con las semillas de la verificación independiente (mismos conteos 35/31 y 29/15). El
«antes» reproduce lo publicado en la comparativa B.6: `aj` 27/35 (0.77; publicado 28/35) y `cf` 23/29 (0.79; publicado 24/29).

## Descomposición de los fallos (línea base)

Falsos negativos de `aj` + `cf` (14), por la señal que falla:

| Causa | Casos | Qué pasa |
|---|---|---|
| Cabecera repetida NO reconocida | 6 | el OCR pega dos etiquetas en una celda («Cant Valor») o la red de estructura inventa una columna que duplica la última etiqueta; la comparación fila a fila falla aunque el texto es idéntico. La comparación «plana» (fila entera) solo se hacía si cambiaba el número de columnas |
| Retícula desplazada (veto `reticula_distinta`) | 3 | la 2.ª página tiene otros anchos de columna (> 4 % de la página) pero numeración continua + columnas del mismo tipo (3.5 puntos de evidencia) |
| Evidencia 1.5 (numeración sola) | 2 | primera fila con el entero pegado al texto («26 obra») o columnas fundidas: la numeración continua no basta (peso 1.5 < umbral 2) |
| Sin tabla detectada en la 2.ª página | 2 | fallo de detección, fuera de la unión |
| Sin ninguna señal | 1 | |

Falso positivo (`aj`, 1 de 31): una tabla con cabecera casi igual cuya numeración REINICIA en 1; el reinicio no se veía porque
la primera fila (cabecera) no es un número y solo se miraba esa fila.

`ad`: de 44 continuaciones sin cabecera repetida solo 9 se unen; las 35 restantes son glosarios/contactos sin más señal que el
aspecto (la señal `texto_sin_cabecera`, apagada). No hay señal geométrica que las separe de `neg_limite` (glosario con cabecera
seguido de otro glosario sin cabecera ni título): mismo pie de la 1.ª página (0.86), mismo arranque de la 2.ª (0.09), mismas
columnas.

Documentos reales (8 docs, 75 fronteras con tabla a ambos lados, línea base): 6 uniones. De las 69 rechazadas: evidencia
insuficiente 15, la 1.ª no llega al pie y hay texto posterior 9, título nuevo 9, distinto número de columnas 16, el resto
combinaciones; 33 sin ninguna señal y 36 con alguna. Geometría nativa frente a escaneo: los PDF nativos conservan la geometría
exacta y dan retícula alineada, de modo que la cabecera y la numeración son lo que decide.

## Señales probadas (escalones acumulados, seleccionados en `aj`; recall / falsas)

| Variante | aj | cf | ad | casa |
|---|---|---|---|---|
| base | 27/35 (0.77) / 1 | 23/29 (0.79) / 0 | 9/44 / 0 | 32/32 / 0 |
| + cabecera plana general (primera fila entera, sin palabras repetidas seguidas, parecido ≥ 0.95) y entero inicial pegado a texto | 31/35 / 1 | 26/29 / 0 | 10/44 / 0 | 32/32 / 0 |
| + veto de retícula graduado (se perdona si el puntaje ≥ 3.5) | 33/35 / 1 | 27/29 / 0 | 10/44 / 0 | 32/32 / 0 |
| + reinicio de numeración tras cabecera propia (veto) | 33/35 / **0** | 27/29 / 0 | 10/44 / 0 | 32/32 / 0 |
| + numeración continua con peso 2 (basta sola) = **adoptado** | **34/35 / 0** | **28/29 / 0** | 10/44 / 0 | 32/32 / 0 |
| alternativa: «corte de página» (1.ª llega al pie, 2.ª arranca arriba) con peso 0.5 | 34/35 / 0 | 28/29 / 0 | = | = |
| `texto_sin_cabecera` con peso 1 (ya existente, apagada) | = | = | 29/44 / **9** | = |

* «Corte de página» da lo mismo que el peso 2 de la numeración pero con una señal más débil (la geometría es igual en
  positivos y negativos de `ad`); no se adopta.
* `texto_sin_cabecera` sigue refutada como default: +0.455 de recall en `ad` (IC95 [+0.30, +0.60]) pero +0.196 de falsas (IC95
  [+0.08, +0.32]), las 9 en `neg_limite`, indistinguible por forma. Se mantiene apagada.
* No se probaron (los bancos no los separan): sumas acumuladas de columnas, última fila cortada por el borde y orden
  alfabético continuo. Este último podría separar `neg_limite` en glosarios reales ordenados, pero los bancos usan términos al
  azar.

## Resultado con IC95 pareado (bootstrap por documento, 5000 remuestreos; base → adoptado)

| Conjunto | Recall | Falsas |
|---|---|---|
| `aj` (selección) | 0.771 → 0.971, +0.200 [+0.075, +0.343] | 0.032 → 0.000, −0.032 [−0.108, 0.000] |
| `cf` (confirmación) | 0.793 → 0.966, +0.172 [+0.042, +0.321] | 0 → 0 |
| `cf` + `ad` + `casa` | 0.610 → 0.667, +0.057 [+0.018, +0.105] | 0 → 0 |
| los cuatro | 0.650 → 0.743, +0.093 [+0.049, +0.142] | 0.005 → 0.000 |
| reales (8 docs) | 6 → 6 uniones, ninguna nueva ni perdida | 0 nuevas |

Precisión 1.00 en todos los conjuntos tras el cambio (antes 0.964 en `aj`). En `casa` el recall sigue en 1.00 (32/32) y las
falsas en 0/96. cell-F1 y TEDS no se mueven: la unión es un paso posterior que solo anota; `legereocr/tablas/` y
`benchmark/tablas/medir.py` no la usan (comprobado con grep).

## Veredicto

ADOPTADO POR DEFECTO: las mejoras ganan en selección (`aj`) y en confirmación (`cf`) con IC95 que excluye 0, sin falsas nuevas
en ningún banco ni en los reales. Interruptor: `LEGERE_UNION_MEJORAS=0` (documentado en `docs/CONFIGURACION.md`).
Límite que queda: las continuaciones sin cabecera repetida ni numeración (glosarios, contactos) siguen en recall ~0.2;
recuperarlas exige `texto_sin_cabecera`, que cuesta falsas. Con 8 documentos reales y sin verdad por salto, la evidencia real es
solo de «no hay daño»; el recall real queda sin medir.

## Reproducir

    generar_union.py DIR 66 30000 ; generar_union.py DIR 44 32000 ; generar_adverso_union.py DIR 90 40000   # no publicado
    segunda/analizar_a_pkl.py RAIZ DIR SALIDA.pkl        # OCR una vez (benchmark/con_tope.py --gb 8)   (no publicado)
    LEGERE_UNION_DATOS=<carpeta con aj.pkl cf.pkl ad.pkl y las carpetas aj cf ad> \
      benchmark/union/senales.py --bancos aj cf ad casa --salida r.json --detalle
    LEGERE_UNION_MEJORAS=0 ... --salida r0.json ; senales.py --comparar r0.json r.json [--filtro cf]
