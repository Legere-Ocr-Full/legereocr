# Unión de tablas entre páginas, iteración 2: recortar falsas uniones sin perder recall (20-oct-2026)

Cubre: E0, H1, H2, H3, experimento pareado y reales; además H4 (`retcorrida`) y H5 (`cabpropia`).
Código: `legereocr/post/union_paginas.py` (`_veto`, `LEGERE_UNION_VETOS`).

## Veredicto

| Veto | Variable | Veredicto |
|---|---|---|
| H1 `digitos`: cabecera igual salvo dígitos (año, lote) | `LEGERE_UNION_VETOS=digitos` | **por defecto**: falsas -13 de 58 (tasa 0.453 -> 0.352, IC95 [-0.156, -0.053]), recall igual en los 7 bancos, 0 cambios en reales |
| H2 `total`: cierre con total en cualquier celda | `total` | opt-in: 0 efecto en bancos y reales (los bancos no tienen una 1.ª tabla que cierre con total; ya existía el veto de «total» al inicio de la última fila) |
| H3 texto intermedio | (ya existe) | sin cambio: ver E0 |
| H4 `retcorrida`: retícula 2-4 % corrida sin numeración que siga, solo tablas con rayas | `retcorrida` | opt-in: -2 falsas (IC95 [-0.040, 0.000]), recall igual |
| H5 `cabpropia`: la 2.ª abre con fila mucho más corta que su cuerpo en TODAS las columnas de texto | `cabpropia` | opt-in: -3 falsas (IC95 [-0.053, 0.000]), recall igual |
| H1+H2+H4+H5 juntos | `digitos,total,retcorrida,cabpropia` | -0.141 [-0.203, -0.082] frente a -0.102 de H1 solo; el aporte extra no es significativo por veto |

`LEGERE_UNION_MEJORAS=0` apaga todos; `LEGERE_UNION_VETOS=ninguno` también. Documentado en `docs/CONFIGURACION.md`.

## E0: las 58 uniones falsas de vA/vB/vC (216 saltos, 128 negativos), por familia y señal

| Familia | Falsas / negativos | Señales con que se unió | Encaja |
|---|---|---|---|
| `cab_anio` (+ `_otra_reticula`, `_texto_misma_reticula`) | 19 / 32 | `cabecera_repetida` (+ `columnas_compatibles`, `reticula`); 4 sin cabecera reconocida (`filas_compatibles` + `sin_cabecera_propia`) | H1 |
| `plantilla_otra_oferta` | 5 / 8 | `cabecera_repetida` + `columnas_compatibles` (4.0); retícula 3-4 % distinta | H4 (1 de 5) |
| `dos_listas_texto` | 5 / 8 | `reticula` + `columnas_compatibles` (2.0); la 2.ª abre con otra cabecera de texto | H5 (3 de 5) |
| `limite_cab_igual_texto` | 8 / 8 | `cabecera_repetida` (+ retícula) | ninguna (indistinguible de una partida) |
| `limite_cab_igual_otra_reticula` | 6 / 8 | `cabecera_repetida` + `columnas_compatibles` | H4 (1 de 6) |
| `limite_cab_casi_num_otra_reticula` | 9 / 12 | `cabecera_repetida` + `numeracion_continua` | ninguna (límite aceptado de la iteración 1) |
| `limite_sigue_num_sin_titulo` | 6 / 8 | `numeracion_continua` + `reticula` | ninguna |

* H2: ninguna falsa tiene una 1.ª tabla que cierre con total. H3: ninguna falsa tiene texto de cuerpo entre las tablas (el
  generador no pone nada); `texto_posterior_a_la_primera`, `titulo_nuevo` y `texto_intermedio` ya vetaban eso. Por lo tanto
  `plantilla_otra_oferta`, `dos_listas_texto` y `cab_igual_texto` NO encajan en H1-H3: se separan, si acaso, por retícula
  (H4) o por la cabecera propia (H5), o no se separan.
* Residuo de H1 (6 de 19): el OCR rompe o pierde el año en una o en ambas cabeceras («vigencia 2» frente a «vigencia»); la
  información no llega a la unión. Se pierde sin remedio salvo vetar «un año en una cabecera y ninguno en la otra», que sería
  indistinguible de un dígito perdido en una continuación.

## Experimento (OCR guardado, mismos pickles; «antes» = `LEGERE_UNION_VETOS=ninguno`)

Bancos: vA 108 docs, vB 36, vC 72 (216 saltos; falsas sobre 128 negativos); los 4 anteriores (`aj` 66, `cf` 44, `ad` 90, `casa`
118 limpio+degradado: 328 saltos, 140 positivos, 188 negativos). Delta pareado, IC95 bootstrap por documento.

| Config | vA+vB+vC: TP / FP | recall delta | falsas delta | 4 bancos: TP / FP | recall delta |
|---|---|---|---|---|---|
| ninguno | 66 / 58 | | | 104 / 0 | |
| `digitos` | 66 / 45 | 0.000 [0, 0] | -0.102 [-0.156, -0.053] | 104 / 0 | 0.000 [0, 0] |
| `total` | 66 / 58 | 0 | 0 | 104 / 0 | 0 |
| `retcorrida` | 66 / 56 | 0 | -0.016 [-0.040, 0.000] | 104 / 0 | 0 |
| `cabpropia` | 66 / 55 | 0 | -0.023 [-0.053, 0.000] | 104 / 0 | 0 |
| los cuatro | 66 / 40 | 0 | -0.141 [-0.203, -0.082] | 104 / 0 | 0 |

Falsas por familia (de 8-12 negativos): `cab_anio` 7 -> 4, `cab_anio_otra_reticula` 3 -> 0, `cab_anio_texto_misma_reticula`
9 -> 2, `dos_listas_texto` 5 -> 2 (con `cabpropia`), `plantilla_otra_oferta` 5 -> 4 (`retcorrida`). Sin los `limite_*`:
29 -> 16 con `digitos`, 12 con los cuatro (de 92 negativos).

### Intentos que fallaron (con su número)

* `retcorrida` sin excluir tablas sin rayas (`suelta`): -17 falsas pero -3 positivos en vA/vB y -5 en `aj`/`ad` (cabecera
  repetida, retícula movida 2-4 % por contenido). Se restringió a tablas con rayas: ya sin pérdida, pero solo -2 falsas.
* `cabpropia` con «dos tercios de las columnas» en vez de «todas»: -5 falsas pero en reales cortaba 1 unión de 18 (tabla de 20
  columnas cuya primera fila de datos tiene celdas de texto más cortas que la mediana). Vuelve a «todas»: -3 falsas, 0 reales
  perdidas. El umbral de largo (0.6, 0.75, 0.9) no cambia nada.

## Documentos reales (solo conteos)

* 15 PDFs (ventana de 6 páginas por densidad numérica, re-OCR bajo tope de 8 GB, pico 2.1 GB): 42 fronteras con tabla a ambos
  lados, 18 uniones antes y 18 con cada veto y con los cuatro: **0 cambian**.
* 8 documentos (160 páginas): 75 fronteras, 6 uniones antes y después, 0 cambian.
* Los dos conjuntos suman 117 fronteras sin un solo cambio, así que no hay unión real perdida que explicar con la
  configuración por defecto. Solo la variante descartada (dos tercios) cambiaba 1, explicada arriba.

## Pruebas

`tests/test_union_mejoras.py`: 17 passed (8 nuevas: año distinto no une, mismo año une, «pág. 2»/«(continuación)» en la cabecera
no veta, apagado por variable y por `MEJORAS=0`, y los tres opt-in). Sin el cambio fallan 4 (las que ejercen vetos). `-m "not slow"`
verde.

## Reproducir

    LEGERE_UNION_VETOS=<ninguno|digitos|total|retcorrida|cabpropia|lista> LEGERE_UNION_DATOS=<carpeta con vA.pkl vB.pkl vC.pkl> \
      python -I benchmark/union/senales.py --bancos vA vB vC --salida r.json
    (idem aj cf ad casa con su carpeta; LEGERE_UNION_CASA=<union_sintetico>)
    python -I benchmark/union/senales.py --comparar antes.json despues.json

Los pickles de vA/vB/vC salen de `benchmark/verificacion/union-oct20/generar.py` y `segunda/analizar_a_pkl.py` (no publicados).
