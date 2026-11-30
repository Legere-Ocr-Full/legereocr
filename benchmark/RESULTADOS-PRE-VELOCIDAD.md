# Velocidad del preprocesado

Herramienta: `benchmark/pre_velocidad.py RAIZ gt|real N SALTO tiempo|perfil|etapas|hash [json]` (diagnosticar + corregir nivel 1, sin OCR).
Corridas bajo `con_tope.py --gb 8`. La máquina estuvo al 76-91 % de CPU por otras cargas: los tiempos son **indicativos**
(A/B intercalado, A = main, B = esta rama).

## Perfil (banco GT, 40 paginas de 8.5 Mpx, ~130 ms/pag sin carga)

| Funcion | % de `pre` | Nota |
|---|---|---|
| `jpeg.blocosidad` (`_eje` x2) | ~30 % | traspuesta completa en contiguo + float32 de 640 filas |
| `reescalado.alto_texto` | ~19 % | `connectedComponentsWithStats` a resolucion completa; ~14 ms es escribir 34 MB de etiquetas |
| `sombra_dura.analizar_borde` | ~15 % | `altura_x` (adaptiveThreshold + etiquetado) + cierre morfologico |
| `diagnosticar` | ~14 % | ya trabaja sobre gris reducido a 1600 px |
| `aplanar_fondo` (solo ~7 % de paginas GT) | ~19 ms cuando actua | resize del fondo a resolucion completa |
| `estimar_skew`, `reducir_lado` x3, cvtColor x5 | ~10 % | |

## Piso fisico (esta maquina, un hilo, medido: ~3 GB/s de escritura sostenida, 83 GB/s teorico)

Una pagina de 8.5 Mpx: lectura BGR 25 MB + gris 8.5 MB. Piso por paso: 3-10 ms a ancho de banda medido, <1 ms al teorico.
`blocosidad` antes: ~57 ms (lote 2 ejes) = ~10x el piso de 2 lecturas del gris; ahora ~12 ms en carga (micro: 30 -> 6.3 ms por eje, media de 396 casos).
`alto_texto`: 25-40 ms vs piso ~10 ms (etiquetas int32 = 4x la imagen); sin mejorar (ver descartes).

## Cambio hecho (exacto)

`pre/jpeg.py::_eje`: saltos en uint8 (`cv2.absdiff` + `minimum`), eje de columnas sin materializar la traspuesta (`g[:, ::paso]`),
medias a partir de sumas enteras (exactas en float32 mientras la suma < 2^24; si no, camino original `_eje_referencia`).
La razon es identica al bit: 396 comparaciones (50 paginas GT + ruido, ajedrez, rejilla 8x8, tiras) sin diferencias; prueba `tests/test_jpeg_eje_exacto.py`.

## Compuerta

| Prueba | Resultado |
|---|---|
| Imagen corregida (hash sha256 de bytes+forma) A vs B, banco GT 172 pag | 172/172 identicas |
| Idem, muestra real (52 paginas, 2 primeras de cada archivo, solo lectura) | 52/52 identicas |
| Velocidad GT 172 pag, carga alta (mediana ms/pag, A -> B) | 206 -> 88 y 181 -> 172 (ronda 2 con pico de carga); media 367 -> 226 y 361 -> 387: ruido dominante |
| Velocidad real 52 pag (1 repeticion) | 359 -> 257 ms/pag |
| Suite rapida `-m "not slow"` | 5100 passed, 24 skipped |

## Descartado (medido)

- Recortar la tinta antes del etiquetado de `alto_texto`: sin ganancia (las etiquetas se escriben igual en la mayor parte).
- 4 bandas en hilos para el etiquetado: sin ganancia (limitado por memoria/fallos de pagina), y no ayuda con `analizar_lote`.
- `alto_texto` a media resolucion (H4): la estimacion se desvia en media 70 % (hasta 17x) y aplica en solo 55/172; la decision de ampliar salia igual pero el valor informativo `alto_texto_px` queda inservible. Revertido.
- Etiquetas CV_16U: mas lentas (38 vs 21 ms). Etiquetas preasignadas: -7 ms pero retiene 34 MB por hilo (contra lo medido en `RESULTADOS-MEMORIA-PRE.md`): no se hizo.
- Gris compartido entre etapas (H1): 5 conversiones x ~1-2 ms; compartirlas exige un cache por identidad (riesgo de datos viejos) o tocar `api.py`: ganancia <5 %, no se hizo.
