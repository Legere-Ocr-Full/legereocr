# Comparar: falsos por texto de imágenes, 21-oct-2026

Alcance: E0, H1, H2, H3 (descartada por falta de banco) y una idea propia, la tinta del escaneo.
Solo conteos y métricas; las páginas son del corpus real (solo lectura, fuera del repo) y no se cita nada de su contenido.

## Banco
`comparar_fp.py` (semillas por `COMPARAR_FP_SEMILLA`): 60 páginas reales por conjunto, de cada una cuatro pares (nativo contra escaneo
editado, idem limpio, nativo contra escaneo sin cambios, escaneo contra escaneo sin cambios) y, solo en el conjunto 1, 24 sintéticas
con ediciones y 12 benignas. **Conjunto 1** (semilla 130000) = ajuste (los umbrales se eligieron viéndolo); **conjunto 2**
(semilla 140000, páginas nuevas) = confirmación, sin tocar nada. IC95 por bootstrap pareado por página.

## E0: dónde caen los falsos (nativo contra escaneo sin cambios, 142 falsos en 60 páginas)
`comparar_fp_geom.py e0`: la caja del texto del lado que lo tiene, contra las cajas de imagen y de trazado del PDF nativo.

| dónde | falsos | |
|---|---|---|
| dentro de una caja de imagen (con 2 % de holgura) | 33 | 23 % |
| dentro de un trazado vectorial mayor que una raya (>1.5 % de página) | 28 | 20 % |
| otro sitio | 81 | 57 % |

De los 81 de «otro sitio», 33 son `quitado` (texto de la capa nativa que el escaneo no trae) y 25 `agregado`. El techo de H1 es ~23 %, el
de H2 ~20 % más (pero los trazados mayores incluyen los marcos de tablas, donde está el texto de verdad). 54 de 60 páginas tienen imagen
y 30 tienen trazados grandes.

## H1: cajas de imagen de la ingesta nativa (CONFIRMADA)
Implementada: `PaginaCruda.cajas_imagen` → `Pagina.diagnostico["cajas_imagen"]` (fracciones de página; sin cambio de `tipos.py`);
`comparar_documentos` baja a `incierto` (`detalle["motivo"] = "texto_de_imagen"`) el agregado/quitado/modificado/cifra/movido de ≤ 14
palabras que el OCR lee dentro de una caja (holgura 1 %) y donde la capa nativa no tiene texto (guarda 0.4 %). `LEGERE_COMPARAR_IMAGENES`
(0 = apagado), `LEGERE_COMPARAR_IMAGENES_MAX`.

Afinado en el conjunto 1 (post-filtros sobre la comparación, `comparar_variantes.py`; falsos/pág contra la base y aciertos/pág,
edición contra escaneo):

| variante | Δ falsos/pág | Δ aciertos/pág |
|---|---|---|
| imagen, cualquier largo | −0.37 [−0.55,−0.20] | **−0.10 [−0.18,−0.03]** |
| imagen, ≤ 10 palabras | −0.22 [−0.38,−0.10] | 0 |
| **imagen, ≤ 14 palabras** | **−0.32 [−0.52,−0.15]** | **0 (exacto)** |
| imagen, ≤ 20 | −0.35 [−0.55,−0.18] | −0.02 [−0.05,0] |
| imagen, ≤ 30 | −0.38 [−0.60,−0.20] | −0.07 [−0.13,−0.02] |

Sin tope de largo se pierden ediciones: la nota agregada al pie del banco cae sobre imágenes del pie en 6 páginas (16–45 palabras); lo
que un logo o una dirección dicen es más corto. El tope de 14 es un ajuste a ESTE banco; el costo conocido es que un agregado corto que
cae justo sobre una imagen queda `incierto` (se sigue informando, no se pierde).

## H2: trazados vectoriales densos (REFUTADA)
Sumar los trazados (>1.5 % de página) a las imágenes, con tope 14: −0.38 falsos/pág pero **−0.07 aciertos/pág [−0.13,−0.02]**; solo los
trazados sin texto nativo dentro: −0.52 con −0.15 aciertos (sin tope). Gana ~0.06 falsos extra a costa de recall significativo: un marco
de tabla o un recuadro contiene texto de verdad. No se adopta.

## H3: texto aislado dentro de `image`/`chart` del layout, escaneo sin par nativo (NO PROBADA)
El banco no tiene escaneo contra escaneo con falsos de imagen medibles sin etiquetas (los 1.13 falsos/pág de escaneo contra escaneo son
ruido de OCR, no de imagen: `modificado` y `quitado`). Sin verdad no hay medida; queda para cuando haya un banco etiquetado.

## Idea propia: tinta del escaneo (ADOPTADA como parte de `Legere.comparar`)
Tras H1, lo que más queda es `quitado` de 1–2 palabras con cifras en el cuerpo (27 de 124): texto de la capa nativa que el OCR del
escaneo no leyó. Un texto de verdad quitado deja el sitio en blanco; uno no leído deja la tinta. Medido sobre el render del escaneo, la
tinta del escaneo dividida por la de la capa nativa en la misma caja: ediciones quitadas, **0** en 33 de 39 (los 6 restantes 0.01–1.04);
falsos, **≥ 0.47 en 81 de 85**. Umbral 0.30.

Implementada: `comparar_documentos(..., tinta=)` (un invocable) y `TintaArchivos(ruta_a, ruta_b)`, que `Legere.comparar` arma solo con
archivos (no con `Documento` ni JSON); renders con la ingesta de siempre (límites de píxeles incluidos). `quitado` si la nativa es A,
`agregado` si es B; `detalle["motivo"] = "tinta_sin_leer"`; `LEGERE_COMPARAR_TINTA` (0 = apagado). Costo: +28 ms por par de páginas
(con carga), contra segundos de OCR por página.

## Resultado final (biblioteca real, `COMPARAR_FP_TINTA=1` mide con la tinta)
Falsos por página y recall, contra la base (nada activado). v1 = imágenes; v2 = imágenes + tinta.

| conjunto / par | base | v1 | v2 |
|---|---|---|---|
| **1 (ajuste)** edición vs escaneo: falsos/pág Δ | | −0.32 [−0.52,−0.17] | **−0.97 [−1.58,−0.47]** |
| 1: recall / precisión | 0.841 / 0.629 | 0.841 / 0.668 | 0.841 / **0.764** |
| 1: nativo vs escaneo sin cambios, falsos/pág | 2.37 [1.55,3.35] | 2.07 | **1.42 [0.93,2.02]** |
| **2 (confirmación)** edición vs escaneo: Δ | | −0.22 [−0.35,−0.10] | **−0.83 [−1.38,−0.42]** |
| 2: recall / precisión | 0.815 / 0.636 | 0.815 / 0.663 | 0.807 / **0.753** |
| 2: Δ aciertos/pág (v2) | | 0 | −0.03 [−0.08,0] (no significativo) |
| 2: nativo vs escaneo sin cambios, falsos/pág | 2.15 [1.45,3.03] | 1.87 | **1.25 [0.80,1.78]** |
| escaneo vs escaneo, sintéticas, benignas (conjunto 1) | sin cambio | sin cambio | sin cambio |

Por mitades del conjunto 1 (ajuste/confirmación del banco anterior) la mejora de H1 es significativa en ambas (−0.40 [−0.77,−0.13] y
−0.23 [−0.40,−0.10]).

## Veredicto
- **H1 (imágenes, tope 14 palabras): por defecto.** Baja significativa de falsos en dos conjuntos, recall sin cambio, costo nulo
  (la caja sale de un recorrido de objetos que la ingesta ya hace).
- **Tinta: por defecto en `Legere.comparar` con archivos.** La mayor baja (−0.8 a −1.0 falsos/pág, IC95 lejos de 0), precisión 0.63 → 0.75–0.76.
  Pérdida de recall no significativa (−0.03/pág en el conjunto 2; 0 en el 1). Se apaga con `LEGERE_COMPARAR_TINTA=0`.
- H2 refutada; H3 sin banco. El equipo decide si deja ambas por defecto: ninguna toca los bancos de lectura (GT, XFUND, 13 casos, tablas),
  solo `comparar`.
- Quedan ~1.3–1.4 falsos/pág: `modificado` de 1–2 palabras (OCR leyó otra palabra), `movido` y los `agregado` de 9+ palabras en la banda
  superior/inferior (direcciones largas en imagen, más largas que el tope).

## Reproducir
```
export LEGERE_CORPUS_REAL='carpeta;carpeta' COMPARAR_FP_SEMILLA=140000
python benchmark/expediente/comparar_fp.py gen --salida D2 --reales 60 --sinteticas 0 --benignas 0
python benchmark/expediente/comparar_fp.py ocr --raiz . --datos D2        # bajo benchmark/con_tope.py --gb 8
LEGERE_COMPARAR_IMAGENES=0 LEGERE_COMPARAR_TINTA=0 python benchmark/expediente/comparar_fp.py medir --raiz . --datos D2 --salida base.json
COMPARAR_FP_TINTA=1 python benchmark/expediente/comparar_fp.py medir --raiz . --datos D2 --salida tinta.json
python benchmark/expediente/comparar_fp.py stats base.json tinta.json
python benchmark/expediente/comparar_fp_geom.py e0 --datos D --raiz .
```
Nota: la base debe medirse con `LEGERE_COMPARAR_IMAGENES=0` (H1 va por defecto); la tinta solo actúa con `COMPARAR_FP_TINTA=1` en el banco.
Pico de memoria del OCR del banco: 1.3–1.6 GB.
