# Tablas del Word: tabla de tres reglas y tabla de filas sombreadas (23-oct-2026)

Cubre: rejilla de tres reglas y tabla sombreada entera. Las negritas falsas quedan anotadas como límite.

## 1. Tabla de tres reglas fundida en una fila
Causa (medida en la segunda tabla de `pdf3` p.3): entre la regla del encabezado y la de abajo no hay reglas
verticales ni horizontales; `construir_tablas` daba UNA celda de colspan 4 con las 24 lineas, y el nivel 3 (SLANet) leia 2x4.
Arreglo: `estructura_tabla._partir_bandas_sin_reglas`. Una celda ancha (colspan >= 2, una fila) se parte en
filas y columnas si: el texto cae en >= 2 columnas, ninguna palabra cruza una frontera, cada frontera esta en un canal
vertical libre (>= 0.6 alturas) y los renglones se alinean (frontera de fila solo si >= 2 columnas tienen texto a ambos lados;
un renglon envuelto de UNA columna se pega a su fila). `LEGERE_TABLAS_TRES_REGLAS=0` lo apaga
(no confundir con `LEGERE_TABLAS_BANDAS`, de SLANet). Resultado en esa tabla: 2x4 -> 7x4, una fila por renglon, la celda
que envuelve queda en su fila.

Medido: cell-F1 global 0.9939 (igual); corpus real (326 tablas, 17+520 paginas): 0 cambian de filas, 0 cambian de
`dudosa` (`benchmark/tablas/bandas_real.py` (no publicado)); banco de salidas Word (74 paginas): identico con la funcion sola.

## 2. Tabla de filas sombreadas partida en recorte + texto
Causa: la rejilla de lineas (ahora 14x4, correcta) chocaba con SLANet (23x4); en la discrepancia ganan las lineas
pero la tabla salia `dudosa=True`, el Word no escribe tablas dudosas, asi que su caja no excluia a la figura
«grafico» del layout (67,1797 a 1605,2117) que recortaba encabezado y 5 filas; el resto salia como texto suelto.
Arreglo: (a) `consenso._banda_virtual_firme`: una rejilla de lineas con filas partidas por el texto que ajusta al
OCR >= 0.9 (aqui 0.979) no es dudosa; (b) relleno de celda: `CeldaDoc.fondo` (color dominante de la celda frente al
papel de la pagina, solo fondos claros) y `w:shd` en `word_tablas`. Resultado: la tabla sale entera, tecleada, con
sombreado alterno.

Medido (banco de salidas Word, antes -> despues): prueba pos_med_pt 3.771 -> 3.757, renglones_distintos 12.74 -> 12.74;
verdad prueba 2.929 -> 2.813, renglones_distintos 13.53 -> 9.54; ajuste 4.045 -> 3.939; perdidas/inventadas/solapes
iguales o menores; tinta_iou +-0.003. cell-F1 0.9939. Suite rapida 3797 passed.

## Reproducir
`LEGERE_REGLAS_CACHE=... python -I -X utf8 benchmark/tablas/bandas_real.py --salida s.json` (no publicado);
`python benchmark/tablas/medir.py`; banco: `benchmark/banco_salidas/LEEME.md`.
