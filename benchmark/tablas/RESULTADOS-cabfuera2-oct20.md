# cabfuera2: titulo hecho de palabras de la cabecera (20-oct-2026)

Variantes H1, H1pos, H5 y H4 (explicadas abajo); veredicto: **H1 (`cabcol`) por defecto**.

Agujero (union3-oct20): `cabfuera` aceptaba un titulo encima de la 2.a tabla hecho solo de palabras de la cabecera de la 1.a.
Base en el banco nuevo (14 por tipo x limpio/degradado = 28 lecturas por tipo, semilla 50000): `titcab_c` 23/28.

## Variantes (`LEGERE_UNION_EXTRA`, se suman a `marcas,cabfuera`)

- `cabcol` (H1): cada renglon candidato debe cortar en x (tol 0.02) las columnas de las celdas de `cabeza.filas[0]` cuyas palabras trae. Sin fronteras utiles, comportamiento anterior.
- `cabpos`: ademas, la posicion estimada de cada palabra en el renglon cae sobre su columna.
- `cabuno` (H5): un solo candidato debe abarcar >= 0.6 del ancho de la tabla.
- `cabhueco` (H4): hueco con la tabla <= 0.8 alto de renglon.

## Resultados (diferencias pareadas por documento contra la base, IC95 bootstrap)

| Brazo | titcab_c | titcab_corto_c | nuevo: falsas | nuevo: recall dif | otros 5 bancos |
|---|---|---|---|---|---|
| ninguno | 0/28 | 0/28 | 8/392 | -0.036 [-0.071, -0.009] | |
| base | 23/28 | 1/28 | 35/392 | | |
| **H1** | **0/28** | 0/28 | 11/392 | 0.000 [0, 0] | recall y falsas identicos (u2 263/324 y 0/72; aj 34/35; cf 28/29; ad 10/44; casa 32/32) |
| H1pos | 0/28 | 0/28 | 11/392 | -0.009 [-0.027, 0.000] | identicos |
| H1+H5 | 0/28 | 0/28 | 11/392 | 0.000 | identicos |
| H5 solo | 0/28 | 1/28 | 12/392 | 0.000 | |
| H4 solo | 16/28 | 1/28 | 28/392 | 0.000 | |

Ningun otro tipo adversario cambia con H1 (lote_nde_c 3, grupo_of_c 2, tabla_nde_c 1, cont_abrev_c 5, run_igual_c 14, resto 0, iguales a la base).
H5 solo tambien cierra titcab_c (el titulo es un renglon corto) pero deja 1/28 en el corto; H4 solo es insuficiente (16/28). H1pos pierde 1 positivo sin
ganar nada. Limite de H1: un titulo tan ancho que cruce todas las columnas pasa la extension; `cabpos` lo atrapa (test) pero cuesta recall
en el banco, por eso queda opt-in.

Reales (semilla 50001, 10 PDF, 19 fronteras, ventana 4): 0 uniones en la base y en ambos brazos, 0 cambios. Sin informacion (no hubo tablas partidas); solo conteos.

## Reproducir

    generar2.py DIR 14 50000; ocr.py (union2-oct20) sobre DIR   # no publicado
    PYTHONPATH=<wt> python -X utf8 benchmark/verificacion/cabfuera2-oct20/verif.py DATOS2 DATOSAJENOS CASA DIR salida.json   # no publicado

Suite rapida: 2417 passed, 17 skipped. Pruebas: `tests/test_union_marcas_cabfuera.py` (titulo vs cabecera partida, sin fronteras, cabpos, cabuno).
