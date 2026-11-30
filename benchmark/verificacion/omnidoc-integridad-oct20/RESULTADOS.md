# Integridad de la medición en OmniDocBench (20-oct-2026)

**Alcance:** mecanismo confirmado, arreglo y prueba, auditoría en serie de las cifras publicadas e informe.

## Veredicto
- **Mecanismo 1 (confirmado): carpeta compartida.** Dos evaluaciones simultáneas con el arnés anterior: la segunda
  devolvió las métricas de la primera. Con 5 páginas A y 5 páginas B por separado: A = texto 0.1826 / orden 0.3339 /
  TEDS 38.2; B = 0.3117 / 0.4129 / 49.9. Lanzadas a la vez (B ocho segundos después): A bien, **B = 0.1826 / 0.3339 /
  38.2, es decir, las de A**. Con el arreglo, la misma prueba da a B las suyas (0.3117).
- **Mecanismo 2 (nuevo, explica la dispersión del TEDS): tope de 120 s por par de tablas.** El evaluador puntúa 0 a un
  par de tablas si el TEDS tarda más de 120 s, y lo hace en silencio. Con el máquina con carga (8 procesos, prioridad baja)
  pasa. `tablas_pagina/evaluar.py` ya lo apagaba (`timeout_sec: 0`); `medir.py` no. Pruebas: el mismo Markdown de
  `reg_base` en prueba (texto 0.0746, orden 0.1899) quedó guardado con TEDS **47.7, 59.1, 61.1, 61.3 y 63.8**; y mi
  primera corrida del arnés ya aislado dio TEDS 44.0 a un Markdown idéntico al que dio 63.8 con el tope apagado. La
  carpeta compartida del evaluador guardaba 58 archivos `teds_timeout`.
- **Ninguna cifra publicada cambia de veredicto.** Las cifras auditadas se reproducen. Las únicas contaminadas son
  cifras guardadas que no se publican como titular (más abajo).

## Arreglo
- `benchmark/externos/evaluador_aislado.py`: cada evaluación copia el evaluador a una carpeta temporal propia (25 MB, sin
  `result/` ni `logs/`), escribe ahí su ground truth y su config, lee SOLO `<carpeta_pred>_quick_match_metric_result.json`
  (nombre exacto; error si falta) y borra la copia al terminar, también si falla. La carpeta de predicciones por defecto
  es `<etiqueta>_<pid>`. Cuenta los `teds_timeout` de su corrida en `m["__teds_timeouts__"]`.
- Aplicado a `markdown/medir.py`, `tablas_pagina/evaluar.py` y `oraculo.py`, `externos/correr.py` y
  `formulas/e2e_omnidoc.py`. `medir.py` y `correr.py` llevan `timeout_sec: 0` en tablas, y `medir.py` avisa si hubo
  agotamientos. `markdown/brecha.py` ya no trae la ruta interna por defecto de `--md-legere` (obligatoria en
  `descomponer`) ni la del evaluador.
- Las carpetas de predicciones de `correr.py` y `e2e_omnidoc.py` siguen con nombre de etiqueta a propósito (`correr.py`
  las reanuda); lo que se aisló allí es el evaluador.
- Prueba: `tests/test_evaluador_aislado.py` (6): nombre único por pid, métricas por nombre exacto, dos evaluaciones
  anidadas no se mezclan (evaluador falso), la fuente no se toca, la copia se borra aunque falle, conteo de agotamientos.
- Variantes nuevas, para repetir lo anterior al cambio de defecto: `reg_inline_region`, `est_solo_reg_region`.

## Auditoría en serie (con el arreglo; una evaluación a la vez; caché `_v3` y cachés de tablas ya existentes)
Los TEDS de Markdown de prueba salieron de una segunda pasada con `timeout_sec: 0`; los de ajuste ya corrieron con él.
Diferencias con `pareado.py` (bootstrap pareado de 10 000, IC95).

| Cifra | Dónde se publica | Publicada | En serie | ¿Cambia el veredicto? |
|---|---|---|---|---|
| Layout V3, texto, prueba | comparativa B.1 | −0.088 [−0.118, −0.060] | −0.0879 [−0.1183, −0.0601] | No |
| Layout V3, texto, ajuste | igual | −0.091 | −0.0905 [−0.1191, −0.0644] | No |
| Layout V3, orden, prueba / ajuste | igual | −0.052 / −0.048 | −0.0517 [−0.0794, −0.0244] / −0.0483 [−0.0852, −0.0115] | No |
| textofor, texto prueba | comparativa C.2 | 0.0746 → 0.0598 (−0.0148 [−0.0224, −0.0082]) | 0.0746 → 0.0598 (−0.0148 [−0.0222, −0.0082]) | No |
| textofor, texto ajuste | igual | 0.0830 → 0.0730 (−0.0100 [−0.0170, −0.0042]) | 0.0830 → 0.0730 (−0.0100 [−0.0170, −0.0042]) | No |
| textofor, orden prueba / ajuste | igual | −0.0058 / −0.0088 | −0.0058 [−0.0105, −0.0019] / −0.0088 [−0.0178, −0.0019] | No |
| Bandas (G0), TEDS prueba | comparativa fila 64 | 67.7 (63.8 sin bandas) | 67.74 (63.80); pareado +3.09 [+0.55, +6.55] | No |
| Bandas2 (G5), TEDS prueba | igual | 67.1 | 67.10 (caché regenerada con el defecto actual); pareado frente a sin bandas +2.53 [+0.08, +5.98] | No (en el borde: la publicada decía [0.00, +5.93]) |
| Bandas2, TEDS ajuste | comparativa C.1 | 67.2 (sin bandas) | sin bandas 67.19; G5 67.52; G0 67.86 | No |
| Consenso `LEGERE_TABLAS_CONSENSO_MIN=60` | comparativa C.1 | +3.65 [+0.74, +7.84], 58 tablas | +3.65 [+0.74, +7.73] (prueba 67.74 → 68.74; ajuste 67.86 → 79.10) | No |
| Paddle, texto / TEDS, prueba | comparativa A.1, D.1 | 0.091 / 47.7 | 0.0909 / 47.7 (orden 0.2356, TEDS-estr. 58.2) | No |
| Paddle, texto / TEDS, ajuste | comparativa D.1 | 0.078 / 69.0 | 0.0779 / 69.02 | No |
| Legere (fila resumen 75/76), prueba | comparativa | 0.060 / 0.184, TEDS 63.8 | 0.0598 / 0.1841, TEDS 63.8 | No |
| Legere, ajuste (mismo bloque) | comparativa D.1 | 0.073 / 0.203, TEDS 67.2 | 0.0730 / 0.2026, TEDS 67.19 | No |
| Legere regiones de V3 (el cambio), prueba / ajuste | comparativa D.1 | 0.075 / 0.190; 0.083 / 0.211 | 0.0746 / 0.1899; 0.0830 / 0.2114 | No |

## Cifras guardadas que sí estaban contaminadas (no son titulares)
- `markdown/resultados/`: el TEDS de `reg_base` prueba (47.7, 59.1, 61.1, 61.3) y `legere_reg_base_prueba` (34.8, con
  texto 0.0961, que no corresponde a ese Markdown). Los valores que llegaron a las docs (63.8) son los buenos.
- `tablas_pagina/resultados/off_prueba.json` (63.8) y `off_ajuste.json` (67.52), caché `off` (consenso apagado): en serie
  62.84 y 78.29. No aparecen en las docs; la comparación `on` frente a `min60` no las usa.
- Todo TEDS de `medir.py` anterior a este arreglo, con la máquina cargada, debe leerse como cota inferior.

## Hallazgo de deriva (no es de medición)
Con el código actual `est_solo_reg` y `reg_base` ya incluyen `inline="texto"`: en prueba `est_solo_reg` da 0.0590 (no
0.0738) y su efecto frente a `est_nada` es −0.1027 [−0.1321, −0.0764] (ajuste −0.1005 [−0.1288, −0.0756]); orden −0.058
y −0.057. La cifra −0.088 de la comparativa es la del defecto anterior; hoy se repite con `est_solo_reg_region`.

## Límites
- Las salidas de Paddle seguían en la carpeta de predicciones (191 páginas): se usaron, no hubo que regenerarlas.
- La caché de bandas2 (`g3`) no existía; se regeneró con `banco.py correr` y el defecto actual (G5 = G3 en este banco).
- En la primera pasada de Markdown prueba el TEDS salió contaminado (`reg_base` 54.7, `reg_inline_texto` 44.0) porque
  `timeout_sec: 0` se añadió a mitad de la cola; se repitieron `reg_inline_texto` y Paddle (63.8 y 47.7). El texto y el
  orden no usan ese tope y no se ven afectados.
- El IC es un bootstrap propio de semilla fija; difiere en el segundo o tercer decimal del publicado.

## Reproducir
```
# cada comando usa su propia copia del evaluador (LEGERE_OMNI_SRC = copia limpia de omnieval_src)
LEGERE_MD_CACHE=_v3 python -I -X utf8 benchmark/markdown/medir.py legere --variante est_solo_reg_region --particion prueba --etiqueta X
python -I benchmark/verificacion/omnidoc-integridad-oct20/pareado.py pagina RESULT_A RESULT_B text_block   # no publicado
python -I benchmark/verificacion/omnidoc-integridad-oct20/pareado.py tabla A.json B.json [C.json D.json]   # no publicado
```
