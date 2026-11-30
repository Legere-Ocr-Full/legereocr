# Verificación independiente de la mejora (20-oct-2026)

**Alcance: 5 comprobaciones.** Veredicto: **CONFIRMADO con un reparo corregido** (el perfil `auto` que resuelve a `minimo` también
pedía las regiones; arreglado con test). Verificación independiente; el «antes» es la versión previa en su propia copia de trabajo.

## 1. IC95 pareado (bootstrap por página, 10 000 réplicas), est_solo_reg - est_nada

Mismo caché de OCR (`_v3`), evaluador oficial, crudos por página re-generados (no se usaron los del autor). Negativo = mejora.

| Partición | Métrica | n págs | Sin regiones | Con regiones | Diferencia media | IC95 | Signif. |
|---|---|---|---|---|---|---|---|
| prueba | texto ED | 126 | 0.1617 | 0.0738 | -0.0879 | [-0.1183, -0.0601] | sí |
| prueba | orden ED | 128 | 0.2451 | 0.1934 | -0.0517 | [-0.0794, -0.0244] | sí |
| ajuste | texto ED | 58 | 0.1735 | 0.0830 | -0.0905 | [-0.1191, -0.0644] | sí |
| ajuste | orden ED | 61 | 0.2632 | 0.2149 | -0.0483 | [-0.0852, -0.0115] | sí |

(`n` = páginas con esa métrica en ambos lados.) Las cifras del autor se reproducen (0.1617/0.0738 y 0.2451/0.1934 en prueba).
La ganancia se replica en ajuste, donde el autor no la reportó.

## 2. Peor caso

| Partición | Métrica | Empeoran | Mejoran | Empeoran > 0.1 | Peor página | Media de las que empeoran |
|---|---|---|---|---|---|---|
| prueba | texto | 26/126 | 78 | 5 | +0.217 | +0.054 |
| prueba | orden | 14/128 | 38 | 8 | +0.462 | +0.155 |
| ajuste | texto | 7/58 | 47 | 0 | +0.093 | +0.041 |
| ajuste | orden | 8/61 | 25 | 5 | +0.500 | +0.159 |

Por categoría de OmniDocBench (cambio medio de texto; páginas que empeoran): TODAS las categorías mejoran en media, en
ambas particiones. La que más páginas empeora es `exam_paper`: texto 6/18 en prueba y 5/6 en ajuste, orden 4/19 y 4/6
(en media aun así mejora: -0.077 / -0.034 de texto). `newspaper` empeora el orden en 4/22 y 2/17 (mejora media pequeña,
-0.014 / -0.045). Las páginas que empeoran tienen más regiones (mediana 35-58 frente a 18-24) y más fórmulas de bloque
(mediana 1-2 frente a 0).

**Compuertas probadas** (apagar las regiones por página según rasgos de las regiones; umbral mirado en ajuste, confirmado en
prueba): nº de fórmulas >= 1/2/3/5, nº de regiones >= 40/50/60/80, nº de líneas >= 150/200/250. TODAS empeoran la media
en las dos particiones (p. ej. regiones >= 50: texto -0.073 / orden -0.040 en ajuste frente a -0.0905 / -0.0483 sin compuerta;
fórmulas >= 2 en prueba: -0.067 / -0.030 frente a -0.088 / -0.052). Techo de cualquier compuerta (oráculo por página):
texto -0.0905 a -0.0955 (+0.005) y orden -0.0483 a -0.0692 (+0.021) en ajuste; en prueba +0.011 y +0.017. Poco que ganar y
los rasgos simples no lo capturan: **compuerta refutada; se mantiene el defecto sin compuerta**.

## 3. Bit-identidad de las demás salidas (version previa frente a la version con el cambio)

4 fixtures sintéticos (imagen con texto y número de contrato `202600000926`; imagen con tabla rulada; PDF escaneado de la
primera; PDF nativo de 2 páginas), perfil auto, modelos reales, cada árbol cargado por `PYTHONPATH` (comprobado con
`legereocr.__file__`). `legere ocr --json`, `pdf`, `word`, `excel` y `Legere().analizar()` (sin `regiones=True`):
**idénticos** salvo los tiempos medidos (`tiempo_ms` y el desglose por etapa, que varían entre dos corridas de cualquier
código). Word/Excel: mismas entradas del zip con el mismo hash (salvo `docProps`); PDF: mismo contenido por página.
Con `legere markdown`: cambia a propósito (aparecen `# título` y párrafos por región); con `estructura` en la página simple
sale igual.

## 4. Modos de fallo (`markdown` y `estructura`, antes y después)

| Caso | Resultado |
|---|---|
| Sin `pp_doclayoutv3.onnx` (carpeta de modelos sin él) | código 0, stdout y stderr idénticos al padre, sin aviso |
| `--perfil minimo` | idéntico al padre |
| `LEGERE_MD_REGIONES=0` | idéntico al padre |
| Imagen en blanco 1240x1754 | idéntica al padre |
| Imagen de 1 px | idéntica al padre (`estructura` y `markdown`) |

Sin ruptura ni aviso de más.

## 5. Revisión del diff: defecto hallado y corregido

- **Defecto (pequeño, corregido):** `_perfil_con_regiones` solo excluía el nombre literal `minimo`; con `--perfil auto`
  (el defecto) en un equipo modesto, donde `auto` resuelve a `minimo`, pedía igualmente las regiones y pagaba la pasada de la red,
  contra lo que dice el docstring y el informe del autor. Ahora `auto` se resuelve con `_elegir_base(detectar_hardware())`.
  Test nuevo `test_auto_que_resuelve_a_minimo_no_pide_regiones` (3 casos).
- Sin más defectos: `analizar(regiones=True)` fuerza las regiones aunque el perfil sea `minimo` (explícito, intencionado);
  la rama de trabajo de `_analizar` ya existía para `--tablas`; sin el modelo `layout_v3.disponible()` devuelve falso y la
  página queda sin regiones.
- Límite del alcance: no se midieron GT 172 ni XFUND (no cambian: el OCR sale del mismo pipeline y la comparación 3 lo confirma
  bit a bit), ni tiempos (máquina con carga). Fixtures de la comparación 3 son pocos (4); lo que cubre la afirmación es que el
  único cambio de código fuera de markdown/estructura es un parámetro opcional con valor por defecto falso.

## Reproducir

```
# por cada variante y partición (LEGERE_OMNI_BASE, LEGERE_OMNI_SRC y LEGERE_MD_CACHE=_v3 definidos como en el informe del autor)
python -I -X utf8 benchmark/markdown/medir.py legere --variante est_nada|est_solo_reg --particion prueba|ajuste --etiqueta ver_<variante>_<particion>
python -I -X utf8 benchmark/layout/verificar_pareado.py CARPETA_RESULTADOS_OMNI salida.json
```
Suite `pytest -q -m "not slow"` en el copia de trabajo: 2170 passed, 16 skipped, 97 deselected.
