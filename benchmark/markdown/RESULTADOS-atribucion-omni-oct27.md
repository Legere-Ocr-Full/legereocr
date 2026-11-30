# Atribución de la caída del texto en OmniDocBench Markdown (`reg_base`, 23-oct -> 26-oct) - 27-oct-2026

Alcance: las 4 páginas con |Δ| > 0.05 y las 5 tablas con cambio de TEDS sin atribuir (§7, atribuidas a 3 cambios). La tabla del Times UK (+0.049) no se bisecó (ver §7).

## 1. Qué se midió
Error de texto por página (evaluador oficial, `text_block_per_page_edit`) de `reg_base` sobre las dos cachés: `omg_reg_base_*`
(caché `cache_md_v3`, 18-oct) y `rem_reg_base_*` (caché `cache_md_rem`, 26-oct). Misma lista de páginas en ambas (58 ajuste +
126 prueba con texto; 0 páginas solo en una). Hipótesis 3 (artefacto) descartada: re-renderizar AMBAS cachés con el código
actual de `variantes.reg_base` y re-evaluarlas reproduce las cifras de cada página al dígito (el Markdown no cambió; cambió el OCR).
Además, correr la versión del 18-oct (V1) sobre las páginas reproduce la caché v3 (misma rotación y mismo número de líneas) y
la última versión reproduce la caché rem.

## 2. Descomposición: 4 páginas de 184
| id (OmniDocBench) | fuente | partición | texto v3 -> rem | Δ | causa | versión |
|---|---|---|---|---|---|---|
| `book_zh_CNASGL0092018_extracted_page_69` | book | ajuste | 0.840 -> 0.040 | -0.800 | página china (etiquetada «english») leída con el rec latino -> sale basura; con idioma automático (compuerta 1.2 -> 1.4) se lee con el rec CJK | V2  |
| `scihub_j.1528-1167.2008.01552.x.pdf_3.jpg` | academic_literature | ajuste | 0.707 -> 0.012 | -0.695 | página vertical con una tabla impresa de lado: se giraba TODA la página 90°; la compuerta de masa del giro lateral ya no gira | V3  |
| `book_en_A.Concise.Introduction.to.Linear.Algebra..._page_065.png` | book | prueba | 0.602 -> 0.000 | -0.602 | página derecha con matrices girada 270° por error; misma compuerta de masa | V3  |
| `newspaper_Chicago Tribune_0801@magazinesclubnew_page_015.png` | newspaper | ajuste | 0.436 -> 0.360 | -0.076 | preprocesado crudo: viñeta con perfil radial y piso de borde (`crudopre` 5.ª vuelta) | V4 |

Vista de las páginas: las dos giradas son visiblemente derechas (una con tabla lateral, otra con matrices) y el Markdown v3 es
texto sin sentido («3 6 3 6 3 6…»); en la china el v3 pierde casi todo el chino y el rem lo lee. Sin texto inventado nuevo en las 4.

Media de texto (omg -> rem) quitando páginas:

| partición | todas | sin la china | sin las 2 giradas | sin china y giradas | sin las 4 |
|---|---|---|---|---|---|
| ajuste (58) | 0.0730 -> 0.0463 | 0.0595 -> 0.0464 | 0.0624 -> 0.0471 | 0.0482 -> 0.0473 | 0.0411 -> 0.0415 |
| prueba (126) | 0.0598 -> 0.0545 | igual | 0.0555 -> 0.0549 | 0.0555 -> 0.0549 | 0.0558 -> 0.0552 |

Las otras 54 páginas de ajuste y 124 de prueba NO cambian (0.0411 -> 0.0415 y 0.0558 -> 0.0552, dentro del ruido). Todo el 0.073 -> 0.046
son 3 páginas.

## 3. Hipótesis
1. **Fallo grueso arreglado: CONFIRMADA** (3 de 4 páginas). Cambios por defecto reales, que generalizan: V3 se verificó con GT
   674 -> 688/688 y OmniDocBench 756 -> 759/764, ninguna peor; el idioma 1.4 se verificó con 1272 páginas nuevas (11/13 CJK de la banda
   ganan, las 15 latinas las rechaza la verificación).
2. **Afinado a páginas de ajuste: PARCIAL.** El umbral 1.2 -> 1.4 se eligió mirando justo la página china de ajuste (G3 = 1.31, ver
   `benchmark/formulas/RESULTADOS-textofor2-oct21.md`): su caída 0.840 -> 0.040 es un efecto de UNA página escogida; la regla vale
   (verificada aparte), pero ese punto de ajuste no demuestra generalización. Las dos reglas de orientación no se afinaron en ellas.
   La página china tiene etiqueta `language: english` en OmniDocBench: es un error de etiqueta del banco.
3. **Artefacto: DESCARTADA** (véase §1).

## 4. TEDS (dato aparte)
Ajuste 0.672 -> 0.810 (15 tablas): 3 tablas explican todo (+0.78, +0.61, +0.64; una es la de la página girada `scihub`, atribuida
a V3). Prueba 0.638 -> 0.672 (43 tablas): 3 tablas (+0.22, +0.52, +0.68). Las 5 tablas restantes se atribuyeron en §7.

## 5. Veredicto
- **¿El número de prueba es publicable tal cual?** Sí, con la lectura honesta: 0.0598 -> 0.0545 es casi todo UNA página (la de
  matrices girada, -0.0048 de los -0.0053). Es una mejora real y por defecto, pero el «mejora de ajuste 0.073 -> 0.046» NO debe
  presentarse como mejora general del texto: sin 3-4 páginas el texto no se movió.
- **Mejora que solo vale para ajuste:** la compuerta de idioma 1.4 (página china etiquetada como inglés); no mueve prueba. En
  banco con idioma latino real es neutra por diseño.
- No se tocó código del producto.

## 6. Reproducir
Páginas por partición con `benchmark/markdown/resultados/{omg,rem}_reg_base_*` y los `text_block_per_page_edit` que deja el evaluador
(`medir.py` copia `result/`); bisección: correr `Legere('maximo').analizar(imagen, tablas=True)` en la versión indicada y puntuar el Markdown de `variantes.reg_base` con `evaluador_aislado.correr`, bajo `benchmark/con_tope.py --gb 6`.
Puntos de corte: p. china V5 (mal) -> V2 (bien); giradas V6 (mal) -> V3 (bien); periódico V7... ->
V8 (mal) -> V4 (bien).

## 7. Las 5 tablas restantes (27-oct)
Método: el de §6, con las 6 páginas a la vez. En cada versión de la serie principal (700, V1 -> la última) se corre
`Legere('maximo').analizar(imagen, tablas=True)` en una copia de trabajo desacoplada, se renderiza con la `variantes.reg_base` de la última versión (así solo cambia
el OCR/tablas) y se puntúa TEDS por tabla con el evaluador oficial; bisección sobre el salto de TEDS > 0.05 y, para los dos saltos de fusión
encontrados, se bajó a los cambios fusionados. Los extremos reproducen las cachés (V1 = v3; última = rem) al dígito.

| página (partición) | tabla | TEDS antes -> después | cambio | qué hace | ¿general o caso particular? |
|---|---|---|---|---|---|
| `page-14a6b411` (ajuste, artículo de dos columnas) | tabla de resultados, GT 42 filas | 0.007 -> 0.619 (estructura 0.034 -> 0.785) | V9 (línea tablas-salidas, fusión V10) | sin consenso entre motores se elige la rejilla que mejor ajusta al OCR (F1) | general: antes salía una tabla de 2 filas con todo el texto revuelto en una celda; ahora 35 filas x 13 columnas con las cifras en su sitio |
| `newspaper_2a6b4fa0...` (ajuste, Federal Register) | segunda tabla (Tabla 13) | 0.136 -> 0.914 (estructura 0.188 -> 1.0) | V9 (idem) | idem | general: antes 3 filas x 4 columnas con cifras pegadas; ahora 9 filas x 7 y el contenido de la tabla de verdad |
| `page-f3e750d8` (prueba, tabla de 82 filas) | 1 tabla alta | 0.057 -> 0.739 | V11 (mejora de tablas altas, fusión V12) | tablas altas por bandas (`LEGERE_TABLAS_BANDAS`) | general para tablas altas: de 8 filas revueltas a 82 x 8; en la lectura quedan restos (una etiqueta de grupo «junit repla» filtrada a una celda) |
| `newspaper_The Wall Street Journal` (prueba, índices de empresas) | tabla de 29 filas x 2 columnas | 0.000 -> 0.521 | V13 (misma mejora; compuerta «faltan filas por leer» + aceptación por densidad de celdas) | aparece una tabla de 30 filas donde antes no había ninguna que casara | caso particular de periódico en columnas: las otras 3 tablas de la página no cambian |
| `magazine_TheEconomist` (prueba, indicadores) | tabla grande, GT 45 filas x 13 | 0.673 -> 0.891 (0.896 en la última versión) | V13 (idem) | la tabla alta se lee por bandas: 47 filas x 13 columnas en vez de 33 x 13 | general para tablas altas (+0.005 posterior sin atribuir, bajo el umbral) |

Notas:
- V11 es un cambio provisional pero lleva la lógica de bandas; V13 agrega la compuerta y la deja por defecto. La página V14 ya
  sube con el provisional (V15, la fusión de techo, da lo mismo que la última versión en las tres páginas altas salvo la WSJ y la Economist).
- Atribución de V12 y V10: los saltos están en estas fusiones (la versión previa sin el salto, la fusionada con él); se comprobó el
  cambio que lo introduce evaluando cada uno (V16 no cambia, V11 sí; V9 ya da el valor final).
- Vistas (panel imagen | verdad | antes | después, 5 páginas): sin texto inventado en las tablas nuevas; las cifras están en las celdas de la
  verdad. Falla visible: en el artículo V17 faltan 7 de las 42 filas y algunas celdas llevan restos de letras («o», «OOA»); en la WSJ
  la tabla nueva de 30 filas x 2 no se revisó celda por celda (TEDS 0.521).
- Tabla del Times UK (ajuste, +0.049, 0.326 -> 0.375): bajo el umbral de 0.05, no se bisecó (extremos confirmados con una corrida a V1 y a la última versión).
- Resumen: las 5 tablas suben por dos líneas de cambios de tablas (tablas-salidas: 2 tablas; la mejora de tablas altas: 3 tablas, de ellas dos solo con la compuerta de V13); son
  mejoras generales de lectura de tablas altas o sin consenso, pero se ven en pocas tablas (5-6 de 58 en ajuste+prueba), así que el salto de TEDS
  de ajuste 0.672 -> 0.810 y de prueba 0.638 -> 0.672 es real pero concentrado.
- Reproducir: `corre5.py`/`ev5.py` (no publicados) descritos en §6 (con la lista de páginas por TEDS por tabla); no se versionan los pickles.
