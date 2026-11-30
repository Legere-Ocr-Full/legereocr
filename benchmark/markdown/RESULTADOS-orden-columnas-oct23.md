# Orden de lectura con columnas y dobles páginas (23-oct-2026)

Alcance: (recall del preselector, doble página, techo de V3, opciones HTTP/MCP de `markdown`).
Sin medir: Paddle (PP-StructureV3) sobre las páginas frescas (su corrida pasa del tope de 8 GB: no medido); páginas reales de
doble página (OmniDocBench trae 3 en ajuste y 4 en la fresca y ninguna activa el detector de lomo).
**Veredicto: ambas señales quedan OPT-IN** (`LEGERE_ORDEN_CANAL=1`, `LEGERE_ORDEN_LOMO=1`); el defecto no cambia.
Solo cifras agregadas; ningún texto de documento. Tiempos con carga de la máquina: solo costo relativo.

## Resumen

1. **El preselector pierde recall donde las columnas tienen renglones de ancho irregular.** De las 104 páginas, `auto` deja pasar
   13 que la red SÍ confirma como columnas (suma de CER ganado por la red en ellas: 2.27). Una segunda señal sin red, la
   **calle vertical vacía** (`orden_red.canal_vertical`), recupera 9 de las 13 (1.71 de 2.27 = 76 %). Recall de «páginas
   donde V3 gana más de 0.01 de CER»: 0.81 a 0.91; contra las columnas de la anotación: 0.67 a 0.87. Precisión 0.46 a 0.43/0.50.
2. **Costo bajo:** la red corre en +10.6 puntos de las páginas del ajuste (54.8 a 65.4 %), +4.7 de las frescas (52.6 a 57.3 %),
   +0.7 de XFUND (22.0 a 22.7 %), 0 del GT 172 (7 %). Una página extra cuesta +1.57 s (6.15 a 7.72 s, 12 págs., con carga):
   1.01 a 1.03× en promedio de páginas, muy por debajo de 1.10×.
3. **La mejora no llega a significativa en la prueba fresca**, que es la regla: fresca A (133) -0.0020 [-0.0061, 0.0000];
   fresca B (80) -0.0099 [-0.0286, +0.0007]; las dos juntas (213) **-0.0050 [-0.0127, +0.0001] ns**. Con el ajuste incluido
   (317 págs.) sí es S: -0.0088 [-0.018, -0.0017]. El signo es el mismo en los tres bancos y ningún banco pierde.
   **Regla no cumplida: opt-in.** Para subirla, basta una constante (`CANAL_POR_DEFECTO`) y los números de arriba.
4. **Doble página:** el detector de lomo (`orden.buscar_lomo`) arregla la heurística en dobles páginas sintéticas
   (0.344 a 0.297, -0.047 [-0.081, -0.019] S), pero con la red ya activa el efecto no es significativo (-0.006 ns) y en datos
   reales no se activa nunca. Opt-in.
5. **Techo:** con V3 en todas las páginas (guarda de siempre) el ajuste llega a 0.2393 y las frescas a 0.1498; el techo por
   página (lo mejor entre heurística y red) 0.2352 / 0.1387. La red SIN guarda gana otro poco (0.2357 / 0.1375) pero parte los
   formularios (GT 0.0479 a 0.0566): la guarda `hay_columnas` es lo que protege el GT, no el preselector.
6. **Opciones `sin_marginales` / `sin_figuras` en HTTP y MCP** (pares `without_margins` / `without_figures`), con pruebas.

## Bancos y métricas

| banco | páginas | qué es |
|---|---|---|
| AJUSTE | 104 | las ya usadas (OmniDocBench en inglés, sin tablas ni fórmulas aisladas, >= 200 caracteres de verdad). Aquí se eligieron los parámetros |
| FRESCA A | 133 | OmniDocBench en inglés NO local, estratificada por tipo (magazine 30, newspaper 30, academic 25, book 20, exam 15, textbook 10, PPT 10; las que faltaron por cupo, menos). Se miró para el diseño ya fijado |
| FRESCA B | 80 | otras páginas no usadas (semilla distinta, sin las de A): la lectura limpia, mirada una vez con el diseño final |
| DOBLES | 30 | sintéticas: dos páginas de OmniDocBench pegadas con 40 px blancos; verdad = izquierda y luego derecha |
| GT 172 | 172 | corpus GT de la compuerta (43 bases × 4 variantes), captura de líneas y regiones del 18-oct |
| XFUND | 150 | F1 de palabras y CER libre: no dependen del orden; se cuenta cuántas páginas cambian |

Métricas: **CER de lectura** del texto en el orden de las líneas (`comun.cer`, media por página) y **`fuera`**: fracción por
caracteres de los bloques de la verdad hallados fuera de orden (`brecha_t1.orden_bloques`, una métrica de orden por bloques).
Diferencias con IC95 bootstrap pareado por página (10 000 remuestras). Todas las políticas se re-puntúan SIN modelos desde
las líneas y regiones capturadas (`orden_columnas.py evaluar`).

## 1. Recall del preselector

Las 13 páginas del ajuste: tipo (revista 3, libro de texto a color 3, academic/libro/otras), `columnas_por_geometria` 0 o 1
(los centros de línea no forman dos grupos de >= 8 líneas porque los renglones varían de ancho). Señales probadas (104 págs.,
política = red si la señal dispara, heurística si no; `actual` 0.2611, red siempre 0.2393):

| señal | CER ajuste | págs. con red (de 104) | págs. con red GT (de 172) |
|---|---|---|---|
| `actual` (centros) | 0.2611 | 57 | 12 |
| histograma de bordes izquierdos >= 2 grupos (m=6, sep 3 alturas) | 0.2411 | 75 | 57 |
| `columnas_por_geometria >= 1` (la prueba del 23-oct) | 0.2421 | 81 | 81 |
| líneas que no cruzan el centro (m=6, 20 % de cruces) | 0.2498 (con `actual`) | 69 | 32 |
| ancho de línea bimodal | descartada: el ancho no separa columnas de formularios (rótulos y valores) | | |
| **`actual` OR calle vertical vacía (m=6, hueco 0.6 alturas, 3 % de cruces)** | **0.2446** | **68** | **12** |

La calle vertical gana porque no pide que los centros se agrupen: solo que un tramo del eje X esté (casi) vacío con >= 6
renglones de texto enteros a cada lado y que los dos lados convivan en vertical. Los bordes izquierdos suben el recall pero
mandan el 33 % del GT a pagar la red (hoy 7 %). Plateau estable de la calle: hueco 0.4 a 0.6 alturas, 5 a 6 líneas, 3 a 5 % de
cruces, margen 12 a 20 %: 68 a 71 págs., 0.2442 a 0.2446, GT sin cambio. Las líneas contadas son solo las de >= 4 alturas
de ancho (con 3 un formulario etiqueta/valor disparaba la señal y rompía `test_preselector_distingue...`; con 4 a 6 el recall
es el mismo).

Por qué fallan las 4 que quedan: dos páginas de libro de texto con columnas de pocas líneas (< 6 por lado) y una revista cuyo
orden de la red gana por razones ajenas a las columnas (el orden de líneas de la heurística falla en cajas anidadas).

## 2. Resultados por banco (CER de lectura, media)

| banco | heurística | `actual` | `actual` + calle (`nuevo`) | V3 en todas (guarda) | red siempre (sin guarda) | techo por página |
|---|---|---|---|---|---|---|
| AJUSTE 104 | 0.3577 | 0.2611 | **0.2446** | 0.2393 | 0.2357 | 0.2352 |
| FRESCA A 133 | 0.2354 | 0.1546 | **0.1525** | 0.1469 | 0.1375 | 0.1387 |
| FRESCA B 80 | 0.2511 | 0.1742 | **0.1643** | 0.1546 | 0.1519 | 0.1519 |
| GT 172 (CER micro) | 0.04793 | 0.04793 | 0.04793 | 0.04793 | 0.05663 | |

Pareado `nuevo` - `actual` (negativo = mejor): ajuste -0.0165 [-0.0403, +0.0010] ns; fresca A -0.0020 [-0.0061, 0.0000] ns;
fresca B -0.0099 [-0.0286, +0.0007] ns; frescas A+B -0.0050 [-0.0127, +0.0001] ns; todas (317) **-0.0088 [-0.018, -0.0017] S**.
Orden por bloques (`fuera`): -0.0034 [-0.0101, 0.0000] (ajuste), -0.0012 (A), -0.0032 (B), -0.0019 (A+B), todos ns.
GT 172: 0 páginas con texto distinto; la red corre en el mismo 7 % y su orden no se usa nunca (`hay_columnas` no confirma
ninguna). XFUND: la red corre en 22.0 % (antes) y 22.7 % (después), una página cambia el orden de líneas y la bolsa de palabras
es idéntica en las 150: F1 laxo y CER libre no cambian por construcción.

Por tipo (CER, `actual` a `nuevo`): revista del ajuste 0.187 a 0.125 (29 págs.), académicos de la fresca B 0.302 a 0.270, resto sin
cambio; periódicos, PPT y exámenes no cambian (ya pasaban el preselector o la red no confirma).

Fila de Paddle (PP-StructureV3, `pred/paddle_md`, Markdown limpio, 104 págs.; métrica de Markdown, no comparable línea a línea):
0.1412; la fila comparable de Legere (Markdown `sin_marginales` + `sin_figuras`) 0.0928 (`RESULTADOS-brecha-omnidoc-oct23.md` (no publicado)).
No medido sobre las frescas (la corrida de Paddle exige más de 8 GB en páginas grandes).

## 3. Confirmación de V3 en las 13 páginas (el techo del recall)

En las 13 la red confirma columnas (`hay_columnas`) y su orden gana en 6 (CER -0.37 a -0.76 en las mejores), pierde en 1 y empata
en 6; ganancia total 2.27. Con el recall perfecto (V3 en todas las páginas) el ajuste queda en 0.2393: la calle llega a 0.2446
(97 % de lo posible con la guarda) con 68 de 104 págs. en lugar de 104. El techo por página (0.2352) está solo 0.004 por debajo:
no hay ganancia grande que buscar en una mejor guarda. Relajar la guarda cuando la calle dispara (aceptar 1 pareja o regiones
sueltas) da -0.0035 ns en el ajuste y nada en el GT: no se adopta. Separar formularios de revistas con la densidad de líneas
no funciona (las 29 págs. de GT donde la red daña tienen la misma densidad que las que ayuda).

## 4. Doble página

Detector `buscar_lomo` (página apaisada >= 1.15, hueco central de >= max(2.5 alturas, 1.5 % del ancho) que NINGUNA línea de texto
cruza, >= 8 renglones por lado de >= 45 % del alto, y ninguna banda horizontal vacía de lado a lado mayor de 4 alturas). El
último requisito salió de una página real: una hoja 2×2 de diapositivas se leía mejor por filas (CER 0.073) y el corte
izquierda-derecha la dejaba en 0.487; con la banda como condición ya no se activa.

| política (30 dobles sintéticas) | CER | |
|---|---|---|
| heurística | 0.3440 | |
| heurística + lomo | 0.2967 | -0.0473 [-0.0810, -0.0185] **S** |
| `actual` (red cuando el preselector la pide) | 0.1824 | |
| `actual` + lomo | 0.1761 | -0.0062 [-0.0176, +0.0001] ns |
| `nuevo` (calle + lomo) | 0.1810 | -0.0013 [-0.0033, +0.0001] ns |
| red siempre | 0.1757 | |

Detectado en 23 de 30. La red ya lee bien las dobles páginas (su problema era el preselector, que la calle resuelve: la revista
de 4559 px de la brecha del 23-oct pasa ahora el preselector); el lomo ayuda donde la red no corre o falla. En las 104, las
133+80 frescas, GT y XFUND el lomo no se activa nunca (cero cambios). Sin evidencia real de ganancia: opt-in.

## 5. HTTP y MCP

`sin_marginales` y `sin_figuras` (y `without_margins` / `without_figures`) en `POST /v1/...` (`tipo=markdown`, 400 con otro tipo o con
el mismo parámetro en los dos idiomas) y en la herramienta MCP `markdown` (booleanos). `legereocr/_ingles.py` (`HTTP_PARAMETROS`,
`MCP_ARGUMENTOS`), `servicio/app.py`, `servicio/mcp_stdio.py`, `servicio/trabajador.py`; pruebas en
`tests/test_servicio_markdown_opciones.py` (5, incluida la que comprueba que el trabajador las pasa a `markdown`).

## Veredicto por idea

| idea | veredicto |
|---|---|
| calle vertical vacía en el preselector (`LEGERE_ORDEN_CANAL=1`) | opt-in (mejora no significativa en la fresca; costo 1.01-1.03×; ningún banco pierde) |
| lomo de doble página (`LEGERE_ORDEN_LOMO=1`) | opt-in (S solo en sintéticas con la heurística) |
| bordes izquierdos, centro sin cruces | refutadas por costo (el GT paga la red en 33 % / 19 % de las páginas) |
| ancho bimodal | refutada (no separa columnas de formularios) |
| relajar la guarda con la calle | refutada (-0.0035 ns, nada en GT) |
| red siempre | ya refutada (GT 0.0479 a 0.0566); vuelve a medirse igual |

## Reproducir

```powershell
# variables: LEGERE_OMNI_BASE (carpeta de OmniDocBench), LEGERE_MD_CACHE=_v3, ORDEN_COL_FRESCO (carpeta con images/ y cache_md_v3/),
# ORDEN_COL_GT_CAPTURA (captura de benchmark/paddle_a_fondo/orden_captura_gt.py), ORDEN_COL_DOBLES (captura.jsonl + gt.json),
# LEGERE_REPO_PRINCIPAL (si el corpus GT no está en el árbol de trabajo), LEGERE_MODELOS
python -I benchmark\con_tope.py --gb 8 -- .venv\Scripts\python.exe -X utf8 benchmark\markdown\analizar.py     # caché de una carpeta nueva de páginas
python -I benchmark\con_tope.py --gb 8 -- .venv\Scripts\python.exe -X utf8 benchmark\markdown\orden_columnas.py capturar LISTA.json SALIDA.jsonl
.venv\Scripts\python.exe -X utf8 benchmark\markdown\orden_columnas.py evaluar --salida benchmark\markdown\resultados\orden_columnas.json
python -I benchmark\con_tope.py --gb 8 -- .venv\Scripts\python.exe -X utf8 benchmark\markdown\orden_columnas.py tiempos LISTA.json SALIDA.jsonl
```
Las páginas frescas se bajan con `orden_columnas.elegir_fresco` / `descargar_fresco` (Hugging Face de los autores, HTTPS, escaneo de
 Las imágenes y los cachés viven fuera del repo (datos de investigación, no se redistribuyen).
