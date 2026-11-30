# Filas «sin dato» de la comparativa: PDF nativo, márgenes y párrafos (20-oct-2026)

**Alcance: 3 partes y los tres puntos abiertos de A.6 (ver A.6-bis abajo).** Integrable con todo por defecto: en 934 páginas nativas reales, 0 peores que la versión sin la mejora (bolsa de palabras idéntica en todas), bancos `guiones`, `col2`, `col3` en 1.000. Tiempos «con carga» (máquina con carga ajena): solo valen en relativo.

Arnés: `benchmark/sindato/` (`omni.py` evaluador oficial propio + bootstrap pareado, `margenes.py`, `parrafos.py`,
`nativo_banco.py`, `nativo_medir.py`, `nativo_paddle.py`, `fuentes_conteo.py`). Variables de entorno en `omni.py`.

## 1. PDF con texto nativo (A.6)

**Banco** (`nativo_banco.py`): 10 casos × 10 páginas A4 de prosa sintética inglesa, impresas a PDF con el navegador y
retocadas con pikepdf: `simple`, `sans`, `ligaduras` (Palatino, `fi/fl/ffi`), `col2`, `col3` (justificadas), `guiones`
(2 columnas con guiones blandos), `girada` (`/Rotate 90`), `lateral` (rótulo vertical; el orden entre bloques es
ambiguo, solo vale la bolsa de palabras), `sin_tounicode` (se borra `/ToUnicode` de la fuente Type0 Identity-H) y
`mixto` (páginas impares sustituidas por su imagen). Verdad = el texto que generó cada página. Paddle y el OCR de Legere
leen las mismas imágenes a 200 dpi; Legere nativo lee el PDF.

Métricas por página: CER con orden, CER de bolsa (palabras ordenadas), orden = LCS de palabras / palabras comunes.

**Antes del cambio** (Legere, capa nativa, `legere_pdf.jsonl`):

| Caso | CER | bolsa | orden | Lo que pasaba |
|---|---|---|---|---|
| simple, sans, ligaduras | 0.0000 | 0.0000 | 1.000 | exacto (las ligaduras salen como `fi`) |
| col2 / col3 | 0.0078 / 0.0521 | 0 / 0 | 0.996 / 0.969 | bloques de columna intercambiados en alguna página |
| guiones | 0.1687 | 0.0459 | 0.915 | palabras partidas por el guion de fin de renglón (87 de 330×10) y bloque de columna fuera de sitio |
| girada | **0.7499** | 0 | **0.123** | la hoja de lado salía como UNA línea: el orden por renglones solo sabe de texto horizontal |
| sin_tounicode | **0.8614** | 0.8614 | 0 | pdfium entrega letras desplazadas (`Condition` pasa a `&RQGLWLRQ`) y ninguna comprobación lo veía |
| mixto | 0.0000 | 0 | 1.000 | nativas por pdfium, escaneadas por OCR |

**Mejoras de Legere** (cambios medidos aquí): (a) guarda de fuentes sin Unicode fiable: Type0 Identity o CMap
incrustado sin `/ToUnicode`, y Type3 sin `/ToUnicode`, mandan la página a OCR (`_capa_sin_unicode`; apagable con
`LEGERE_CAPA_SIN_UNICODE=1`); (b) orden de las líneas de una hoja de lado (`/Rotate` 90/180/270) en el marco sin rotar;
(c) la palabra partida por guion en la capa nativa vuelve entera con el mismo `post.fusionar` del OCR
(`LEGERE_NATIVO_DESGUIONAR=0` lo apaga), y el guion que pdfium une con un marcador (U+0002) ya no fabrica una «palabra» de
dos renglones.

| Caso | CER antes | CER después | bolsa después | orden después |
|---|---|---|---|---|
| girada | 0.7499 | **0.0000** | 0 | 1.000 |
| sin_tounicode | 0.8614 | **0.0000** (por OCR, 3.5 s/pág con carga) | 0 | 1.000 |
| guiones | 0.1687 | 0.1618 | **0.0000** (antes 0.0459) | 0.915 |

**Falsos positivos de la guarda** (`fuentes_conteo.py`, corpus real en solo lectura, solo conteos): 0 páginas pasadas a
OCR de 516 (26 PDF) y de 161 (28 PDF): 677 páginas, 54 documentos.

**Legere OCR sobre las imágenes del mismo banco** (`legere_png.jsonl`, 6-12 s/pág con carga; informativo): CER
simple 0.0000, sans 0.0006, ligaduras 0.0000, col2 0.0267, col3 0.0063, guiones 0.0000 (el OCR ya des-guionaba),
girada 0.0000, sin_tounicode 0.0002, mixto 0.0001; lateral (orden ambiguo) 0.0430.

**Tres motores sobre el mismo banco, versión final** (`legere_pdf_orden.jsonl`, `legere_png.jsonl`, `paddle_png.jsonl`;
CER con orden por caso, OCR de ambos sobre las imágenes de 200 dpi; Paddle = PaddleOCR 3.7 + ONNX Runtime, canalización
de OCR sin análisis de página, es decir el orden que entrega por defecto):

| Caso | Legere nativo | Legere OCR | Paddle OCR |
|---|---|---|---|
| simple, sans, ligaduras | 0.0000 | 0.0000-0.0006 | 0.0000 |
| col2 | 0.0000 | 0.0267 | 0.7169 (bolsa 0.0000, orden 0.54) |
| col3 | 0.0000 | 0.0063 | 0.7371 (orden 0.38) |
| guiones | 0.0000 | 0.0000 | 0.7248 (orden 0.54, bolsa 0.0464) |
| girada | 0.0000 | 0.0000 | 0.7327 (orden 0.13) |
| lateral (orden ambiguo; bolsa) | 0.0000 | 0.0493 | 0.2437 |
| sin_tounicode | 0.0000 (por OCR) | 0.0002 | 0.0000 |
| mixto | 0.0000 | 0.0001 | 0.0001 |

Paddle lee todas las palabras (bolsa ≈ 0 salvo guiones y lateral) pero no ordena columnas ni hojas de lado: el CER alto de
Paddle es de ORDEN. Diferencia por página (sin `lateral`, n = 90, CER, IC95 pareado): Paddle menos Legere nativo
**+0.3235 [+0.2502, +0.4040]**; Paddle menos Legere OCR **+0.3197 [+0.2463, +0.3982]**; en bolsa de palabras (sin orden)
Paddle menos Legere OCR −0.0028 [−0.0089, +0.0028] (empate) y Legere nativo mejor que su OCR en bolsa (+0.0105
[+0.0049, +0.0172]). Tiempo mediano por página (con carga): nativo 0.08 s, Legere OCR 7.3 s, Paddle 26.1 s.

**Tiempo relativo (con carga):** la capa nativa cuesta ~0.08 s/pág frente a 7.3 s/pág del OCR de Legere y 26 s/pág de Paddle
en la misma carga (≈ 90 y ≈ 330 veces).

**Veredicto A.6: gana Legere nativo** (CER 0 en los 10 casos salvo `lateral`, donde el orden entre bloques es ambiguo y
la bolsa da 0), frente a Paddle por **+0.32 de CER, IC95 [+0.25, +0.40]** en este banco; el OCR de Legere sobre
imagen empata a Paddle en contenido y le gana en orden. Techo: el texto de verdad (CER 0): el nativo lo alcanza.
Límite del banco: texto sintético en inglés y un solo generador de PDF (navegador); ver pendientes.

**Orden en 2-3 columnas (hecho en esta iteración).** Oráculo: `exp_orden` probó el umbral de hueco del segmentado
(`FACTOR_HUECO` 1.5 a 2.5 arregla `col3` pero estropea `guiones`; 4 destroza todo): no es el umbral. Causa: con columnas de
renglones alineados entre sí, el XY-cut corta por el interlineado común y entrelaza los bloques. Arreglo
(`orden_nativo._columnas`): si hay una calle vertical libre de palabras en TODA la página (≥ 2 alturas de palabra) y cada
columna lleva ≥ 20 palabras y ≥ 20 % del total, las columnas se leen una tras otra. Banco: `col3` orden 0.969 a 1.000,
`guiones` 0.915 a 1.000, `col2` 0.996 a 1.000; CER nativo final 0.0000 en los tres. Una prueba nueva lo cubre.

**Efecto en páginas REALES del camino por defecto** (solo conteos; 929 páginas de 54 PDF del corpus en solo lectura, 663 de
ellas con capa nativa útil; el resto ya iba a OCR; comparación entre el código anterior y el actual):

| Cambio | Páginas que cambian | Empeoran |
|---|---|---|
| Guarda de fuentes sin Unicode | 0 (ninguna nativa pasa a OCR) | no aplica |
| Hojas de lado (/Rotate) | no separado en la muestra: solo 3 de las 5 111 páginas del corpus traen /Rotate; lo cubre la prueba sintética | no medido |
| Orden por columnas con calle | 1 (misma bolsa de palabras, otro orden) | no se ve con certeza sin leerla; sin lectura de contenido |
| Desguionado de la capa nativa | 24 (3.6 %) cambian en texto | ver abajo |

Un primer intento sin la condición «≥ 20 % de las palabras por columna» cambiaba 4 páginas de orden; 3 eran una columna
angosta de rótulos a la izquierda (formulario), que quedaba leída entera antes que sus valores: esa condición la quita.
**Desguionado (costo real):** en 24 de las 663 páginas nativas queda una palabra partida «xxx-» + «yyy» donde antes
pdfium la entregaba entera. `post.fusionar` solo une si la línea siguiente en el orden de lectura es la continuación
(minúscula, misma columna, renglón contiguo); en celdas de tabla y URL largas no lo es. En 20 de ellas es una sola palabra
(1 palabra menos, 2 más), en las otras pocas, hasta 10 (dos páginas con más de 3 palabras distintas). Es un empeoramiento
real de ~3.6 % de las páginas nativas frente a la ganancia en texto justificado (bolsa 0.0459 a 0.0000 en el banco).
Resuelto en A.6-bis (identidad, no vecindad); `LEGERE_NATIVO_DESGUIONAR=0` sigue apagándolo.

## 1-bis. Cierre de lo abierto en A.6 (20-oct, segunda pasada)

Comando: `real_volcar.py CARPETA SALIDA.json [--raiz ARBOL]` (una vez por árbol de código) y `real_comparar.py ANTES.json
DESPUES.json [--detalle]` (solo conteos). Corpus real en solo lectura: 934 páginas nativas (54 PDF, primeras 20 págs.).

**1. Desguionado por identidad (arreglado).** pdfium une «xxx-» + «yyy» en un solo texto y deja un marcador donde estaba
el guion. La ingesta ahora numera cada guion restituido (`PalabraNativa.par`: +k en «xxx-», -k en «yyy») y
`unir_pares_guion` reúne las dos mitades POR ESE NÚMERO, aunque no sean vecinas en el orden de lectura (celdas, URL,
columnas). `post.fusionar` se conserva después como red para guiones que pdfium no marcó (U+2010, U+00AD): en las 934 páginas no une nada más.

| Comparación (934 págs.) | idénticas | solo cambia el orden | cambia la bolsa de palabras | peores (faltan palabras) |
|---|---|---|---|---|
| versión sin la mejora frente a la mejora antes (primer cambio + columnas) | 891 | 12 | 31 | **31** (32 palabras faltan) |
| versión sin la mejora frente a la mejora ahora | 896 | 38 | **0** | **0** |

Banco sintético: `guiones`, `col2`, `col3`: CER 0.0000, bolsa 0.0000, orden 1.000. Las 38 de «solo orden» son la palabra
unida que ahora queda en el renglón de su primera mitad (antes su caja de dos filas pegaba renglones): LCS de palabras
>= 0.95 en todas; continuidad de frase (transiciones con ruptura) 10 405 frente a 10 418 y saltos hacia arriba 860
frente a 861: neutro. Prueba nueva: `test_union_de_guion_por_identidad_no_por_vecindad`.

**2. La página cuyo orden cambió por las columnas: EMPEORABA, y eran dos.** Con el código final cambiaban 2
páginas, no 1: ambas tablas/formularios (una de 48 líneas: 25 rótulos en la izquierda y 22 valores a la derecha en filas
alineadas; otra de 276 líneas). Antes se leía fila a fila (rótulo con su valor); con la regla de columnas se leía toda la
columna de rótulos y luego la de valores (LCS 0.635 y 0.738; un salto hacia arriba que antes no existía): peor para el
LLM consumidor. Arreglo: una columna solo cuenta si su renglón mediano lleva >= 4 palabras (prosa); celdas de tabla no.
Resultado: 0 páginas reales cambian por columnas y el banco `col2`/`col3` sigue en 1.000 (prosa).

**3. Hojas con `/Rotate`.** Las 3 están en el corpus real (no en `corpus real B`, que no trae ninguna en 4 443 págs.): 2
documentos. Solo 1 de las 3 tiene capa nativa; las otras 2 son escaneos y van a OCR, que esta mejora no toca. La nativa
(`/Rotate 90`): idéntica antes y después (bolsa y orden, LCS 1.000): ya salía bien. La ganancia de las hojas de lado
(CER 0.7499 a 0.0000) está solo en el banco sintético `girada`; en real no hay caso medible.

## 2. Encabezados, pies y folios (B.5)

La verdad de OmniDocBench anota `header`, `footer`, `page_number` y `page_footnote`, y **el evaluador oficial IGNORA
esas cuatro clases** (`match_quick.py` (no publicado): lista `ignores`): lo que la predicción tiene allí se empareja con ellas y no
puntúa. Por eso quitar márgenes del Markdown no puede ganar por ahí; solo puede perder si se quita texto de cuerpo.

**Detección de líneas de margen, prueba (129 págs; unidad = línea de Legere; positivo = su centro cae en una caja de esas
cuatro clases de la verdad; 345 positivas).** `margenes.py deteccion`:

| Detector | P | R | F1 |
|---|---|---|---|
| Franja del 5.5 % de la página (regla que se probó y no se adoptó) | 0.456 | 0.330 | 0.383 |
| Franja + número suelto (folio) | 0.929 | 0.075 | 0.139 |
| Clases `header/footer/number` de PP-DocLayoutV3 (Legere hoy, `margen="descartar"`) | **0.979** | 0.690 | 0.810 |
| Clases `header/footer/number/footnote` de Paddle (layout L) | 0.959 | **0.754** | **0.844** |

Recall por clase de la verdad (franja / V3 / Paddle): `page_number` 0.41 / 0.99 / 0.97; `footer` 0.47 / 0.91 / 0.95;
`header` 0.30 / 0.64 / 0.68; `page_footnote` 0.18 / 0.09 / **0.47**. Paddle gana en pie de página (+0.38) y
en cabecera (+0.04); la causa de que baje el F1 de Legere es solo `page_footnote`, que V3 no separa del cuerpo.

**Por qué quitarlos empeoraba (0.213 frente a 0.205):** esa medida era de la regla de franja, con P 0.46: quitaba 136
líneas de cuerpo por cada 114 de margen, y como el evaluador ya ignora el margen, solo se pagaba lo que se quitaba de más.
Con las clases de V3 (P 0.98) la ablación ya registrada en `benchmark/markdown/RESULTADOS.md` da neutral
(0.0899 frente a 0.0897).

**Efecto en el texto ED, prueba (129 págs, evaluador oficial con solo texto y orden; ED menor es mejor; la base se
recalculó en esta corrida: 0.0781).** Diferencia con la base, bootstrap pareado por página:

| Variante (qué líneas se quitan antes de armar párrafos) | Texto ED | Diferencia | IC95 |
|---|---|---|---|
| base (márgenes conservados) | 0.0781 | | |
| `gt`: ORÁCULO, las líneas dentro de cajas de margen de la verdad | 0.0765 | −0.0016 | [−0.0060, +0.0034] |
| `v3`: clases de margen de PP-DocLayoutV3 | 0.0835 | +0.0054 | [−0.0048, +0.0221] |
| `pad`: cajas de margen de Paddle | 0.0853 | +0.0072 | [−0.0036, +0.0246] |

**Veredicto B.5:** en detección gana Paddle por recall (0.754 frente a 0.690, sobre todo `page_footnote` y pie de
página) con precisión parecida; en la métrica de texto **no hay nada que ganar**: el techo (oráculo, margen perfecto)
mejora −0.0016 y no es significativo, y las dos reglas reales empeoran de forma no significativa (+0.005 a +0.007) porque
los falsos positivos quitan texto de cuerpo. Una regla mejor no gana ED; solo valdría para el producto (Markdown sin
cabeceras ni folios), no para esta métrica. Se deja `margen="conservar"` en la medición y `descartar` como opción.

## 3. Párrafos y desguionado (B.4)

**Paddle aislado en el mismo arnés** (`parrafos.py f1`, prueba, 129 págs, 1 710 bloques de texto de la verdad; Markdown
de PP-StructureV3 ya generado, Markdown de Legere por regiones V3). Un párrafo predicho acierta un bloque si el Dice de
sus palabras es ≥ 0.8 (uno a uno):

| Motor | Párrafos predichos | R (bloques recuperados enteros) | P | F1 | Cortes de más (bloque partido) | Cortes de menos (bloque unido) | Perdidos |
|---|---|---|---|---|---|---|---|
| Legere | 2 903 | **0.797** | 0.587 | **0.676** | 256 (15 por 100 bloques) | 13 | 22 |
| Paddle | 1 983 | 0.628 | 0.584 | 0.605 | 432 (25 por 100) | 29 | 83 |

F1 de Legere menos Paddle por página: **+0.124, IC95 [+0.074, +0.178]** (significativo). La P baja en ambos porque el
Markdown trae párrafos de fórmula, figura y leyenda que la verdad no cuenta como texto. **Veredicto: gana Legere en
límites de párrafo** (recupera entero un 17 % más de bloques y parte la mitad de veces); el umbral fijo de 10 px de
Paddle (`get_seg_flag`) no es la ventaja que le daba el ED de página.

**Desguionado en OmniDocBench: sin potencia.** Con la verdad por bloque solo hay 5 saltos con guion de fin de renglón en las
129 páginas de prueba (3 «unir», 2 «guion» real): Legere 1/3 unidos bien, 2 sin unir (2/2 guiones reales bien); Paddle
unió los 5 (3 bien, 2 guiones reales mal unidos). n demasiado chico para un ganador. Medida con potencia en el banco
sintético de la sección 1: el OCR de Legere des-guiona (bolsa 0.0000 en `guiones`) y la capa nativa ahora también
(0.0459 a 0.0000); la cifra de Paddle sobre esas imágenes queda con la corrida pendiente de la sección 1.

**¿Por qué el techo (0.089) es peor que Legere (0.083)?** Medido en `ajuste` (62 págs, texto ED; `parrafos.py oraculo`):

| Ensamblado | Texto ED | Orden ED | Diferencia con V3 (texto) |
|---|---|---|---|
| Legere, un párrafo por región V3 | 0.0830 | 0.2114 | |
| `or_estricto`: regiones de TEXTO de la verdad, sin lo no textual ni huérfanas (el «techo» anterior) | 0.0892 | 0.1778 | +0.0062 [−0.0195, +0.0486] |
| `or_completo`: regiones de la verdad + lo no textual + huérfanas | **0.0771** | **0.1382** | −0.0059 [−0.0196, +0.0102] |

La causa es la que se sospechaba: el techo anterior descartaba el texto de fórmulas, figuras, tablas y líneas sin región,
que el evaluador sí cuenta; no era mejor párrafo sino menos texto. Con el ensamblado completo el techo queda por
debajo de Legere (0.0771 contra 0.0830; −0.0059, no significativo en 62 páginas) y el orden mejora bastante (0.138 contra
0.211): ahí está el margen, en el ORDEN de las regiones, no en dónde se cortan los párrafos.

## Reproducir

```
# entorno: ver benchmark/sindato/omni.py (LEGERE_OMNI_DATOS, _EVAL, _ENTORNO, LEGERE_SINDATO_TRABAJO, LEGERE_MD_CACHE=_v3)
python -I -X utf8 benchmark/sindato/margenes.py deteccion --particion prueba
python -I -X utf8 benchmark/sindato/margenes.py efecto --particion prueba --variantes base,gt,pad,v3,heur
python -I -X utf8 benchmark/sindato/parrafos.py f1 --particion prueba
python -I -X utf8 benchmark/sindato/parrafos.py desguion --particion prueba
python -I -X utf8 benchmark/sindato/parrafos.py oraculo --particion ajuste
python -I -X utf8 benchmark/sindato/nativo_banco.py generar --salida CARPETA     # LEGERE_NAVEGADOR = Edge o Chrome
python -I -X utf8 benchmark/sindato/nativo_medir.py rasterizar --banco CARPETA
python -I -X utf8 benchmark/sindato/nativo_medir.py legere --banco CARPETA --entrada pdf|png --salida X.jsonl
python -I -X utf8 benchmark/sindato/fuentes_conteo.py CARPETA_DE_PDF
```
