# Letra diminuta (altura x de 3 a 8 px): diagnostico y mejora del reescalado (oct-2026)

> **REVERTIDO tras la verificacion independiente (23-oct):** el tope por defecto vuelve a x4; `LEGERE_REESCALA_MAX` queda como opcion. Ver §«Verificacion independiente» al final.

Alcance: H0, H1, H2, H3 y la integracion; H4 solo citada. Sin medir: columna Paddle (no se corrio), techo "misma pagina a 300 dpi" medido en estas bases (se cita el GT 172 de la compuerta: CER 0.0477), UVDoc (ver nota), XFUND/13 casos (no se tocan: el cambio solo afecta paginas con letra < 13 px). Todo bajo `con_tope.py --gb 8`, una corrida a la vez; los ms son CON CARGA (otros 7 procesos).

## Veredicto

| hipotesis | veredicto |
|---|---|
| Pista de un calco previo (reescalado empeora a xh4 sintetico) | **Confirmada solo en el sintetico**; en bancos REALES lo contrario: sin reescalar es catastrofico (GT 50 dpi CER 0.70 vs 0.20). Lo que sobra es el factor, no el reescalado |
| H0 estimador de altura | **Refutada como causa principal**: el estimador acierta (alto ~ xh desde xh5; a xh3-4 mide 3-4) y el oraculo por pagina solo mejora 0.016-0.05 de CER sobre un tope fijo x2. El error esta en el factor (x3-x4 es demasiado) |
| H1 un solo remuestreo del recorte desde la original | **Refutada**: peor que ampliar la pagina (D2 +0.010 a +0.052 de CER) |
| H2 nucleo de interpolacion | **Casi refutada**: cubica de OpenCV ~ Catmull-Rom ~ PIL bicubica (diferencias <= 0.006); Lanczos, lineal, Mitchell, B-spline y suavizar empeoran (+0.01 a +0.11). Factor optimo ~x2 (1.75 y 2.25 empatan) |
| H3 escala del detector distinta de la del reconocedor | **Refutada**: el reconocedor reescala todo el recorte a 48 px; solo importa la escala de la pagina para DETECTAR, y el optimo es ~x2 (lado de deteccion forzado = x, sin diferencia a x2) |
| H4 super-resolucion aprendida | Ya medida en el banco de calco: Real-ESRGAN empeora el CER en xh6-8. No se repitio |
| **Integracion** | **Tope del factor 4 -> 2 por defecto** (`LEGERE_REESCALA_MAX`, `4` restaura lo anterior) |

## Bancos y metodo
- **Sintetico** (`generar_banco.py` (no publicado), paginas NUEVAS, semilla propia): 24 paginas carta con original vectorial a xh 3,4,5,6,7,8,10 (degradacion de camara de `benchmark/calco`). AJUSTE = paginas 00-11, PRUEBA = 12-23. Verdad = texto del PDF comparado como bolsa de palabras (independiente del orden de lectura). IC95 = bootstrap pareado por pagina (2000).
- **GT 172** (43 bases, `limpia` a 300 dpi reducida con INTER_AREA a 100, 70, 50, 40, 30 dpi): alto de letra medido 11, 8, 6, 5, 3-4 px. AJUSTE = bases 001-021 (n=21), PRUEBA = 022-043 (n=22). CER contra el GT de texto. IC95 pareado por base.
- **olmOCR-bench `long_tiny_text`** (62 PDF de libros escaneados, 442 pruebas `present` con `max_diffs`; busqueda difusa propia con rapidfuzz): rasterizado a 150, 100, 70 dpi (alto 12, 8, 5-6 px). Se reparte por libro (alternos); se lee una pagina de cada dos. n=12-19 paginas por celda: intervalos anchos.
- Variantes en `nucleo.py` (no publicado): `defecto`, `sin`, `x<F>_<nucleo>` (pagina ampliada), `X<F>` (ademas lado de deteccion forzado), `d/D<F>` (detecta en la ampliada, reconoce desde la original), `pol<F>` (el reescalado real de Legere con tope F).
- Cache y corridas fuera del repo; scripts: `benchmark/resolucion/diminuta/` (no publicado).

## H0: estimador y oraculo
Altura medida por `alto_texto` frente a xh verdadera (sintetico, mediana por pagina): xh3 -> 3-4, xh4 -> 3-4, xh5 -> 5, xh6 -> 7, xh7 -> 7-9, xh8 -> 8, xh10 -> 9. El factor de hoy es 26/alto con tope 4: x4 para alto <= 6, x3.25 para 8, x2.4 para 11.

Oraculo por pagina (la mejor de {x1, 1.5, 2, 2.5, 3, 4} con la verdad), GT AJUSTE, CER:

| dpi (alto) | defecto | oraculo | x2 fijo | sin reescalar |
|---|---|---|---|---|
| 70 (8) | 0.0680 | 0.0557 | 0.0626 | 0.3142 |
| 50 (6) | 0.2032 | 0.1696 | 0.1853 | 0.7024 |
| 40 (5) | 0.3764 | 0.3168 | 0.3286 | 0.8702 |
| 30 (3-4) | 0.7137 | 0.5625 | 0.5786 | 0.9885 |

Un tope fijo x2 captura casi todo el oraculo; elegir el factor por pagina con un estimador mejor valdria como maximo 0.011-0.016 mas. La busqueda de politicas (U, T, C) sobre AJUSTE (`politica.py busqueda` (no publicado)) dio mejor C=2 en las 12 mejores filas (T y U irrelevantes en esas alturas).

## AJUSTE: factor y nucleo (GT, n=21, delta de CER contra `defecto`, IC95)
| dpi | x1.5 | x2 | x2.5 | x3 | x4 | X3 | X4 |
|---|---|---|---|---|---|---|---|
| 70 | +0.006 [-0.008,+0.018] | -0.005 [-0.013,+0.003] | +0.004 [-0.003,+0.012] | +0.009 [+0.001,+0.019] | +0.004 [+0.001,+0.008] | +0.003 | +0.004 |
| 50 | +0.013 [-0.022,+0.042] | **-0.018 [-0.033,-0.007]** | -0.010 [-0.025,+0.001] | -0.003 | -0.012 [-0.027,-0.003] | -0.003 | -0.007 |
| 40 | +0.018 [-0.043,+0.076] | **-0.048 [-0.070,-0.028]** | -0.028 [-0.043,-0.012] | -0.020 | -0.023 | -0.013 | -0.003 |
| 30 | -0.040 [-0.126,+0.056] | **-0.135 [-0.192,-0.080]** | -0.102 | -0.088 | -0.082 | -0.083 | -0.074 |

(`defecto` aplica x3.25 a x4 en estas alturas.) Con x2 fijo, contra x2 cubica en 50/40/30 dpi: Lanczos +0.022/+0.040/+0.034; lineal +0.014/+0.041/+0.049; Mitchell +0.008/+0.016/+0.033; B-spline +0.024/+0.067/+0.108; cubica+gauss 0.6 +0.013/+0.034/+0.045; PIL bicubica -0.005 [-0.007,-0.002]/-0.006/-0.003; Catmull-Rom -0.007 [-0.010,-0.003]/-0.006/-0.004. x1.75 y x2.25 dentro de +-0.01 de x2.

H1 (un remuestreo desde la original, `D2`) contra x2 cubica: cubica +0.010/+0.028/+0.052 de CER, Lanczos +0.043/+0.071/+0.093. La doble interpolacion no es el problema; lo que cuenta es la escala a la que el detector ve la pagina.

AJUSTE olmOCR (12-13 paginas): aprobadas `defecto` 0.798/0.776/0.202 a 150/100/70 dpi; `sin` 0.326/0.355/0.169; x2 0.787/0.737/0.213; a 70 dpi x1.5 llega a 0.303 (+10.1 puntos [+2.1,+18.3]).

## Sintetico (CER de bolsa de palabras contra la verdad)
AJUSTE (n=12), contra `defecto`: xh3 nada lee (0.97 en todas las variantes). xh4: sin reescalar 0.533 vs defecto 0.883 (-0.350 [-0.358,-0.340]); ampliar con deteccion a escala completa (X2-X4) 0.68-0.73; recorte desde la original igual que ampliar, asi que no es el reconocedor. xh5: sin 0.208 vs 0.256. xh6: x2 0.084 / X2 0.078 vs defecto 0.168 (-0.084 [-0.106,-0.062]). xh8: sin 0.011, x2 0.023, defecto 0.029. Oraculo xh6 0.076.

El sintetico a xh4-5 contradice a los bancos reales (donde sin reescalar es 4 a 5 veces peor): letra de 4-5 px en una foto con desenfoque 0.7 + JPEG q60 no tiene informacion que ampliar. Y `x2_cubic` (pagina ampliada a mano, 0.821 en xh4 AJUSTE) no coincide con `pol2` (el reescalado real con tope 2, 0.911): diferencia sin explicar (el camino de la receta/deskew/escalafon no es el mismo que leer un PNG ya ampliado). Queda pendiente.

## PRUEBA (una sola mirada) y politica adoptada: `pol2` = reescalado real con tope x2
GT (n=22), CER, delta contra `defecto` [IC95 pareado]:

| dpi (alto) | defecto | pol2 | delta | sin reescalar |
|---|---|---|---|---|
| 100 (11) | 0.0184 | 0.0181 | -0.0003 [-0.0027,+0.0016] | 0.0490 |
| 50 (6) | 0.0695 | 0.0731 | +0.0036 [-0.0019,+0.0089] | 0.4684 |
| 30 (3-4) | 0.6549 | 0.6366 | -0.0183 [-0.0379,+0.0015] | 0.9043 |

olmOCR `long_tiny_text`, fraccion de pruebas aprobadas, delta en puntos:

| dpi (alto) | defecto | pol2 | delta | sin reescalar |
|---|---|---|---|---|
| 150 (12) | 0.482 (n=19) | 0.535 | **+5.3 [+1.3,+9.8]** | 0.247 |
| 100 (8) | 0.402 (n=18) | 0.411 | +0.9 [-6.0,+8.5] | 0.131 |
| 70 (5-6) | 0.176 (n=19) | 0.141 | -3.5 [-8.3,+0.0] | 0.129 |

Sintetico PRUEBA (n=12): xh4 +0.029 [+0.018,+0.041] (peor), xh5 +0.052 [+0.034,+0.071] (peor), xh6 -0.067 [-0.088,-0.046] (mejor), xh8 -0.013 [-0.020,-0.006] (mejor); `sin` es la mejor variante en xh4, 5 y 8 del sintetico.

Lectura honesta: la ganancia de AJUSTE en GT (-0.135 a 30 dpi) se encogio en PRUEBA (-0.018, no significativa) y a 50 dpi cambio de signo (ns). Lo unico significativo en bancos reales es olmOCR a 150 dpi; en el sintetico gana xh6/8 y pierde xh4/5. No hay perdida significativa en ningun banco real ni en los vigilados (ver abajo).

**No empeora**: `h0_no_empeora.py` (no publicado) mide, sobre el GT 172 (limpia/leve/media/fuerte) a 300 y a 200 dpi (172 paginas x 2), cuantas reciben un factor > 2: **0**. A 200 dpi se reescala (35/43 limpias, x1.37) igual que antes: el cambio es bit a bit identico para ellas, y para cualquier pagina de alto >= 13 px. Solo cambian las paginas con letra < 13 px (<= ~100 dpi). UVDoc/foto: las fotos (`diag["foto"]`) no pasan por el reescalado, y las que lo hacen con alto >= 13 no cambian; no se corrio UVDoc.

Costo (CON CARGA, mediana de la razon pol2/defecto por lectura): GT 0.91 (menos pixeles), olmOCR 1.15 (ruido de carga; no es una cifra publicable). El tope x2 reduce el tamano de la imagen de trabajo hasta 4x en pixeles en el peor caso.

## Decision
Por defecto: tope de factor 2 (`ESCALA_MAX = 2.0`, `LEGERE_REESCALA_MAX` para cambiarlo; `4` restaura). Justificacion: mejora significativa en PRUEBA (olmOCR 150 dpi +5.3 puntos), sin perdida significativa en bancos reales, identico en las paginas de resolucion normal, imagen de trabajo mas chica. Reserva: el sintetico a xh4-5 empeora (+0.03/+0.05) y la discrepancia `x2_cubic` vs `pol2` no esta explicada; si el lider prefiere esperar la verificacion independiente, basta `LEGERE_REESCALA_MAX=4` o revertir la constante.

## Reproducir
```
python benchmark/resolucion/diminuta/generar_banco.py --salida CACHE/curva   # no publicado
python benchmark/resolucion/diminuta/correr_sint.py --dir CACHE/curva --cache CACHE/lec_sint.json --variantes defecto,sin,pol2 --ref300   # no publicado
python benchmark/resolucion/diminuta/puntuar_sint.py --dir CACHE/curva --cache CACHE/lec_sint.json --split prueba --variantes pol2,sin   # no publicado
python benchmark/resolucion/diminuta/bancos_reales.py leer --banco gt --cache C --dir D --dpis 100,50,30 --variantes defecto,pol2 --split prueba   # no publicado
python benchmark/resolucion/diminuta/bancos_reales.py puntuar --banco gt --cache C --dpis 100,50,30 --split prueba --base defecto --variantes pol2,sin   # no publicado
python benchmark/resolucion/diminuta/h0_no_empeora.py   # no publicado
```
(`LEGERE_CORPUS` y `LEGERE_OLMOCR` apuntan al corpus GT y a `bench_data` de olmOCR-bench; `LEGERE_MODELOS` al directorio de modelos.)

## Verificacion independiente (23-oct-2026)
Todo con `con_tope.py --gb 8`, una corrida a la vez, tiempos CON CARGA. Base = `pol4` (tope x4, el comportamiento anterior; se verifico que
equivale al `defecto` cacheado) contra `pol2` (el cambio). Una pagina cuyo factor es <= 2 en ambos se lee una sola vez (entrada identica).
Estadistica: delta de razon con IC95 por bootstrap de clusters Y prueba de permutacion por cambio de signo (`verif_stats.py` (no publicado)); el percentil
bootstrap con pocas paginas distintas de cero es optimista, la permutacion es la cifra a mirar. Scripts: `verif_*.py` en `diminuta/`.

**H1 (unidad del bootstrap): confirmada en parte.** La ganancia de olmOCR 150 dpi era del subconjunto de paginas que la variante leyo ("una de cada dos").

| olmOCR long_tiny_text, delta pol2-pol4 (puntos) | paginas | delta | IC95 pagina | p permutacion |
|---|---|---|---|---|
| 150 dpi, las 19 paginas de la variante | 19 | +5.3 | [+1.0,+10.0] | 0.127 |
| 150 dpi, 18 paginas NUEVAS de PRUEBA | 18 | -1.9 | [-6.1,+2.7] | 0.69 |
| 150 dpi, las 62 | 62 | +1.6 | [-0.7,+3.8] | 0.28 (por libro, n=21: 0.26) |
| 100 dpi, las 62 (AJUSTE -6.7, p=0.05) | 62 | -3.4 | [-7.1,-0.4] | 0.06 |
| 70 dpi, las 62 | 62 | -1.8 | [-4.3,+0.3] | 0.25 |

En el subconjunto, 6 paginas suben y ninguna baja, pero 3 paginas dan 8 de las 9 pruebas ganadas (netas). Con las 62 no hay mejora en ninguna resolucion.

**H2 (mecanismo a 150 dpi):** el alto medido es correcto (no hay paginas con alto mal medido). Las paginas que ganan tienen alto 10 (x2.6 -> x2.0, un cambio del 23 %, no del 8 %) o 6 (x4 -> x2); la unica pagina de alto 12 (x2.17 -> x2.0) da 0. Por clase de factor (150 dpi, 62 paginas): sin cambio 32 pag +0.0; alto 9-12 23 pag +3.2 (5 suben, 3 bajan); alto <= 8 7 pag +2.4 (1/1). A 100 dpi la misma clase "alto 9-12" da -10.3 (1 sube, 7 bajan): el signo cambia con la resolucion, es ruido de pocas paginas. El tope de lado (3200 px) no actua en estas paginas. Observacion de codigo: `dpi_efectivo` no se actualiza al reescalar (PNG sin dpi = 300), asi que el lado de deteccion es ~lado ampliado/2 (x4 -> el detector ve x2 la pagina original; x2 -> x1).

**H3 (x2_cubic 0.821 vs pol2 0.911 en xh4): NO es doble reescalado** (las variantes `x*` corren con `LEGERE_REESCALAR=0`; diagnostico: `alto_texto_px` y `reescalado` ausentes). Causa: el diagnostico se calcula ANTES de reescalar. La pagina ampliada a mano llega al diagnostico borrosa (`nitidez` 0.51, `borrosa=True`) y activa las recetas de borrosa y el nivel 2 (`nivel2_gano`, 17 re-OCR contra 9, 83 lineas contra 37); la que reescala el pipeline se diagnostica nitida (`nitidez` 4.49) y no las activa. Por eso en GT AJUSTE `x2_cubic` gana -0.135 a 30 dpi pero `pol2` contra `pol4` da +0.018: el factor no era lo que ayudaba.

| GT 172 limpia, CER | pol4 | pol2 (delta, p) | ampliar x2 ANTES del diagnostico (`pre2`) | `pre4` |
|---|---|---|---|---|
| 100 dpi, 43 bases | 0.0281 | +0.0006 (0.65) | PRUEBA -0.0005 ns | |
| 70 dpi | 0.0489 | +0.0021 (0.28) | PRUEBA -0.0019 ns | |
| 50 dpi | 0.1428 | +0.0025 (0.29) | PRUEBA -0.0087 (p=0.011) | -0.0049 (0.039) |
| 40 dpi | 0.2979 | +0.0087 (0.12); AJUSTE +0.0143 | PRUEBA -0.0374 (p<0.001) | -0.0057 ns |
| 30 dpi | 0.6872 | +0.0017 (0.86); AJUSTE +0.0181 | PRUEBA -0.1230 [-0.170,-0.067] | -0.0800 [-0.121,-0.034] |

`pol2` no mejora en ningun dpi (las 43 bases). `pre2`/`pre4` se eligieron mirando AJUSTE (`x2_cubic`) y se confirmaron UNA vez en PRUEBA (22 bases): ampliar antes de diagnosticar ayuda mucho a 30-50 dpi (`pre4` ya da -0.080 a 30 dpi; el tope x2 suma -0.043). Es la palanca real, pero no se integra aqui: mover el reescalado antes del diagnostico cambia las paginas de 200 dpi (x1.37) y exige la compuerta GT 172/13 casos.

**H4 (regimenes sinteticos nuevos, semilla 91, 10 paginas por celda, CER de bolsa de palabras; delta de pol2 contra pol4 [IC95], p de permutacion):**

| regimen | xh4 | xh5 | xh6 | xh8 |
|---|---|---|---|---|
| escaneo limpio (pol4 -> pol2) | .152 -> .148 (-.005 ns) | .040 -> .019 (**-.021**, p=.002) | .021 -> .011 (**-.010**) | .016 -> .013 ns |
| camara (blur .7, q60) | .884 -> .917 (**+.032**, peor) | .255 -> .294 (**+.039**, peor) | .161 -> .090 (**-.071**) | .023 -> .015 (**-.009**) |
| movil fuerte (blur 1.2, q40) | .986 -> .993 (**+.007**, peor) | .975 -> .979 ns | .858 -> .927 (**+.069**, peor) | .222 -> .237 ns |

La camara reproduce al pie de la letra el resultado de la variante (con otra semilla). El tope x2 gana en escaneo limpio, pierde en camara xh4-5 y en movil fuerte xh4/xh6: depende del regimen y no pasa la regla de "ningun banco pierde". `sin` reescalar: -0.35 en camara xh4, pero +0.62 en escaneo limpio xh4 (catastrofico). `pre2` (ampliar antes): gana en escaneo y camara xh4/6/8, igual que `pol2` en movil (pierde xh6 +0.069) y pierde camara xh5 (+0.046).

**H5 (bancos nuevos).**
- XFUND val (5 idiomas, 8 docs por idioma, reducido con INTER_AREA a alto ~6 y ~9 px), CER libre / F1 de palabras: factor 0.25 pol4 0.141 / 0.814 -> pol2 0.150 / 0.811 (dCER +0.009 [-0.008,+0.028], p=0.34); factor 0.4 0.078 / 0.888 -> 0.077 / 0.890 (-0.001, p=0.56). Neutro.
- GT 172 en las 43 bases a 5 resoluciones: arriba. olmOCR `old_scans` (44 paginas a 100/70/50 dpi): no informa, la letra mide >= 13 px y casi ninguna pagina cambia de factor (0 de 44 a 100 y 70 dpi, 1 a 50); 0.188/0.203/0.195 -> igual.
- Paddle 3.7 (`engine=onnxruntime`, pipeline v6 por defecto sin UVDoc, mismo runtime de la comparativa) sobre los mismos recortes: GT CER 100/50/30 dpi: Paddle 0.0433 / 0.3747 / 0.8911 contra Legere pol4 0.0281 / 0.1428 / 0.6872 (gana Legere, IC pareado excluye 0); olmOCR 150 dpi (30 paginas leidas): Legere 0.608 contra Paddle 0.467 (p=0.07); XFUND reducido: Paddle F1 0.870 / 0.917 y CER libre 0.106 / 0.059 contra Legere 0.814 / 0.888 y 0.141 / 0.078 (gana Paddle, dCER -0.035 y -0.019, significativo). Aviso: el texto de Legere de estas corridas es el de `lineas_confiables` (descarta dudosas), no el texto completo. Paddle sobre olmOCR quedo parcial (30 de 62 paginas, tiempo).
- No medidos: techo a 300 dpi en estas bases (se cita GT 172: 0.0477 `equilibrado`), UVDoc/SmartDoc con lectura real, pre2 en olmOCR/XFUND.

**Costo (con carga, mediana de la razon de ms pol2/pol4 por pagina con factor distinto):** GT 0.90, olmOCR 0.95, sintetico 0.54. Cumple <= 1.10, pero no es una cifra limpia.

**Decision.** Reglas fijadas de antemano: mejora significativa con la unidad correcta (NO: +1.6 ns con las 62 paginas; el +5.3 era del subconjunto), ningun banco pierde con significancia (NO: camara xh4/5 y movil xh4/6 sinteticos; olmOCR 100 dpi -3.4 p=0.06) y costo <= 1.10 (si). Se revierte `ESCALA_MAX = 4.0`; `LEGERE_REESCALA_MAX` queda como opcion documentada. Propuesta para el lider (no integrada): reescalar ANTES de diagnosticar (`pre4` ya da -0.080 de CER a 30 dpi en PRUEBA nueva; con tope x2, -0.123) y validarlo en la compuerta (GT 172 a 200/300 dpi, 13 casos, XFUND) y en el regimen movil.
