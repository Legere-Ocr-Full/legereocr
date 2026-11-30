# Expediente (20-oct-2026): firmas visuales, comparar, casillas

Alcance: firmas y comparar con medicion completa; casillas: sin regla nueva (ver 3).
Solo conteos y metricas de lo real; ni nombres ni contenidos. IC95 por bootstrap de PAGINAS (pareado en los deltas).

## 1. Firmas visuales: verificacion del cambio «la zona del rotulo termina antes del rotulo vecino»

Generador propio `firmas_vecinos.py`: 60 paginas, 816 bloques (431 firmados, 385 no, 207 vacios junto a un firmado); filas de 1, 2 y 3
columnas, rotulos largos, vecinos con desnivel, marcas que casi tocan al vecino, 4 modos de escaneo. Semillas 120000+ (las 110000+ ya se usaron en una verificacion anterior). Cuatro estados: version previa al cambio, version con el cambio (ambas sobre la base de entonces), y version actual con y
sin el arreglo (revertido). Estado `si` = firmado; alerta = `si` o `dudoso`.

| version | P(si) | R(si) | falsa alarma (no firmados en alerta) | recall de alerta |
|---|---|---|---|---|
| padre | 1.000 (9/9) | 0.021 [0.004,0.044] | 0.143 [0.096,0.195] | 0.617 [0.556,0.675] |
| con el cambio | 1.000 (9/9) | 0.021 | 0.065 [0.037,0.098] | 0.701 [0.644,0.755] |
| actual sin el arreglo | 0.961 [0.919,0.991] | 0.227 [0.186,0.270] | 0.148 [0.101,0.199] | 0.682 [0.631,0.731] |
| actual | 0.960 [0.919,0.991] | 0.225 [0.184,0.268] | 0.070 [0.042,0.103] | 0.738 [0.688,0.786] |

Efecto aislado (actual contra actual sin el arreglo): `si` sin cambio (dP -0.000 [-0.002,0], dR -0.002 [-0.007,0]); falsa alarma
**-0.078 [-0.121,-0.040]**; recall de alerta **+0.056 [+0.029,+0.083]**. Los `si` en vacios junto a firmado: 0/207 antes y 2/207 con
la version actual, con o sin el arreglo (no vienen de el). Por columnas, con la version actual: 1 col P 1.00; 2 col P 0.92 (2 falsos); 3 col P 0.96 (2 falsos);
rotulo largo P 0.95 (1 falso).
**Veredicto: verificado.** El arreglo no toca `si` y corta a la mitad la falsa alarma de `dudoso` sin perder recall de alerta. Nota
aparte: la version previa apenas daba `si` (R 0.02): lo que sube el recall a 0.22 son los cambios posteriores, no este.

### Firmas reales: por que ninguna sale en `si`
Corpus real (solo lectura): 91 PDF, 177 paginas (las 2 ultimas de cada uno), 14 rotulos: `dudoso` 5, `no` 9, `si` 0. Etiquetados a ojo
sobre recortes (fuera del repo): 4 firmados y 10 vacios. Estados: los 4 firmados salen `dudoso` (0 en `si`); de los 10 vacios, 9 `no` y 1
`dudoso` (tabla de texto girado). **En 14 de 14 rotulos no hay ninguna figura en la zona** (0 firma, 0 otras): la firma real toca las
rayas de la tabla o el sello, no queda aislada y el clasificador de figuras (que trabaja sobre componentes) no la ve; `si` exige una
figura `firma`. La tinta sin explicar de los firmados va de 0.004 a 0.058 y la del vacio dudoso es 0.090: **la tinta no separa**.
Criterio propuesto (NO implementado, sin positivos para medirlo: son 4): medir la tinta de trazo (esqueleto, ramificaciones, curvatura)
en la zona tras quitar rayas y texto, en vez del area; necesita un corpus real con decenas de firmas etiquetadas para fijar el umbral.

## 2. Comparar documentos

El 0.45 de precision es anterior a una correccion posterior; hoy es 0.61-0.78 segun la mitad. Banco nuevo `comparar_fp.py` (semillas 130000+): 40
paginas reales (de atras hacia adelante), 24 sinteticas con ediciones y 48 benignas (reflujo de lineas, guion de fin de renglon, formato
de cifras con miles/decimales, escaneo ruidoso). Mitad par = ajuste, impar = confirmacion.

**Causas de los falsos.** Las 48 benignas dan **0 falsos** (reflujo, guiones, formato de cifras y ruido ya estan cubiertos). Todos los
falsos son de paginas reales: en nativo-contra-escaneo 75 falsos en 40 paginas: agregado 45 (texto del escaneo que la capa nativa no
tiene: logos, direcciones, sellos, graficos; 10 en el 15 % superior, 12 en el 12 % inferior, 23 en el cuerpo), quitado 13, modificado 9
(lectura de recuadros y numerales), cifra 6, movido 2. Escaneo-contra-escaneo: modificado 12, quitado 9, cifra 6, agregado 5 (ruido de OCR
real). La confianza no sirve contra los agregados: los falsos tienen confianza ~1.0.

Filtros (post-filtros sobre la comparacion; variante contra base, por pagina):

| filtro | ajuste: falsos/pag (edicion vs escaneo) | recall | confirmacion: falsos/pag | recall |
|---|---|---|---|---|
| **cabecera 15 % de cualquier largo** | -0.30 [-0.50,-0.10] | igual | -0.20 [-0.40,-0.05] | igual |
| ademas pie 10 % | -0.60 [-1.00,-0.25] | -0.15 aciertos/pag [-0.30,0] | -0.30 [-0.55,-0.10] | -0.25 [-0.45,-0.05] |
| confianza < 0.99 baja a incierto | -0.90 [-1.50,-0.40] | -0.65 [-1.00,-0.35] | -0.35 [-0.70,-0.10] | -0.50 [-0.95,-0.15] |
| persistir en 2.a lectura (perfil minimo) | -0.05 [-0.15,0] | 0 | -0.05 [-0.15,0] | -0.05 [-0.15,0] |

Precision de la cabecera: ajuste 0.611 -> 0.645, confirmacion 0.778 -> 0.814 (IC95 de cada una ~ +-0.12: la mejora de precision en si no es
significativa; la baja de falsos por pagina si). En nativo-contra-escaneo sin cambios: -0.35 [-0.55,-0.15] y -0.20 [-0.40,-0.05] por pagina.
El pie y la confianza pierden ediciones (la nota agregada al final del banco cae en el pie), la segunda lectura no aporta y cuesta otro OCR.
**Veredicto: opt-in `LEGERE_COMPARAR_CABECERA=0.15`** (gana en las dos mitades sin perder recall; no a defecto: precision no significativa).
Implementada en `_suelto_sin_respaldo`; reproducida con la libreria real (mismas cifras). Quedan ~1.2-2.5 falsos por pagina de
nativo-contra-escaneo: texto de imagenes en el cuerpo, que solo la geometria del PDF (imagenes) distinguiria; `comparar_documentos` no la recibe.

## 3. Casillas: regla para la «O» suelta
La propuesta citada ya esta APLICADA y verificada en la version medida (por defecto, no bajo `LEGERE_CASILLAS_FP`): hueco a ambos lados < 0.6
anchos de marca mas la senal de linea base (verificada: recall en apretados +0.007 [+0.004,+0.011], 0 falsos
nuevos). Falsos en texto 80 -> 13 (confirmacion), 18 -> 9 (ajuste). Los casos sin resolver (la «O» pegada a un solo lado, la `X` suelta) cuestan
4-10 puntos de recall de casillas redondas con el hueco solo; no se midio una variante con la linea base por falta de tiempo. Sin cambios.

## Reproduccion
```
python benchmark/expediente/firmas_vecinos.py gen --salida D && ... run --raiz RAIZ --datos D --salida s.json && ... tabla --rutas a.json b.json --nombres a b
LEGERE_CORPUS_REAL="carpeta;carpeta" python benchmark/expediente/firmas_real.py correr --salida D2
LEGERE_CORPUS_REAL=... python benchmark/expediente/comparar_fp.py gen --salida D3 ; ... ocr --raiz . --datos D3 ; ... medir --variante banda ... ; ... stats base.json banda.json --mitad 1
```
Corridas con `benchmark/con_tope.py --gb 8` (pico 1.9 GB).
