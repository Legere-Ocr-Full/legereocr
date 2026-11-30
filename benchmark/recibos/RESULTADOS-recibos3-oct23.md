# Recibos fotografiados, tercera tanda (23-oct-2026)

**Alcance: 6 de 7 piezas. Sin medir: la hipotesis 2 de la parte B (unir palabras de una fila a traves de un hueco grande) no se midio por separado (el agrupado por centro-y ya las une); la verificacion independiente (otro proceso) esta en la seccion final.**

Piezas: (1) compuerta pre-OCR por geometria de cajas + ruta directa, por defecto con kill-switch; (2) falsos positivos en 6 bancos; (3) CORD con banco PRUEBA nuevo; (4) metrica de filas y variantes de agrupado; (5) fila Paddle en CORD; (6) techo (cajas de la verdad).

## Parte A: ruta directa de tickets

### Que hace
Tras diagnosticar, `Legere` detecta a lado 800 SIN reconocer (`detectar_reducido`, 110-220 ms), calcula rasgos de las cajas y, si la compuerta dice ticket, lee la pagina UNA sola vez con la config de recibo (`rec_v6_small`, sin `pre.corregir`), reutilizando la orientacion y el diagnostico ya hechos. Si no dispara, la salida es la de siempre. Kill-switch: `LEGERE_RECIBO_DIRECTO=0`. No actua con `idioma=` ni con un reconocedor fijado por el usuario.

### Compuerta (hipotesis 1: geometria de deteccion; las 2 y 3 no hicieron falta)
Todos los rasgos son invariantes a la escala. Regla final (todas a la vez): 6 <= cajas <= 60; 0.03 <= cobertura <= 0.25; fraccion de cajas cortas (ancho/alto < 4.5) >= 0.60; alineacion a la derecha de la columna de importes >= 0.55; ancho del texto >= 0.40 de la imagen; centro-x medio entre 0.40 y 0.65; alto/ancho >= 1.0; lado de la imagen >= 600 px.

Historia honesta de la calibracion: con la primera compuerta dispararon tickets chicos dentro de una foto grande (SmartDoc) y salieron peor directos (CER +0.05 a +0.10), porque ahi el recorte y aplanado de `pre` hacen falta; los rasgos de ancho y centro los excluyen. Con `derecha >= 0.45` quedaba 1 falso positivo (una carta rala y girada de SmartDoc, CER 0.077 a 0.49); se subio a 0.55 (la carta esta en 0.50) y se re-verifico todo.

### Falsos positivos (compuerta final, pipeline completo)
| Banco | Paginas | Dispararon |
|---|---|---|
| GT 172 (muestra) | 45 | 0 |
| XFUND | 38 | 0 |
| OmniDocBench | 25 | 0 |
| 13 casos | 13 | 0 |
| UVDoc | 25 | 0 |
| SmartDoc | 30 | 0 |

Ademas, sobre los rasgos de 440 imagenes (GT 172 completo, XFUND 150, Omni 50, casos, UVDoc, SmartDoc) la regla da 0 disparos. Las paginas que no disparan salen idénticas (comparadas con la ruta apagada, en la compuerta intermedia: 100 %).

Costo en paginas que NO son ticket (mediana B/A, compuerta intermedia, intercalado en un proceso; con carga de la máquina, solo vale el cociente): GT 1.03, XFUND 1.03, Omni 1.00, UVDoc 0.94, SmartDoc 0.98, 13 casos 1.13 (recortes diminutos; de ahi el piso de 600 px). Dentro del 1.10 pedido salvo los 13 casos, que se tratan con el piso de lado (re-medicion final no intercalada: sin disparos, mismo codigo en el camino sin disparar).

### CORD (alf = presencia de valores de la verdad; A = ruta apagada, B = encendida; IC95 pareado)
| Banco | alf A | alf B | delta | disparo |
|---|---|---|---|---|
| aj (ajuste) | 0.920 | 0.958 | +0.038 [+0.015, +0.067] S | 82/100 |
| pr (ajuste) | 0.888 | 0.926 | +0.038 [+0.018, +0.062] S | 68/100 |
| tr (ajuste) | 0.921 | 0.952 | +0.030 [+0.010, +0.052] S | 74/100 |
| **t2 (PRUEBA nueva, vista una vez)** | 0.909 | 0.948 | **+0.039 [+0.023, +0.058] S** | 72/100 |

Notas: t2 = filas 100-199 de CORD train (1 imagen repite una de `tr`). La primera lectura de t2 (compuerta con derecha 0.45) dio +0.041 [+0.025, +0.060]; la de la compuerta final es la de la tabla (solo se re-leyo por haber endurecido la compuerta con datos de SmartDoc, no de CORD). Recall de la compuerta final: 68-82 %. Tiempo: con la compuerta intermedia, intercalado, 3.1 a 1.7 s/img (aj), 2.2 a 1.4 (pr), 2.1 a 1.3 (tr), t2 2.1 a 1.26 (0.60x): la ruta directa lee una vez en vez de dos; en las no disparadas B/A 1.01-1.10.

Veredicto A: cumple la regla fijada de antemano (mejora significativa en PRUEBA nueva, ningun banco pierde, costo <=1.10x en no-ticket salvo recortes diminutos ya protegidos, <=1.0x en tickets). Queda ENCENDIDA por defecto con kill-switch. Limite aceptado: tickets chicos dentro de una foto grande (y los de mesa roja) NO disparan y siguen el camino de siempre.

### Paddle y techo en CORD (pr, 100 imagenes, Paddle con ONNX Runtime bajo `con_tope` 8 GB y vigilante de 150 s por imagen)
| Sistema | alf |
|---|---|
| Legere ruta apagada (A) | 0.888 |
| **Legere ruta directa (B)** | **0.926** |
| Paddle mobile v5 (`mejor`) | 0.905 (frente a la ruta apagada +0.017 [-0.015, +0.049], no significativo) |
| Paddle det server v5 (`servidor`) | 0.765 (15 de 100 imagenes fallaron/agotaron tiempo y cuentan como vacias; pico 6.3 GB) |
| Techo t2: cajas de la verdad, lector por defecto | 0.930 |
| Techo t2: cajas de la verdad, `rec_v6_small` | 0.966 |
(El techo es de t2, no de pr; para pr el informe anterior da 0.912 / 0.972.) La ruta directa en t2 (0.948) queda a 0.018 del techo con el mismo lector.

## Parte B: asociacion por filas
Metrica sin LLM (`filas_puntuar.py`): fraccion de filas de la verdad (`row_id`, nombre + precio) que quedan enteras en UNA linea sin mezclar otras (`exacta`), emparejamiento difuso por texto (no depende del marco de coordenadas; el mapeo de cajas de la verdad al marco del pipeline no es invertible en ~55 % de las paginas por el desdoblado de foto).

Con la ruta directa encendida (nombre + precio):
| Banco | Markdown antes | Markdown ahora | Layout-texto | Techo (cajas verdad) |
|---|---|---|---|---|
| aj | 0.73 | 0.80 | 0.858 | 0.916 |
| pr | 0.71 | 0.805 | 0.827 | 0.926 |
| tr | 0.74 | 0.838 | 0.869 | 0.969 |
| t2 | n/m | 0.796 | 0.887 | 0.923 |

Con TODOS los elementos (cantidad incluida) la tasa exacta baja a 0.54-0.69 en layout: el detector pierde la cantidad «1» (36 % sin caja); es perdida de deteccion, no de agrupado.

Hallazgos:
- Anatomia del fallo (layout, nombre + precio): exacta 85 %, no leida 6.5 %, mezclada con otra fila 3.8 %, partida contigua 1.7 %, el resto distancias 2-3. El agrupado propiamente falla en ~8 %.
- Hipotesis 1 (tolerancia vertical adaptada a inclinacion/curvatura) e hipotesis 3 (inclinacion/banda solo para agrupar): con cajas de la verdad suben el techo (0.92 a 0.97-0.99), pero sobre la salida real el delta de `exacta` es aj -0.009 ns, pr +0.026 [+0.003, +0.058] S, tr 0.000: agrupado, ns. El desdoblado de foto ya aplana la inclinacion. NEUTRAL: se queda solo como laboratorio (`filas_lab.py`), no entra a produccion.
- Palanca real: el Markdown emparejaba «campo: valor» y partia las filas de un ticket. Para paginas marcadas `recibo_directo`/`recibo_auto` el Markdown sale ahora por filas (`filas_compactas`: segmentos de la fila unidos con dos espacios; `OpcionesMd.filas_ticket`, por defecto True): Markdown 0.73/0.71/0.74 a 0.80/0.805/0.84. Las paginas no marcadas son byte a byte iguales.
- Orden de lectura en GT 172, OmniDocBench y XFUND: no cambia por construccion (ninguna pagina de esos bancos dispara; el Markdown por filas solo afecta paginas marcadas).

## Reproducir (rutas relativas al repo; `<py>` = python del venv)
```
<py> -I benchmark/con_tope.py --gb 8 -- <py> -X utf8 benchmark/recibos/compuerta_rasgos.py --lista L.json --salida R
<py> -I benchmark/con_tope.py --gb 8 -- <py> -X utf8 benchmark/recibos/compuerta_comparar.py --lista L.json --salida R [--solo-b]
<py> -I -X utf8 benchmark/recibos/puntuar.py --banco BANCO --base R/A/x R/B/x
<py> -I benchmark/con_tope.py --gb 8 -- <py> -X utf8 benchmark/recibos/filas_correr.py --raiz BANCOS --salida R --bancos aj,pr,tr,t2
<py> -I -X utf8 benchmark/recibos/filas_lab_correr.py --raiz BANCOS --corridas R --bancos aj --largo-min 3
<paddle-py> benchmark/recibos/paddle_vigilado.py --config mejor|servidor --trabajo T.json --salida R --sufijo _cord --timeout 150   # bajo con_tope, PP_ENGINE=onnxruntime
```

## Verificación independiente (23-oct-2026, otro proceso)

Método: A (apagada) y B (encendida) INTERCALADAS imagen a imagen en el mismo proceso (`verif_comparar.py`), bajo `con_tope` de 8 GB, con la máquina cargada (los tiempos valen como cociente). Scripts nuevos en `benchmark/recibos/`: `verif_comparar.py`, `verif_puntuar_wr.py`, `verif_resumen.py`, `verif_compuerta_corpus.py`, `verif_forzado.py`, `verif_hostil.py`. Corpus real: solo conteos y números, sin nombres ni texto.

**Veredicto: cumple la regla fijada de antemano; la ruta directa pasa a ENCENDIDA por defecto (`LEGERE_RECIBO_DIRECTO=0` la apaga).** Con una limitación grande: el recall de la compuerta es bajo.

### 1. Costo en páginas que no son tickets (B/A, suma de tiempos, sin disparos)
| Banco | Páginas | B/A | Mediana |
|---|---|---|---|
| GT 172 | 170 | 1.059 (+226 ms/pág sobre 3.85 s) | 1.041 |
| OmniDocBench (50) | 48 | 1.004 | 1.036 |
| Corpus real A, escaneadas (PDF e imagen) | 48 | 0.958 | 1.009 |
| Corpus real B, escaneadas | 76 | 1.034 | 1.038 |
| WildReceipt, no disparan, lado >= 600 | 219 | 1.015 | 1.015 |

Dentro de 1.10 en todos (el p90 por página llega a 1.2-1.5 por ruido de carga). Las páginas con texto nativo de un PDF no pasan por la compuerta (no hay OCR). Mejora aplicada, sin pérdida de decisión: el filtro barato `pasa_filtros_baratos` salta la detección de la compuerta en páginas horizontales (el criterio `alto/ancho >= 1.0` se decide antes de detectar); prueba de equivalencia en `tests/test_recibo_directo.py`. La detección reducida de la verificación de giro NO sirve para reutilizar: solo corre cuando el clasificador propone un giro (rara vez), así que en el caso común no hay detección previa.

### 2. Falsos positivos en corpus real (solo la compuerta, SIN la orientación previa, todas las páginas escaneadas)
| Corpus | Documentos | Páginas | Nativas (no aplica) | Evaluadas | Disparos |
|---|---|---|---|---|---|
| A | 33 | 675 | 125 | 547 | 0 |
| B | 65 | 4443 | 3247 | 1196 | 4 (2 documentos; 0.33 % de las evaluadas) |

Los 4 disparos de B son tablas de precios de 43-54 cajas (cortas 0.63-0.80, derecha 0.64-0.92). Lectura B contra A: confianza A 0.983-0.994 y B 0.974-0.998; CER de B contra A 0.006-0.029. Con un árbitro independiente (perfil `maximo` + `rec_v6_medium`) A queda más cerca en las 4 (CER 0.003-0.028 contra 0.006-0.035: B peor por 0.3 a 1.0 puntos), salvo que en una página B acierta 8 dígitos más. Costo por página 1.10-1.33x. Inocuo en agregado (-0.003 puntos sobre las evaluadas) pero NO cero: es el costo conocido de la compuerta. Casi-disparos (fallan un solo criterio): 20 de 547 en A y 39 de 1196 en B, sobre todo por `cortas` (28) y `derecha` (8); hay margen.
Otros bancos con el mismo recuento (compuerta sola): XFUND 250, SmartDoc 30, UVDoc 50, OmniDocBench 50, 13 casos 20 evaluados: 0 disparos. CORD (100): 69 disparan (la misma cifra del autor).

### 3. Tickets reales distintos de CORD: WildReceipt (PRUEBA fresca, nunca vista)
Fuente: archivo `wildreceipt.tar` del reparto oficial de MMOCR (OpenMMLab), HTTPS, sha256 `f47646e16033d95c85a0b3a180a39d90cc354a729e51a280211b2fe7cae532bd`, extraído con comprobación de zip-slip. SROIE exige registro en el sitio del concurso: no se descargó. Se usan las 472 imágenes de `test.txt` (442 verticales, 246 con lado >= 600, 226 chicas; tickets de tienda fotografiados, variedad de tamaño, arrugas, térmicos). Métrica: `alf` = fracción de anotaciones de la verdad (sin `Ignore`) presentes literales en la salida; `alf_val` solo las de valor; `difusa` = `partial_ratio` medio.

| Estrato | n | alf A | alf B | delta alf | alf_val | difusa |
|---|---|---|---|---|---|---|
| Disparó | 27 | 0.914 | 0.964 | **+0.0505 [+0.0355, +0.0657] S** | +0.041 [+0.023, +0.061] S | +0.0063 S |
| No disparó | 445 | 0.848 | 0.848 | 0.000 (445/445 idénticas) | 0 | 0 |
| Todas | 472 | 0.852 | 0.855 | +0.0029 [+0.0016, +0.0043] S | +0.0023 S | +0.0004 S |

De las 27: 20 mejoran, 7 igual, **0 empeoran**. Tiempo en las que disparan: 0.70x (suma), mediana 0.87x. Recall: 27 de 246 con lado >= 600 (11 %). La ganancia por imagen es grande, pero casi no hay imágenes: **el límite es la compuerta, no la ruta.**

Qué se pierde por lo que no dispara (`verif_forzado.py`: ruta directa forzada en las 219 de WildReceipt que la compuerta dejó fuera, solo laboratorio):
| Estrato | n | alf A | alf forzado | delta |
|---|---|---|---|---|
| Todas | 219 | 0.887 | 0.935 | +0.048 [+0.036, +0.063] S (139 mejoran, 20 empeoran, peor -0.19) |
| Chicos dentro de una foto grande | 23 | 0.824 | 0.900 | +0.075 [+0.012, +0.147] S |
| Largos (alto/ancho >= 2) | 14 | 0.928 | 0.960 | +0.032 [-0.000, +0.081] ns |
| Horizontales | 16 | 0.878 | 0.943 | +0.065 [+0.028, +0.111] S |

Es decir: en recibos reales de tienda la ruta directa gana también en los tickets chicos dentro de una foto, que la compuerta excluye por la calibración con SmartDoc. Cuidado: con forzado se pierde la protección contra documentos; el siguiente paso es ensanchar la compuerta (ancho, centro, vertical) contra los falsos positivos de GT, XFUND, Omni, SmartDoc y los corpus reales, no quitarla. Pendiente para otro proceso.

### 4. Robustez
`verif_hostil.py`: 13 imágenes degeneradas (negra, blanca, ruido, ajedrez de 4 px, franjas de 1 px, 601x3, mitad negra, gris sin canal, rampa, ticket sintético limpio y con ruido, ticket chico sobre una mesa): 0 excepciones nuevas, las que no disparan salen idénticas a la ruta apagada, el ticket sintético dispara y lee igual. Pruebas sin modelos: cajas con NaN, infinito, área cero, invertidas, fuera de imagen y dimensiones nulas (la compuerta no dispara o lanza `ValueError`, que `_recibo_directo` atrapa), y un detector que lanza deja el camino normal.

### Cambios de la verificación
Por defecto ENCENDIDA (`recibo_auto.directo_activo`: solo `0` la apaga), `pasa_filtros_baratos`, pruebas y fila de `docs/CONFIGURACION.md`. Advertencia operativa: la primera página que dispara carga `rec_v6_small`; sin el modelo y sin red, el camino normal con un aviso.
