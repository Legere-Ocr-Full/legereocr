# Puerta de anclaje para la lectura del modelo de gráficos (22-oct-2026, opt-in)

**Piezas: (H1 puerta de anclaje, H3 tamaño mínimo, arreglos menores, concurrencia); H2 (layout como
puerta) NO se midió porque H1 separó.** Sin Paddle. Suite rápida: 3305 passed, 24 skipped (104 lentas deseleccionadas).

## El problema
`leer_grafico(img, modelo=True)` sobre una imagen que no es un gráfico devolvía una tabla del modelo con confianza alta
(8 de 9 negativos de la verificación; una miniatura de 40x30 dio 11 celdas). En páginas lo frena el layout V3 (clase
`chart`); en la llamada directa, nada.

## H1: puerta de anclaje
Idea: PP-Chart2Table devuelve SIEMPRE una tabla. En un gráfico real casi todas las etiquetas que emite (categorías y
series) están impresas y el OCR del propio recorte (`lineas = self._ocr_recorte_grafico(img)`, ya calculado) las ve; en una
foto o un párrafo no. La puerta mide la fracción de etiquetas ancladas (coincidencia difusa `difflib` >= 0.8 con ventanas
de largo n-1..n+1; números y años normalizados, «2,000» vale 2000 y 2.0; presupuesto de 40 000 ventanas y líneas de
> 160 caracteres solo exactas, para que una entrada hostil no dispare el costo). Código: `legereocr/graficos/puerta.py`,
cableado en `hibrido.leer_hibrido`. Costo medido: p50 4 ms, p95 17-24 ms, máx 120 ms por lectura (frente a 5-28 s del modelo).

La regla final suma tres condiciones, cada una con su motivo medido en AJUSTE:

| Condición | Valor | Qué atrapa |
|---|---|---|
| fracción de etiquetas ancladas | >= 0.5 | etiquetas inventadas («Center», «Top-Left», «Value») |
| etiquetas distintas | >= 3 | tablas de 1-2 etiquetas (una «Item» repetida; un párrafo con 1 palabra «anclada») |
| mediana de palabras por línea OCR | <= 3 | PROSA: el modelo copia palabras del párrafo y sí están impresas, así que el anclaje solo no basta |
| lado menor del recorte (H3) | >= 64 px | miniaturas: ni se llama al modelo (ahorra su tiempo) |

Bajo la regla sale la lectura de F2 con el aviso `modelo: descartado, <motivo>` (`Grafico.avisos`); `LEGERE_GRAFICOS_ANCLAJE=0`
la apaga, un número en (0, 1] cambia el umbral.

### Datos y protocolo
- **Negativos NUEVOS** (`negativos_doclaynet.py`): recortes Picture / Table / Text de 300 páginas de DocLayNet
  (`descargas/doclaynet`), semilla 70001, partición por COLECCIÓN (documentos de una colección nunca en AJUSTE y PRUEBA).
  AJUSTE: 18 Picture, 15 Table, 15 Text; PRUEBA igual. De las 36 Picture, 5 resultaron ser gráficos reales (revisión visual
  de una hoja de contacto; 2 líneas científicas, 1 barras, 1 anillo, 1 barras con degradado): se apartan como clase
  `grafico_doclaynet` (no son negativos). Quedan 31 Picture negativos.
- **Positivos AJUSTE** (datos nuevos, semillas distintas de las de la verificación): sintético español (autor, semilla 60001,
  n=60), sintético inglés (`generar_b.py` (no publicado), semilla 60002, n=40), PlotQA test (semilla 60003, 15 V + 15 H + 20 líneas, excluyendo
  los ids del autor y de la verificación).
- **Positivos PRUEBA**: los de la verificación (sintético A 60, B 60, PlotQA 100) y ChartQA val (37 = una de cada 10).
- **Control final**: los 9 negativos de la verificación + 15 sintéticos (`negativos.py` (no publicado), semilla 40500), por la ruta REAL.
  No se ajustó nada con ellos.
- Salvedad de método: antes de fijar la regla miré, de forma exploratoria, cifras de PRUEBA con 4 reglas candidatas (lo
  hice al construir `puerta_medir.py`). La regla se eligió después con el criterio mecánico de abajo, solo con AJUSTE; no
  cambió respecto de lo que las gráficas de AJUSTE ya indicaban.

### Elección en AJUSTE
Criterio: entre las reglas cuyo costo en positivos no crece, la que más negativos (foto + texto) rechaza.
El costo en positivos es el mismo (4 rechazadas) de 0.3 a 0.5 y crece desde 0.6; los negativos mejoran con cada condición.

| Regla (AJUSTE) | pos rechazados | Δ RMS-F1 pooled n=150 [IC95] | Picture 15 | Text 15 | Table 15 | gráficos reales 3 |
|---|---|---|---|---|---|---|
| sin puerta | 0 | 0 | 15 | 5 | 4 | 3 |
| solo anclaje u0.5 | 4 | -0.014 [-0.031, -0.001] | 7 | 3 | 4 | 1 |
| + >= 3 etiquetas | 4 | -0.014 | 2 | 1 | 4 | 1 |
| + prosa <= 3 palabras | 4 | -0.014 | 2 | 0 | 4 | 1 |
| **+ lado >= 64 (REGLA FINAL)** | 4 | **-0.014** | **2** | **0** | **3** | 1 |
| u0.7 con lo anterior | 5 | -0.020 [-0.042, -0.003] | 0 | 0 | 1 | 1 |

Las 4 rechazadas son de un solo banco (sintético español, imágenes degradadas): 2 eran lecturas malas del modelo (RMS-F1
0.21 y 0.18) y 2 eran buenas (0.97 y 0.68) cuyo OCR no leyó los años del eje. Ese es el costo real de la puerta. En AJUSTE
el costo pooled es borderline significativo (el IC no incluye 0 por 0.001); en PRUEBA no lo es.

## Resultado en PRUEBA (regla final, una sola evaluación)
Positivos, RMS-F1 del híbrido sin puerta contra con puerta, comparación pareada, IC95 por bootstrap:

| Banco | n | llama al modelo | rechazadas | sin puerta | con puerta | Δ [IC95] |
|---|---|---|---|---|---|---|
| Sintético A (verificación) | 60 | 24 | 2 | 0.851 | 0.851 | +0.000 [+0.000, +0.000] |
| Sintético B | 60 | 11 | 0 | 0.853 | 0.853 | +0.000 [+0.000, +0.000] |
| PlotQA nuevo | 100 | 73 | 0 | 0.756 | 0.756 | +0.000 [+0.000, +0.000] |
| ChartQA val (probable dato de entrenamiento) | 37 | 6 | 1 | 0.865 | 0.857 | -0.008 [-0.023, +0.000] |

**Compuerta: PASA** (ninguna caída significativa). Las 2 rechazadas del sintético A no cambian el RMS-F1 (con F2 puntúan igual que con el modelo). Una rechazada de ChartQA cuesta 0.008 de media.

Negativos (nuevos, DocLayNet; «entrega tabla del modelo»):

| Clase | sin puerta AJUSTE | con puerta AJUSTE | sin puerta PRUEBA | con puerta PRUEBA |
|---|---|---|---|---|
| Foto / dibujo (Picture) | 15/15 | 2/15 | 12/16 | **0/16** |
| Párrafo (Text) | 5/15 | 0/15 | 5/15 | **0/15** |
| Tabla en imagen (Table) | 4/15 | 3/15 | 11/15 | 7/15 |
| Gráfico real en DocLayNet (sin verdad) | 3/3 | 1/3 | 0/2 (el modelo no dio tabla) | 0/2 |

Foto + texto, juntas: PRUEBA 0 de 31 fabricadas con puerta (17 de 31 sin ella); AJUSTE 2 de 30 (20 de 30 sin ella). Las 2 de
AJUSTE son un diagrama de parámetros («k_x | 100») y un diagrama de una base de datos, ambos con texto impreso que ancla.

**Tabla-imagen frente a foto y texto.** Transcribir una tabla fiel NO es inventar: las tablas reales de DocLayNet que pasan
(10 de 30) llevan sus cabeceras y números impresos, y salen como `tabla_modelo` (es una tabla entregada como «gráfico»,
sin afirmar que sea un gráfico). La puerta no las distingue de un gráfico y no debe. Las que rechaza son las tablas de
1-2 etiquetas distintas o de muy poca etiqueta anclada.

**Control final** (los 9 negativos de la verificación, por la ruta real `leer_grafico(modelo=True)`): antes 8 de 9
fabricaban (2 fotos, 3 párrafos, 3 tablas sintéticas); ahora **0 de 9** (3 tablas: «solo 1 etiqueta»; 3 párrafos: «prosa,
mediana 11 palabras por línea»; fotos: «0/5 etiquetas impresas», «2 etiquetas», «sin tabla»). Los 15 sintéticos restantes
(blanca, ruido, tablero...) siguen en 0 celdas.

**H3, miniatura de 40x30** (ruta real): sin puerta 11 celdas con origen modelo (7.2 s); con puerta 0 celdas, el modelo NO se
llama (0.0 s) y el aviso dice `modelo: omitido, el recorte mide 40x30 px (lado menor < 64)`. El lado menor de los positivos
va de 207 a 650 px; los 5 gráficos reales de DocLayNet miden >= 122 px de lado menor; 3 de las 31 fotos negativas miden < 64 px. 64 es un piso de cordura, no medido
como umbral fino: en las medidas solo mueve 1-2 tablas de DocLayNet (3/15 frente a 4/15 en AJUSTE, 7/15 frente a 8/15 en
PRUEBA).

## H2 (layout como puerta en la llamada directa): no medida
Se pedía solo si H1 no separaba. H1 separa foto y párrafo (0 de 31 en PRUEBA) y no cuesta positivos significativos; el layout
añadiría su costo en ms y otra dependencia a una llamada que hoy no la tiene. Queda como opción si aparece un negativo que
H1 deje pasar (hoy: diagramas con texto impreso).

## Límites de la puerta (para no sobreprometer)
- No distingue un gráfico real de un diagrama con texto impreso y etiquetas que coinciden (2 de 30 negativos de AJUSTE).
- Rechaza gráficos reales con etiquetas compuestas o científicas (LaTeX, leyendas largas «A / B»): 2 de los 3 gráficos
  reales de DocLayNet de AJUSTE. Ahí la lectura del modelo ya era dudosa.
- Si el OCR no lee los rótulos de un gráfico legible (años rotados o imagen degradada), la puerta lo rechaza aunque el
  modelo lo leyera bien (2 de 150 positivos de AJUSTE con una lectura buena perdida; en PRUEBA, 2 rechazadas del sintético A sin efecto en el puntaje, 0 en B y PlotQA, y 1 de 37 en ChartQA, -0.008).
- Mide ETIQUETAS, no valores: un gráfico con etiquetas impresas y valores inventados pasa (la lectura de valores sigue
  siendo la del modelo: 4.5-6.8 % inventado en la verificación).

## Arreglos menores
- **Array vacío.** `np.zeros((0,0,3))`, `(5,0,3)`, 1-D, 2 canales, 4-D: `ValueError: leer_grafico: la imagen no es una matriz
  válida (forma (0, 0, 3)); se espera alto x ancho (gris) o alto x ancho x 3/4 ...` (antes error crudo de OpenCV). Test
  `test_leer_grafico_con_matriz_invalida_da_error_claro`.
- **`LEGERE_GRAFICOS_SEGUNDOS`.** `0.5`, `0`, `-5` se acotan a 1; `99999` a 3600, con aviso en el log (`legereocr.api`); `abc`,
  `nan`, `inf`, `1,5` caen a 120 con aviso. Test `test_segundos_del_modelo_de_graficos`.
- **CLI.** `Pagina.graficos` ya sale en `legere ocr --json` / `legere lote` como campo opcional `graficos` (como `tablas`), solo
  en las páginas que los tienen; con `--json-keys en`, `charts` (más las claves de `Grafico.a_dict`: `categories`,
  `category_name`, `series_name`, `values`, `doubtful`, `note`). `tipos.py` intacto. Tests en `tests/test_cli_json.py`.
  Documentado en `docs/CONFIGURACION.md` (`LEGERE_GRAFICOS`).

## Concurrencia: la diferencia NO era el tope de tiempo ni una carrera: era memoria
Hipótesis planteada (una imagen tocó los 120 s y salió `motivo="tiempo"`): **REFUTADA.** Nada en ninguna de las corridas
lleva el aviso de tiempo, y las dos instancias de la verificación tardaron 18 s en total.

Causa, leída del log de la verificación y reproducida con avisos y tope de tiempo de 900 s (`concurrencia_procesos.py`):

| Prueba (6 imágenes, 3 pasan por el modelo) | Resultado |
|---|---|
| Una instancia, dos pasadas en secuencia (1 proceso) | idénticas 6/6; 0 fallos; 27.0 y 24.3 s; proceso 4.36 GB |
| Dos PROCESOS a la vez, cada uno con `con_tope --gb 8` | A idéntica a la secuencial 6/6; B idéntica 6/6; 0 fallos; 46 y 45 s (con contención); 4.34 GB cada uno |
| Dos instancias en dos hilos de UN proceso, tope 8 GB (repite la verificación) | hilo 0 idéntico 6/6; hilo 1 (instancia nueva) idéntico 3/6: las 3 imágenes que pasan por el modelo salen con F2 y el aviso `modelo: fallo ModeloGraficoError: ... FusedMatMul ... Failed to allocate memory for requested buffer of size 805306368`; pico 7.94 GB |

Es degradación ordenada: una arena de ONNX Runtime no consigue 805 MB, `leer_hibrido` captura el error y entrega F2 con un aviso.
Dos instancias cargadas en un proceso (4.4 GB cada una) no caben en 8 GB. No hay carrera ni no-determinismo entre instancias
ni entre procesos. Lo que sí se mejoró: el aviso ahora añade `modelo: memoria insuficiente (una instancia ocupa ~4.4 GB; con
dos instancias en un proceso hace falta más del tope); se entrega la lectura de F2`. Recomendación: una instancia por proceso
o por hilos (una instancia compartida por dos hilos fue idéntica en la verificación).

## Reproducir
```
python -I benchmark/graficos/puerta/negativos_doclaynet.py <doclaynet> <salida>          # negativos nuevos
python -I benchmark/graficos/puerta/puerta_correr.py MODELOS BANCO SALIDA.json [--previo res.json] [--cada N]   # bajo con_tope --gb 8
python -I benchmark/graficos/puerta/puerta_medir.py CONFIG.json                          # rejilla y tablas de arriba (sin modelo)
python -I benchmark/graficos/puerta/e2e_puerta.py MODELOS BANCO SALIDA.json              # miniatura, matriz vacía, puerta apagada
python -I benchmark/graficos/puerta/concurrencia_procesos.py MODELOS BANCO SALIDA.json 6 2 [hilos2]
python benchmark/graficos/puerta/plotqa_ajuste.py ...                                    # PlotQA de AJUSTE (SEMILLA, EXTRA_USADOS)
```
Todo bajo `benchmark/con_tope.py --gb 8` (pico del trabajo de 1.1 a 6.6 GB; 7.94 GB solo en la prueba de dos instancias en un
proceso, que es el caso medido). Los bancos y las salidas quedan fuera del repo.
