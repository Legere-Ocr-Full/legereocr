# Perfil de tiempo por etapa de una pagina (equilibrado, ORT, 8 nucleos fisicos) - 21-oct-2026

Medido: E0, E1 y E2 (y los experimentos de GIL y candados); falta repetir E0/E1 con la máquina quieta para
cifras absolutas (ver «Medicion»). Herramienta: `benchmark/velocidad/perfil_etapas.py` (solo mide: envuelve funciones
desde el propio script, no toca `legereocr/`).

## Medicion (leer primero)

- Muestra: las 20 imagenes de `preparar_muestra.py --paso 9 --max 20` (la de `correr_recursos.py --modo estable`),
  perfil `equilibrado`, ORT, `LEGERE_ARENA=0`, afinidad `0x5555` (8 nucleos), bajo `con_tope.py --gb 8` (pico 1.4-2.3 GB).
- **La máquina estaba saturada**: con `monitor_cpu.py` (no publicado) la CPU total era 20-22 de 24 nucleos (la CPU ajena, 17-19
  nucleos equivalentes por los procesos mas pesados; 91-96 % en los nucleos medidos). El reloj salio 2.3-3.6 s/pag en
  vez de 1.05 y la CPU 5-7 s/pag en vez de 2.9. **Las cifras absolutas son «con carga»**; valen las proporciones por etapa
  y las razones pareadas A-B-B-A (4 iteraciones, mediana y rango).
- Tiempos por etapa: `perf_counter`; CPU de hilo: `time.thread_time` (el Python de esa etapa); CPU del proceso:
  `time.process_time` (incluye hilos de ORT; solo atribuible con una pagina en vuelo, es decir en la corrida secuencial).
  Reloj «propio» = sin las etapas anidadas. `X>ort_run` = tiempo dentro de `InferenceSession.run` llamado desde X.
- El bucle de la comparativa (`analizar` por imagen, `--hilos 8` = 1 worker x 8 hilos) procesa UNA pagina a la vez: el
  pool de workers no interviene. Eso se llama aqui `1x8s`.

## E0: tabla por etapa (1 worker x 8 hilos, secuencial; corrida con menos carga: 2.28 s/pag, 5.2 CPU-s/pag, 2.29 nucleos)

| etapa | reloj ms/pag | CPU proc ms/pag | CPU hilo ms/pag | nucleos | llamadas/pag | % camino critico |
|---|---:|---:|---:|---:|---:|---:|
| rec: ONNX (`rec>ort_run`) | 953 | 2981 | 843 | 3.13 | 15.6 | 41.9 |
| det: ONNX | 294 | 845 | 281 | 2.87 | 1.1 | 12.9 |
| preprocesado: corregir | 213 | 291 | 205 | 1.37 | 1 | 9.4 |
| ingesta: decodificar imagen | 129 | 130 | 130 | 1.00 | 1 | 5.7 |
| orden de lectura (Python) | 88 | 88 | 88 | 1.01 | 1 | 3.9 |
| det: partir en reglas | 84 | 91 | 84 | 1.08 | 1 | 3.7 |
| det: preproceso y DB (Python) | 81 | 83 | 77 | 1.03 | 1.1 | 3.5 |
| `_ocr_nucleo` propio (recortes, listas) | 79 | 88 | 79 | 1.10 | 1 | 3.5 |
| preprocesado: diagnostico | 59 | 66 | 55 | 1.14 | 1 | 2.6 |
| red de orden de lectura (ONNX, 0.1 llam/pag) | 54 | 181 | 46 | 3.32 | 0.1 | 2.4 |
| sin etiquetar (resto de `analizar`) | 48 | 81 | 38 | 1.70 | 1 | 2.1 |
| ingesta: lectura EXIF (reabre el archivo) | 47 | 45 | 45 | 0.97 | 1 | 2.0 |
| rec: Python (recortes, CTC) | 46 | 52 | 52 | 1.13 | 2.3 | 2.0 |
| orientacion (pagina + lineas, ONNX + Python) | 57 | 130 | 57 | 2.27 | 5.1 | 2.5 |
| resto (re-OCR, post, relaciones, anotar) | ~15 | ~25 | ~12 | - | - | ~0.7 |

Agrupado (misma corrida):

| grupo | Python ms | ONNX ms | reloj ms | % | nucleos |
|---|---:|---:|---:|---:|---:|
| reconocimiento | 46 | 953 | 1000 | 43.9 | 3.03 |
| deteccion (+ partir en reglas) | 164 | 294 | 459 | 20.1 | 2.22 |
| preprocesado | 272 | 0 | 272 | 11.9 | 1.32 |
| ingesta (decodificar, EXIF) | 176 | 0 | 176 | 7.7 | 1.00 |
| pegamento (`_ocr_nucleo`, `_pagina_ocr`, resto) | 161 | 0 | 161 | 7.1 | 1.35 |
| orden de lectura + post | 98 | 54 | 152 | 6.7 | 1.89 |
| orientacion | 28 | 30 | 57 | 2.5 | 2.27 |

La corrida con mas carga (3.57 s/pag) da las mismas proporciones: rec 46 %, det 19.5 %, preprocesado 11.4 %, ingesta 6.2 %.

**Lo que dice el E0**

- Python de un solo hilo = **41 % del reloj** (39 % en la otra corrida): durante ese tiempo no hay NINGUNA llamada a
  ONNX activa (perfil de concurrencia: 0 llamadas ONNX en 40 % del tiempo; 1 en 59 %). Ahi trabaja 1 nucleo de 8.
  El 59 % restante es ONNX, y solo usa 2.1-3.1 nucleos de los 8 hilos que tiene (rec: 15.6 llamadas de ~96 ms
  mediana, lote de 8 lineas).
- CPU de hilo del Python puro: 0.9-1.2 s/pag con carga. Con la CPU total de aquella medicion inflada ~2x respecto a la
  del máquina quieta (5-7 contra 2.9), el Python puro estaria hacia 0.45-0.6 s de los 1.05 s, es decir ~45-55 % del reloj
  (estimacion; la proporcion medida es 41 %).
- Candados: **0 adquisiciones con espera** en todas las corridas (`_candado_motores`, `_candado_escalada`,
  `_candado_beam`, `_candado_orden`, `_candado_precarga`, `_candado_hijo`, `_BLOQUEO_PDFIUM`), tambien con 4 workers
  y con una muestra convertida a PDF (render por pdfium). Los candados de los motores solo guardan la creacion de la
  sesion; la inferencia no se serializa.
- La ingesta de una imagen cuesta 176 ms/pag (decodificar 129 + EXIF 47, este reabre el archivo) en el hilo que
  alimenta el pool, y con 1 worker corre en serie con la pagina anterior.

## H2 (GIL y candados): refutada como cuello

- `py-spy record --gil` funciona en Windows (venv aparte). 4 workers x 2 hilos: GIL tomado ~3.0 s en toda la corrida, de
  los que ~1 s son imports y arranque; sobre ~18 s medidos = **~11 % de un nucleo**. 1 x 8: ~4 %. El Python tiene el GIL
  libre casi siempre (numpy, cv2 y ORT lo sueltan). Quien lo toma, en orden: recortes y preproceso del rec (~28 %),
  det (7 %), orientacion (6 %), el resto Python.
- Python puro 1 vs 2-4 workers (E0 con la ventana corregida, v1): CPU de hilo 916 ms/pag (1 worker), 913 (2x4), 1122 (4x2);
  reloj 945 / 969 / 1256 ms: sube con 4 workers, pero la CPU ajena era la misma y eso es lo esperable por competir por
  nucleos con ~20 nucleos ajenos; no hay etapa que se infle de forma que apunte a un candado.

## HALLAZGO: `analizar_lote` con archivos de una pagina solo usa la mitad de los workers

`lote._aplanar` emite, por archivo, `(i, pagina, cruda)` y luego `(i, fin, None)`. `PoolPaginas.mapear` cuenta los
marcadores `fin` dentro de la ventana de `workers` plazas (el marcador se resuelve al instante). Con imagenes sueltas,
la ventana de 2 workers es [pagina, marcador] = **1 pagina en vuelo**; con 3 workers, 2. Medido en la linea de tiempo:
con `workers=2`, cero instantes con 2 paginas procesandose (perfil de concurrencia: `pag1` 93 %, `pag2` 0 %) y la
decodificacion de la imagen siguiente empieza despues de terminar la anterior. La configuracion `auto` en 8 nucleos
(2 workers x 3 hilos) queda efectivamente secuencial. Con un PDF de varias paginas no hay marcadores intermedios y
la ventana si se llena. El bucle de la comparativa no pasa por el pool.

Correccion probada SIN tocar el paquete (variante `v1` del script: los marcadores no ocupan plaza): con 2 workers hay
2 paginas en vuelo ~70 % del tiempo y con 4 workers 3-4 ~60 %.

## E1: barrido pareado A-B-B-A, solo variables de entorno + variantes del pool

Razon contra `1x8s` (bucle de `analizar`, 1 worker x 8 hilos), misma iteración; 4 iteraciones; mediana (min-max).
Sufijos: `s` bucle de `analizar`; sin sufijo = `analizar_lote` actual; `a` = lote con la ventana corregida (v1);
`b` = v1 + hilo que decodifica la imagen siguiente (v2); `S` = `LEGERE_SPINNING=1`. Con carga (ver «Medicion»).

Lote 1 (base 1x8s = 3.37 s/pag, 6.52 CPU-s/pag):

| config | reloj s/pag | CPU s/pag | razon reloj | razon CPU |
|---|---:|---:|---:|---:|
| 1x8s | 3.37 | 6.52 | 1.00 | 1.00 |
| 1x8 (lote actual) | 3.30 | 6.45 | 0.98 (0.96-1.04) | 0.99 (0.99-1.06) |
| 2x4 (lote actual) | 3.67 | 6.33 | 1.06 (0.95-1.18) | 0.97 (0.89-0.99) |
| 4x2 (lote actual) | 2.62 | 6.18 | 0.72 (0.57-0.78) | 0.95 (0.81-0.98) |
| 2x4a | 2.69 | 7.01 | 0.67 (0.55-0.88) | 1.07 (0.92-1.08) |
| 4x2a | 2.48 | 7.04 | 0.74 (0.61-0.84) | 1.04 (0.92-1.23) |
| 2x4b | 2.91 | 6.98 | 0.82 (0.68-0.90) | 1.03 (0.85-1.22) |
| 4x2b | 2.46 | 7.48 | 0.68 (0.48-0.74) | 1.11 (1.09-1.18) |
| 3x2b | 2.91 | 7.54 | 0.80 (0.39-0.97) | 1.11 (0.96-1.23) |
| 1x8b | 4.12 | 7.61 | 1.04 (0.59-1.38) | 1.07 (0.99-1.23) |

Lote 2 (base 1x8s = 2.62 s/pag, 5.75 CPU-s/pag):

| config | reloj s/pag | CPU s/pag | razon reloj | razon CPU |
|---|---:|---:|---:|---:|
| 8x1a | 1.48 | 7.19 | 0.54 (0.41-0.60) | 1.22 (0.99-1.33) |
| 4x2a | 1.66 | 6.59 | 0.63 (0.48-0.66) | 1.14 (1.03-1.19) |
| 3x2a | 2.14 | 6.57 | 0.69 (0.50-0.91) | 1.03 (0.99-1.23) |
| 2x4a | 1.87 | 5.93 | 0.68 (0.54-0.75) | 1.06 (0.87-1.09) |
| 1x8S (spinning) | 4.08 | 20.41 | 1.28 (0.98-1.91) | 3.25 (2.97-4.19) |
| 4x2aS | 2.85 | 7.62 | 0.96 (0.46-1.19) | 1.20 (1.05-1.53) |

Lote 3 (base 1x8s = 6.79 s/pag, maquina aun mas cargada; rangos muy anchos, indicativo):

| config | razon reloj | razon CPU |
|---|---:|---:|
| 1x8s con `LEGERE_BATCH=16` | 0.76 (0.60-1.03) | 1.07 (0.91-1.08) |
| 1x8s con `LEGERE_BATCH=24` | 0.82 (0.64-3.32) | 1.14 (0.89-1.67) |
| 4x2a | 0.56 (0.39-2.42) | 1.22 (1.04-1.87) |
| 4x2a con `LEGERE_BATCH=16` | 0.61 (0.50-1.26) | 1.14 (0.94-2.06) |
| 4x2a con `LEGERE_BATCH=4` | 0.51 (0.28-1.32) | 1.00 (0.89-2.07) |
| 8x1a | 0.45 (0.17-1.16) | 1.13 (0.91-2.34) |

Lectura:

- Con el pool actual, `2x4` no mejora al bucle (1.06) y `1x8` tampoco (0.98): confirma que solo hay una pagina en vuelo.
  `4x2` actual ya gana (0.72) porque la ventana deja 2 paginas.
- Con la ventana corregida el reloj baja a **0.54-0.74** del bucle con CPU **1.03-1.22x**. Mas workers y menos hilos mejor:
  `8x1a` 0.54, `4x2a` 0.63-0.74, `2x4a` 0.67-0.68. La diferencia entre `2x4a` y `4x2a` cae dentro del ruido; `8x1a` es la
  mas rapida pero cuesta ~+22 % de CPU.
- El adelanto de decodificacion (`b`) no se distingue de `a` con la maquina saturada (0.82 contra 0.67 en 2x4; 0.68
  contra 0.74 en 4x2; 1x8b 1.04 contra 0.98). Con los nucleos peleados un hilo mas no se paga.
- `LEGERE_SPINNING=1` con la máquina saturada: reloj 1.28x y CPU **3.25x** en 1x8; en 4x2a no mejora (0.96 contra 0.63). La
  ganancia de 1.07 a 0.93 s/pag que cita el brief solo vale con nucleos libres; aqui no se pudo comprobar. No es candidato
  a defecto.
- Lote del reconocedor: 16 en un solo worker (0.76) y 4 con 4 workers (0.51) apuntan en la direccion «menos hilos por
  llamada o llamadas mas grandes», pero con rangos tan anchos no alcanzan para decidir.

## H3 (despertar de ORT en llamadas chicas): no demostrada con carga

Por llamada (1x8s): orientacion de pagina 5 ms (1 llamada), orientacion de lineas 13.8 ms mediana (3.1 llamadas/pag), rec
96 ms mediana (15.6 llamadas, 2.5 nucleos), det 402 ms (1.1 llamadas, 2.1 nucleos). Las llamadas chicas son <3 % del
reloj, y el reconocedor solo ocupa 2.1-3.1 de 8 hilos por llamada: el techo del rec no es el despertar sino que un lote de
8 lineas no da trabajo a 8 hilos. La prueba limpia del despertar (spinning contra no spinning con nucleos libres) exige el
máquina quieta.

## E2: ranking de ataques con la ganancia que predicen los numeros

1. **Corregir la ventana del pool para que los marcadores de fin de archivo no ocupen plaza** (`paralelo.mapear` /
   `lote._aplanar`). Ganancia medida con la variante: **-30 % a -35 % de reloj** a CPU +3-7 % (2x4a 0.67-0.68 contra el
   bucle; contra el lote actual en 2x4, 0.63). Solo toca `analizar_lote`/`iterar_lote`/servicio con imagenes sueltas; no
   cambia la calidad (mismas paginas, mismo orden). Es el unico cambio con numero sin disputa.
2. **Con (1), repartir los 8 nucleos en mas workers de menos hilos** (4x2 o 8x1 en lugar de 2x3 o 3x2 para lotes): otro
   **-5 a -20 %** (8x1a 0.54, 4x2a 0.63-0.74 contra 2x4a 0.67-0.68), con CPU +14-22 %. El motivo medido: el rec usa 2.5-3.1
   de 8 hilos por llamada y el 41 % de Python de un hilo queda tapado por otros workers. Se decide por variable de
   entorno (`LEGERE_WORKERS`, `LEGERE_INTRA`) o cambio de `perfiles.py`; conviene medirlo con la máquina quieta y
   con RAM por worker.
3. **Solapar la ingesta de la pagina N+1 con el det/rec de la N** (decodificar o renderizar en un hilo aparte, y leer el
   EXIF sin reabrir el archivo): el techo es la ingesta, 176 ms/pag de 2.28 s = **7.7 %** (6.2 % en la otra corrida; hacia
   10-13 % de 1.05 s con la máquina quieta), solo para 1 worker. Con la ventana corregida y varios workers ya queda tapada.
   Medido con carga: no se distingue (`b` contra `a`). Menor y no demostrado; el EXIF duplicado (47 ms) se puede quitar solo (-2 %).

No clasificado: reducir el Python de un hilo por pagina (preprocesado 12 %, det Python + partir en reglas 7 %, orden de
lectura 4 %, pegamento 7 %): cada punto vale ~1 % y se tapa con workers; el 41 % solo importa con 1 worker.

## Reproducir

```
python -I -X utf8 benchmark/comparativa/preparar_muestra.py LISTA.json --paso 9 --max 20
python -I -X utf8 benchmark/con_tope.py --gb 8 -- python -I -X utf8 benchmark/velocidad/perfil_etapas.py e0 LISTA.json E0.json --workers 1 --intra 8 --modo seq
python -I -X utf8 benchmark/velocidad/perfil_etapas.py informe E0.json
python -I -X utf8 benchmark/con_tope.py --gb 8 -- python -I -X utf8 benchmark/velocidad/perfil_etapas.py e1 LISTA.json E1.json --configs 1x8s,1x8,2x4,4x2,2x4a,4x2a,8x1a --iteraciones 4
```
Variable `LEGERE_MODELOS` apuntando a la carpeta de modelos del repo principal. Monitor de CPU ajena:
`monitor_cpu.py SALIDA.jsonl SEGUNDOS` (no publicado) en paralelo.
