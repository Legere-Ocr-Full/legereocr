# Verificación independiente del arena del reconocedor y H2 opt-in (oct-20)

Verificaciones: texto, corrida larga, anchos adversariales e interruptores; y la parte 2 completa (código opt-in,
tests, corrida larga H2, tiempo H1 vs H2 «con carga»).
Veredictos: texto VERIFICADO; plateau VERIFICADO con reserva; adversarial VERIFICADO; interruptores VERIFICADO (el motor rapido solo por
lectura de código: OpenVINO no está instalado aquí); H2 NO cumple la compuerta de memoria (queda opt-in).

«Antes» = mismo código con `LEGERE_ARENA_REC=0`. ORT (`LEGERE_MOTOR=ort`), nivel 2
apagado, `iterar_lote` en UN proceso por variante, RSS (working set) tras cada página, siempre bajo `con_tope.py --gb 8`.
Arneses (esta carpeta): `larga.py` (no publicado; RSS por página + sha1 del texto), `listas.py` (no publicado; banco), `adversarias.py` (no publicado; semillas 40000+),
`analizar.py` (agrega). Banco real: GT 172 + OmniDocBench prueba (129) + XFUND (150) + 13 casos (13 recortes) = 464 páginas intercaladas;
corridas de 560 páginas (las 464 + las primeras 96 repetidas) o de 928 (dos pasadas). Las series se comparan alineadas en las primeras 560.
máquina con carga: no hay cifras de tiempo publicables salvo las marcadas «con carga» (solo razones).

## 1. Texto byte-idéntico: VERIFICADO

sha1 del texto de TODAS las líneas por página (sin filtrar), arena rec on vs off.

| banco | páginas | textos distintos equilibrado | textos distintos maximo |
|---|---|---|---|
| GT 172 + Omni prueba + XFUND + 13 casos (juntos) | 464 + 96 repetidas | 0 de 928 | 0 de 560 |
| adversariales (120 páginas x 2 pasadas) | 240 | 0 | 0 |

Las páginas repetidas dan el mismo hash en la segunda pasada, con arena on y off (0 distintas en cada caso): no hay lectura de memoria
sin inicializar visible. 0 errores de lectura en todas las corridas. H2 (abajo) también da 0 diferencias de texto frente a H1 (560 páginas
en cada perfil).

## 2. Corrida larga: VERIFICADO con reserva

Del código (`motores/reconocimiento.py`): el lienzo del rec se redondea a la rejilla de 64 px entre 320 y `ANCHO_TOPE`=1600 (21 anchos),
alto fijo 48; una línea más ancha que 1600 se encoge al lienzo; `PX_LOTE_MAX`=3200 px de lienzo por lote acota B x ancho, y B <= `rec_batch`.
El espacio de formas del rec es finito: observadas 76-78 formas distintas en 560-928 páginas reales, 57-58 en las adversariales, anchos
320..1600, B <= 8. El det no está acotado (una forma por página: 70-75 formas distintas en 560 páginas) pero no usa arena por defecto.

Media del RSS (MB) por cuartos de la corrida (560 páginas alineadas, un proceso por celda):

| perfil | variante | Q1 | Q2 | Q3 | Q4 | pico WS (corrida completa) | pendiente 2a mitad MB/100 pág |
|---|---|---|---|---|---|---|---|
| equilibrado | arena rec OFF | 504 | 698 | 709 | 704 | 1631 | -0.78 |
| equilibrado | arena rec ON | 592 | 781 | 812 | 802 | 1735 (1.064x) | -3.53 |
| maximo | arena rec OFF | 521 | 737 | 745 | 743 | 1570 | -0.61 |
| maximo | arena rec ON | 611 | 817 | 833 | 834 | 1725 (1.098x) | +4.51 |

RSS en la última página, ON/OFF: 1.157x (equilibrado) y 1.154x (maximo), bajo el límite de 1.25x. La corrida de 928 páginas (dos
pasadas) de equilibrado ON termina a 1.18x del OFF y la segunda pasada no sube.

Qué se refina de la predicción: el plateau no llega a las 40 páginas sino a unas 250. La rampa de Q1 a Q2 (+190 MB OFF, +190 MB ON) es
la misma con arena apagada (montón de C/Python y caché de formas que se llenan con la variedad del banco); el arena añade una constante
(~+100 MB sobre OFF) y, desde Q2, queda plana (equilibrado 781/812/802, maximo 817/833/834). Reserva: el criterio literal «pendiente de la 2a
mitad > 0.5 MB/100 pág» se supera en maximo ON (+4.51), pero también con arena apagada en la corrida de 928 págs (+3.37 en equilibrado): el
working set tiene ruido de +-100 MB por página grande, mucho mayor que 0.5 MB, así que ese umbral no discrimina. El criterio de 1.25x
final sí se cumple en las dos.

## 3. Anchos adversariales: VERIFICADO

120 páginas sintéticas (semillas 40000-40119; 1240-3508 px de ancho; barrido de anchos de línea 40..3400 px, tamaños de letra 14-48 px,
filas de tabla de hasta ~3400 px, lotes mezclados) x 2 pasadas. El rec vio 20 de los 21 anchos de lienzo, incluido el tope 1600, y 57-58
formas.

| perfil | OFF pico / ult. 10% | ON pico / ult. 10% | pico ON/OFF | cuartos ON (media MB) |
|---|---|---|---|---|
| equilibrado | 585 / 134 | 682 / 229 | 1.166x | 232 / 233 / 233 / 234 |
| maximo | 640 / 160 | 734 / 244 | 1.147x | 229 / 248 / 241 / 254 |

El cociente del RSS final (1.74-1.87x) engaña: la base es de ~130 MB y la diferencia absoluta es de ~+85-95 MB, constante, igual que en el
banco real. Crecimiento: ninguno (cuartos planos). No hace falta tope: las formas del rec ya están acotadas por la rejilla (21 anchos) y por
`PX_LOTE_MAX`; no se implementó nada.

## 4. Interruptores: VERIFICADO

Perfil resuelto y arena realmente pedido a ORT (se contó `enable_cpu_mem_arena` de cada sesión abierta con un solo documento):

| configuración | `arena` | `arena_rec` | sesiones ORT con arena |
|---|---|---|---|
| equilibrado / maximo por defecto | False | True | solo el rec |
| `LEGERE_ARENA=0` | False | False | ninguna |
| `LEGERE_ARENA_REC=0` | False | False | ninguna |
| `LEGERE_ARENA=0` + `LEGERE_ARENA_REC=1` | False | True | solo el rec (REC=1 reabre) |
| `LEGERE_ARENA=1` | True | True | todas |
| minimo por defecto | False | False | ninguna |
| minimo + `LEGERE_ARENA_REC=1` | False | True | solo el rec |
| `LEGERE_MOTOR=openvino` sin OpenVINO instalado | False | True | cae a ORT con el mismo arena_rec (solo el rec); con `LEGERE_ARENA=0`, ninguna |

`rapido` no es un perfil sino el extra `[rapido]`/`LEGERE_MOTOR`: con OpenVINO instalado, `crear_sesion` devuelve la sesión OV antes de
llegar a la lógica del arena, así que no cambia; si OV no compila, cae a ORT con el arena_rec de siempre (comprobado la caída). No se pudo
correr OpenVINO real (no instalado en este venv): ahí queda por lectura de código.

## Parte 2: H2 como opt-in `LEGERE_ARENA_DET=shrink`

Código: `motores/sesiones.py` (`arena_det_shrink`, `opciones_run_det`; el det abre con arena ON y, con la variable, el det y el rec usan
`arena_extend_strategy=kSameAsRequested`, igual que la H2 que midió el autor) y `motores/deteccion.py` (`RunOptions` con
`memory.enable_memory_arena_shrinkage=cpu:0` tras cada run del det). Solo ORT: una sesión OpenVINO no recibe RunOptions. Apagado por
defecto; documentado en `docs/CONFIGURACION.md`; `tests/test_arena_det.py` (13 pruebas); `-m "not slow"`: 2380 pasan.

Primera versión (kSameAsRequested solo en el det, ya reemplazada): equilibrado pico 2824 MB, 1.63x de H1, pendiente +11.7 MB/100 pág.

Corrida larga, H2 final (560 págs, un proceso por celda), frente a H1 (= arena rec por defecto):

| perfil | cuartos H2 (MB) | pico H2 | pico H1 | pico H2/H1 | RSS final H2/H1 | pendiente 2a mitad | texto vs H1 |
|---|---|---|---|---|---|---|---|
| equilibrado | 1494 / 1852 / 2101 / 2151 | 3071 | 1735 | 1.77x | 2.68x | +47.5 MB/100 pág | 0 de 560 |
| maximo | 1520 / 1892 / 2159 / 2201 | 2874 | 1725 | 1.67x | 2.66x | +39.4 MB/100 pág | 0 de 560 |

Tiempo «con carga» (máquina saturada; solo valen las razones), `arena_e0.py conducir ... real=h1 real=h2 --reps 3`, intercalado, 30 págs
GT + 10 Omni, razón de `tiempo_ms` por página con IC95 pareado:

| perfil | H2/H1 | IC95 | det s (H1 -> H2) | CPU sistema s | pico MB (H1 -> H2) | WS final MB | texto |
|---|---|---|---|---|---|---|---|
| maximo | 0.896 | [0.871, 0.922] | 31.5 -> 20.7 | 46.5 -> 27.8 | 1359 -> 1972 (1.45x) | 640 -> 1545 | igual |
| equilibrado | 0.851 | [0.814, 0.896] | 41.0 -> 26.7 | 28.7 -> 15.2 | 1304 -> 1953 (1.50x) | 625 -> 1526 | igual |

Veredicto frente a la compuerta (IC superior < 0.97, pico <= 1.25x de H1 y plateau): el tiempo la cumple (0.922 y 0.896, ahorro 10-15 %,
pero medido con carga), el pico NO (1.45-1.50x en 40 págs; 1.67-1.77x en 560) y el plateau NO (la media sube en los 4 cuartos y la
pendiente es de +40-48 MB/100 pág). La medición de 40 págs del autor (1.26x) escondía el crecimiento. Se queda opt-in; el responsable la
re-mide en máquina quieta solo si quiere la cifra de tiempo.

Reproducir (cwd = raíz del repo o de una copia de trabajo, `LEGERE_MODELOS`, `LEGERE_XFUND_TRABAJO`, `LEGERE_DATOS_RAIZ` como en `listas.py` (no publicado)):

    python benchmark/verificacion/arena-oct20/listas.py LISTA.json   # no publicado
    LEGERE_ARENA_REC=0|1 [LEGERE_ARENA_DET=shrink] python benchmark/verificacion/arena-oct20/larga.py LISTA.json SALIDA.json --perfil maximo --pasadas 1   # no publicado
    python benchmark/verificacion/arena-oct20/analizar.py CARPETA PREFIJO   # no publicado
    python benchmark/velocidad/arena_e0.py conducir SALIDA real=h1 real=h2 --reps 3 --perfil maximo
    (todo bajo benchmark/con_tope.py --gb 8)

Incidencia de método: por un fallo mío de arranque corrieron dos cadenas de corridas a la vez durante ~1 h 15 min (dos procesos pesados). El
RSS es por proceso y no se vio afectado; no se usó ningún tiempo de ahí.
