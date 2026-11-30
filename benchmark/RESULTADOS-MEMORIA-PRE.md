# Memoria del preprocesado

Herramientas: `benchmark/memoria_pre_traza.py RAIZ IDX...` (pico de numpy por etapa con tracemalloc + ws/commit muestreado cada 5 ms;
argumento RAIZ = repo de Legere) y `benchmark/memoria_pre_medir.py RAIZ N SALTO` (pico del proceso en N paginas del banco GT;
`MEMPRE_LOTE=1` usa `analizar_lote`, `MEMPRE_EXTRA=VAR=v` fija variables). Todo bajo `con_tope.py --gb 8`. Máquina con otras cargas: los
tiempos son orientativos (A/B intercalado).

## Hallazgo que corrige la premisa

El preprocesado NO fija el pico en el banco GT (pagina 8-9 Mpx, 26 MB BGR). Con una pagina por `analizar`, su transitorio de numpy
era 166 MB (6.4x la pagina) y su `ws` (~280 MB) queda por debajo del del detector (300-410 MB). Lo que fijaba el pico (2020 MB
comprometidos tras 172 paginas) eran dos sesiones de ORT que **retienen memoria para siempre**:

| Causa | Efecto medido |
|---|---|
| UVDoc (desabombado de fotos) creada con las opciones por defecto de ORT = arena de CPU activa: tras UNA foto de 3200 px quedan +470 MB retenidos en el proceso (ws 255 -> 722) | Corregido: ws 260 tras la ejecucion, pico 815 -> 602-663, salida identica (sha igual), +4 % de tiempo en la red |
| `doclayoutv3` (orden de lectura por red, 123 MB) al primer uso de una pagina con varias columnas: +130 MB de ws residual | Fuera de alcance (no es preprocesado); se anota |

## Pico antes / despues

| Medida (banco GT, 172 paginas, `analizar` en serie, perfil equilibrado) | Antes | Despues |
|---|---|---|
| Pico de bytes comprometidos | 2020 MB | **1466 MB** (-27 %) |
| Pico de conjunto de trabajo | 983 MB | **700 MB** (-29 %) |
| Hash de los textos de las 172 paginas | 350114063b75444f | 350114063b75444f (identico) |

Transitorio de numpy por etapa (pagina 3389x2664, 26 MB), en MB sobre la entrada:

| Etapa | Antes | Despues |
|---|---|---|
| `_aplanar_fondo` | 97 | 29 |
| `aplanar_fondo` | 105 | 37 |
| `niveles.mapas_papel_tinta` | 116 | 84 |
| `niveles_tras_aplanado` | 116 | 98 |
| `recetas._corregir` (total de la receta) | 166 | 148 |

Dtypes: no hay float64 de pagina entera (ya se habia evitado); los temporales son float32 de un plano (34 MB por mapa de 8.5 Mpx).
Los mapas de niveles (papel y tinta, a resolucion completa) son el piso real: dos mapas float32 = 68 MB mas la mediana (copia de
34 MB). Bajarlos exigiria remuestrear por franjas, y `cv2.resize` por franja NO es identico bit a bit (su geometria depende de la
imagen entera), asi que se dejo. Referencia del minimo del preprocesado de esta pagina: pagina + 2 mapas + mediana ~ 26 + 68 + 34
= 128 MB; la receta pasa de 130 % a 116 % de ese minimo.

## Cambios (todos con salida identica bit a bit)

1. `pre/foto.py`: sesion de UVDoc sin arena ni patron de memoria (salvo `LEGERE_ARENA=1`; sin variable nueva).
2. `pre/recetas.py::_aplanar_fondo`: franjas de 1 Mpx en vez de 4 Mpx y operaciones en sitio.
3. `pre/niveles.py`: la tinta se calcula en sitio, la escala reutiliza el mapa de papel, el estirado va por franjas de 256 filas y
   `niveles_tras_aplanado` pasa sus mapas a `niveles_por_zona` (antes los calculaba dos veces).

Identidad verificada: `pre.corregir` niveles 1 y 2 sobre 86 paginas (hash igual antes y despues), `aplanar_fondo` y `niveles` sobre
171 imagenes x 3 variantes (gris, color, gradiente de iluminacion). Suite rapida: 5094 passed, 24 skipped.

## Hipotesis 2 (paginas en vuelo): sin accion

`analizar_lote` con 8 paginas en vuelo cuesta +174 MB de comprometido y ~+290 MB de ws sobre el serie, y gana ~1.6x en tiempo. Cada
pagina en vuelo aporta ~40 MB de ws. Limitar por Mpx cuesta tiempo por una ganancia pequena; no se hizo.

## Hipotesis 3 (OpenBLAS): ya resuelta por diseno

`legereocr/__init__.py` ya fija `OPENBLAS_NUM_THREADS=1` en los ejecutables (`legere`, servicio, MCP). Medido de nuevo: -740 MB
comprometidos (1369 -> 630 serie; 1547 -> 803 lote), RAM igual, tiempo igual (1.25-1.36 vs 1.30-1.35 s/pag). Como libreria no se toca
el entorno del usuario (decision previa, se mantiene): quien importe Legere desde su codigo puede fijarla el mismo.

## Velocidad (A/B intercalado, 40 paginas sin fotos, A = main, B = esta rama)

Serie: A 1.349 / 1.276, B 1.434 / 1.192 s/pag. Lote: A 0.927 / 0.702, B 0.865 / 0.643. Sin regresion (ruido de la carga del servidor).
Hash de textos igual en las cuatro parejas.
