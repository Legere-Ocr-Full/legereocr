# Arena de ONNX Runtime: la velocidad sin la RAM (20-oct-2026)

Medido: E0, H1, H2, H3 y la medición del costo de memoria fresca en Windows; H4 (cubetas de lado del det) NO
probada (no hizo falta: H1 ya cumple la compuerta). Adoptado por defecto: **H1, arena solo en el reconocedor**
(`Perfil.arena_rec`, `LEGERE_ARENA_REC`). H2 queda como la mejor variante con RAM algo mayor, sin implementar en código.
Toda cifra de tiempo es «con carga» (máquina con carga ajena): solo valen las razones.

## Método

`benchmark/velocidad/arena_e0.py`: un PROCESO por variante y repetición (el RSS lo exige), perfil `maximo` (3 workers x
8 hilos, det_v6_tiny + rec_latin, ORT sin OpenVINO), 40 páginas (30 del GT, 10 de OmniDocBench), `analizar_lote` de 3 en 3.
Las variantes se intercalan y rotan entre repeticiones; la razón es suma de `tiempo_ms` por página (mediana entre
repeticiones) frente a la base «sin arena», con IC95 por bootstrap pareado sobre páginas. Por modelo se mide el tiempo de
`session.run` (suma de hilos), CPU de usuario y de sistema del proceso (`os.times`), fallos de página, RSS pico (PeakWorkingSet)
y RSS final. Texto: las 40 páginas comparadas entre TODAS las repeticiones y variantes contra la base.

Reproducir (bajo `con_tope.py --gb 8`, con `LEGERE_MODELOS`, `LEGERE_CORPUS_GT`, `LEGERE_OMNI` apuntando a las carpetas):

    python benchmark/velocidad/arena_e0.py conducir SALIDA det=0,rec=0 det=0,rec=1 det=1,rec=1 --reps 4
    python benchmark/velocidad/arena_e0.py agregar SALIDA det=0,rec=0

Clave de variante: `det=`/`rec=` (arena por modelo), `strat=same` (`arena_extend_strategy=kSameAsRequested`),
`shrink=det` (RunOptions `memory.enable_memory_arena_shrinkage=cpu:0` tras cada run del det), `shared=1` (un arena de entorno).

## E0 + H1 + H2 (maximo, 4 repeticiones, 40 páginas; tabla decisiva)

| variante | tiempo/pág vs sin arena | IC95 | CPU sistema (s) | fallos de página | RSS pico (MB) | RSS final (MB) | texto |
|---|---|---|---|---|---|---|---|
| det off, rec off (base) | 1.000 | - | 83.0 | 33.8 M | 1252 | 542 | igual |
| **det off, rec ON (H1)** | **0.879** | [0.844, 0.919] | 39.1 | 21.5 M | 1342 (1.07x) | 639 (1.18x) | igual |
| det off, rec ON + kSameAsRequested | 0.857 | [0.835, 0.881] | 39.2 | 21.5 M | 1311 (1.05x) | 637 (1.18x) | igual |
| det ON, rec ON (arena de hoy con `LEGERE_ARENA=1`) | 0.833 | [0.801, 0.867] | 23.3 | 11.4 M | 1968 (1.57x) | 1542 (2.84x) | igual |
| det ON + shrink, rec ON, kSameAsRequested (H2) | 0.805 | [0.778, 0.832] | 24.5 | 13.3 M | 1582 (1.26x) | 705 (1.30x) | igual |

Pareados entre variantes: H1 frente a arena completo 1.055 [1.027, 1.092] (H1 es 5 % más lento que el arena entero:
**conserva 95 % de su velocidad**); kSameAsRequested sobre H1 0.975 [0.940, 1.005] (no significativo); H2 sobre H1 0.916
[0.885, 0.941] (significativo); H2 sobre arena completo 0.966 [0.949, 0.983].

Dónde está cada cosa (tiempo de `run` sumado de los hilos, 40 páginas): el rec pasa de ~120 s a ~100 s con su arena
(det 22 s sin cambio); el det pasa de 22 s a ~14.6 s con el suyo. La RAM: el arena del det sube el RSS final de 542 a
1542 MB en escalones (serie por lote: 581, 857, 893, 1028... 1539, una forma nueva de det por página); el del rec satura
enseguida (serie plana 611-643 MB desde el cuarto lote). La hipótesis del equipo se confirma: la velocidad grande es
del rec, la RAM es del det. El det, aun así, aporta ~5 % de velocidad que H1 no recoge.

## Qué es el +12 %: memoria fresca de Windows

Sin arena, cada pasada pide bloques nuevos que el sistema entrega en cero (fallo de página por cada 4 KB, más el puesto
a cero del núcleo). Se ve en el CPU de SISTEMA del proceso (83 s sin arena, 39 con el del rec, 23 con ambos) y en los fallos
de página (33.8 M, 21.5 M, 11.4 M); el CPU de usuario casi no cambia (634, 606, 616 s). Microprueba (numpy, 256 MB):
escribir memoria recién obtenida da 7.5-7.9 GB/s y reescribir la misma 19-23 GB/s, o sea **2.5-2.9x más lenta la fresca**,
sin contar la competencia con los demás procesos por el puesto a cero. Ese es todo el sobrecosto: unos 44 s de CPU de sistema
en 40 páginas (~1.1 s/pág de CPU repartido en 24 hilos) que el arena del rec elimina en casi la mitad.

## H3: un solo arena para todas las sesiones (`create_and_register_allocator` + `use_env_allocators`)

Dos repeticiones (lote e1): razón 0.964 [0.880, 1.049] (no significativa), RSS final 1187 MB (2.2x), pico 1699 (1.4x) y
**2 páginas con texto distinto** frente a la base. Compartir un arena entre sesiones concurrentes (3 workers) no suma RAM
menor que la suma de los arenas por separado (el pico lo fijan las tensores del det), y el texto distinto es motivo por sí
solo para descartarlo hasta entender la causa (sospecha: carrera con búferes reutilizados entre hilos). **Refutado.**

## Equilibrado (3 repeticiones, 40 páginas)

| variante | tiempo/pág | IC95 | RSS pico | RSS final | texto |
|---|---|---|---|---|---|
| sin arena | 1.000 | - | 1197 | 529 | igual |
| solo rec (H1) | 0.932 | [0.877, 0.983] | 1270 (1.06x) | 627 (1.19x) | igual |
| rec + det | 1.062 | [1.010, 1.110] | 1894 (1.58x) | 1527 (2.9x) | igual |

En `equilibrado` el arena entero NO ayuda (con carga, 1.06 peor) y cuesta 2.9x la RAM; H1 gana 7 % significativo.

## Veredicto

- **H1 adoptada por defecto** en `equilibrado` y `maximo`: 95 % de la velocidad del arena entero (frente a la compuerta del
  80 %), RSS pico 1.07x y final 1.18x (compuerta 1.3x), texto idéntico en las 40 páginas x todas las repeticiones.
  En `minimo` (poca RAM) queda apagado. `LEGERE_ARENA=0` lo apaga también (RAM plana); `LEGERE_ARENA=1` cubre todo
  como antes; `LEGERE_ARENA_REC=0/1` lo controla solo.
- **H2 (arena del det + kSameAsRequested + shrink tras cada run)**: la más rápida (0.805, 20 % menos tiempo que sin arena),
  RAM final 1.30x y pico 1.26x: en el borde de la compuerta y con un plateau medido solo en 40 páginas (el arena sin shrink
  tardó 550 documentos en saturar). NO adoptada; queda como siguiente opt-in (requiere pasar `RunOptions` en `deteccion.py`
  y `arena_extend_strategy` por `providers`; ambos soportados por ORT). Valdría su medición larga (550 docs).
- kSameAsRequested solo: dentro del ruido (0.975 [0.940, 1.005] sobre H1). No adoptada.
- **H3 refutada**, **H4 sin probar** (innecesaria: el det off no se paga ya en RAM; si se quisiera el 5 % del det, H2 lo da
  sin tocar la entrada).

## Confirmación en el GT completo (172 imágenes, maximo, 2 repeticiones por variante)

Texto de las 172 imágenes: el hash SHA-256 del conjunto de textos es el mismo en las 4 corridas (sin arena x2, arena solo del
rec x2): **0 diferencias**. RAM: pico 1683-1720 MB sin arena frente a 1792-1849 MB con el del rec (1.07x); final 695-698
frente a 793-795 MB (1.14x). (Se compara el texto del Documento, no el JSON completo de `correr_legere.py`.)
