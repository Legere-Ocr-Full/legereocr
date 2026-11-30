# Escalada selectiva con base `maximo`: se queda opt-in (oct-2026)

Alcance: medición completa (fuera de alcance: GT con etiquetas sobre escaneos reales, ver Veredicto).

Pregunta: la verificacion de la escalada (`benchmark/verificacion/selector/RESULTADOS.md`) la midio con base `equilibrado`
y recomendo adoptarla solo en `maximo`, pero nadie la midio con base `maximo` (lado 1600 + tiling, `det_v6_tiny`).
Aqui se mide: `sin` (LEGERE_ESCALAR=0), `texto` y `reemplazar` (LEGERE_ESCALAR=1, umbral 0.07), perfil `maximo`.

## Metodo
- Arbol: copia de trabajo de la version medida, modelos por `LEGERE_MODELOS`, perfil `maximo` explicito.
  `LEGERE_*` del entorno se limpian salvo los de la config; arena de ORT apagada. Corridas bajo `con_tope.py --gb 8`.
- Una pasada por config con `LEGERE_ESCALAR_UMBRAL=0` (escalan todas las paginas con `prop_conf_baja` > 0). Como la compuerta
  depende solo del `prop_conf_baja` de la pasada base, cualquier umbral se SIMULA sin re-correr (exacto, el pipeline es
  determinista); el resultado de una pagina con `pcb` <= t es el de `sin`.
- CER sobre lineas confiables, agregado = suma distancia / suma de caracteres GT. IC95 = bootstrap pareado por pagina
  (5000 remuestras; por documento donde se dice). XFUND: F1 laxo y CER libre del repo, 150 docs, 2000 remuestras.
- Bancos: GT 172 (43 bases x 4 variantes), XFUND 150, banco sintetico de 144 paginas y 60 limpias de la verificacion
  (independientes del GT), 13 casos reales (`casos13`, solo ids y conteos), cell-F1 de tablas, paginas reales (solo conteos).
- Tiempos y RAM: CON CARGA (máquina compartida). Valen los cocientes; no son cifras publicables.

## 1. Calidad con base `maximo`
| banco | sin | texto 0.07 | texto vs sin (IC95) | reemplazar 0.07 | reemplazar vs sin (IC95) |
|---|---|---|---|---|---|
| GT 172 (CER) | 0.0488 | 0.0463 | -0.0025 [-0.0061, -0.0000] signif. por poco (por documento [-0.0058, -0.0001]) | 0.0493 | +0.0005 [-0.0041, +0.0054] |
| banco 144 (CER) | 0.1173 | 0.1141 | -0.0032 [-0.0072, -0.0003] signif. | 0.1166 | -0.0007 [-0.0089, +0.0096] |
| 60 limpias (CER) | 0.0504 | 0.0502 | -0.0003 [-0.0006, -0.0000] signif., 0 peores | 0.0499 | -0.0005 [-0.0010, -0.0002] signif. |
| XFUND CER libre | 0.0689 | 0.0675 | -0.0014 [-0.0030, +0.0001] | 0.0658 | -0.0031 [-0.0058, -0.0008] signif. |
| XFUND F1 laxo | 0.9208 | 0.9216 | +0.0008 [-0.0004, +0.0020] | 0.9222 | +0.0014 [-0.0002, +0.0031] |
| 13 casos | 10/13 | 10/13 | mismos 3 fallan (c04b, c04d, c04e) | 10/13 | igual; igual con umbral 0 |
| cell-F1 tablas (12) | 0.9939 | 0.9939 | identico | 0.9939 | identico |

- GT: `texto` vs `reemplazar` -0.0029 [-0.0072, -0.0002]. Por variante (`fuerte`): sin 0.1156, texto 0.1057, reemplazar 0.1177; las
  demas variantes no cambian. `texto`: 3 paginas peores, 4 mejores; `reemplazar`: 10 peores, 11 mejores.
- **La ganancia de `texto` sale de 4 paginas** (todas `fuerte`, `pcb` 0.17-0.34): 104 % de la ganancia en GT y 99.7 % en el
  banco 144; igual que con base `equilibrado`. Sin esas paginas el delta es cero. Lo que hace es rescatar bloques que el
  detector tiny no ve en paginas muy danadas.
- `reemplazar` no mejora el GT y empeora 10 paginas que `texto` salva; no se considera.
- Ningun banco vigilado pierde con `texto`. Tampoco con `reemplazar` (salvo ruido).

## 2. Umbral (mitad A elige, mitad B confirma)
Particion del GT por documento (43 bases), semilla 20261020: A = 21 docs / 84 paginas, B = 22 docs / 88 paginas. Malla
{0, .02, .03, .04, .05, .06, .07, .08, .10, .12, .15, .20, .30, nunca}.
- `texto`: CER del GT completo casi plano entre 0 y 0.15 (0.0461-0.0466), sube a 0.0477 en 0.20 y 0.0488 sin escalada
  (porque los 4 ganadores tienen `pcb` >= 0.17 y a 0.30 se pierden dos).
- Elegido en A (minimo CER): 0.0 (A: 0.0506 vs 0.0512 en 0.07 vs 0.0546 sin). Confirmado en B: 0.0 da 0.0409 vs 0.0406 de
  0.07 y 0.0420 sin; 0.0 vs sin -0.0010 [-0.0038, +0.0010]; 0.0 vs 0.07 +0.0004 [-0.0006, +0.0016]. Es decir, escalar todo
  lo que tenga alguna linea dudosa NO mejora y cuesta mucho mas; 0.07 no se mueve.
- Direccion inversa (elegir en B -> 0.20; en A: -0.0008 [-0.0030, +0.0003]) tampoco da una mejora comprobable.
- `reemplazar`: A elige 0.30; en B es peor que sin (+0.0019 [-0.0021, +0.0074]) y peor que 0.07 (+0.0007 [0.0000, +0.0019]).
- Veredicto del umbral: 0.07 se conserva. 0.15 da el mismo CER en GT con 6.4 % de paginas escaladas (vs 14 %), pero se vio
  sobre el mismo GT y los ganadores caen justo encima; queda como idea, no como cambio.

## 3. Costo
| medida | sin | texto 0.07 |
|---|---|---|
| GT 172: paginas escaladas | - | 14 % (24), tiempo 1.22x, pagina escalada ~2.6x |
| banco 144 | - | 24 % (35), 1.38x, pagina escalada ~2.4x |
| 60 limpias | - | 13 % (8), 1.16x |
| XFUND | - | 29 % (43), 1.59x, pagina escalada ~3.2x |
| RAM pico (proceso + hijos) GT | 2.1 GB | 4.3 GB (carga perezosa de det_server: +2.2 GB) |
| RAM pico XFUND | 1.5 GB | 3.4 GB |
| paginas reales, corpus real B, nativo (60 paginas) | - | 1.7 % escaladas, 0 ganadas, 1.03x intercalado |
| **paginas reales, corpus real A, escaneado (60 pags., 33 archivos)** | - | **47 % con pcb > 0.07, 30 escaladas, `texto` adopta 14, 2.5x intercalado (pagina escalada ~3.1x)**, RAM pico 4.5 GB |

En el corpus A los cuantiles de `pcb` son 0.04 / 0.39 / 1.0 (50/90/99) frente a 0.00 / 0.04 / 0.15 en el B;
`maximo` (lado 1600 + tiling) detecta mas lineas dudosas que `equilibrado`, y la verificacion previa (base equilibrado, otra
carpeta) vio 1.3 %. Subir el umbral baja el costo solo despacio (0.15: 25 % escaladas, ~1.9x; 0.20: 15 %, ~1.8x).
No hay verdad en esas paginas: no se sabe si las 14 adopciones mejoran; se paga 2.5x sin evidencia de ganancia.

## Veredicto: OPT-IN, `maximo` NO la adopta
- Gana de forma significativa con `texto` en 3 bancos sinteticos (GT, banco, limpias) y no pierde en ninguno vigilado
  (XFUND, 13 casos, cell-F1 intactos), pero: (a) el limite superior de los IC se pega a 0 (-0.0000) y las 4 paginas por banco
  dan toda la ganancia; (b) el costo en los escaneos reales (el uso de produccion) es 2.5x y +2.2 GB para una ganancia no
  medible alli; (c) el umbral no se mejoro con la particion A/B.
- `equilibrado` y `minimo` no se tocan. `Perfil.escalar` sigue False en los tres perfiles. Se dejo un test que lo fija.
- Quien la quiera (rescate de fotos muy danadas): `LEGERE_ESCALAR=1` con `LEGERE_ESCALAR_ELECCION=texto`.
- Para reabrirlo hace falta: un banco con VERDAD sobre escaneos reales (no sinteticos) y una compuerta mas barata que
  `prop_conf_baja` (que en `maximo` dispara en la mitad de los escaneos reales).

## Reproducir
Scripts en `benchmark/fase0/`: `escalada_maximo_medir.py` (LISTA SALIDA {sin|reemplazar|texto} [--umbral 0]),
`escalada_maximo_analizar.py DIR [UMBRAL]` (simulacion de umbrales, particion A/B, IC, costo, XFUND),
`escalada_maximo_reales.py RAIZ SALIDA` (conteos e intercalado). cell-F1 con
`PERFIL_TABLAS=maximo benchmark/tablas/medir.py`; casos con `casos13/probar.py --perfil maximo` (no publicado). Todo bajo
`benchmark/con_tope.py --gb 8`, `LEGERE_MODELOS` apuntando a la carpeta de modelos. Listas: GT desde
`benchmark/fase0/corpus/manifest.json`; XFUND con `benchmark/publico/preparar_xfund.py`; banco y limpias con
`benchmark/verificacion/selector/generar.py` (no publicado).
