# Orden de lectura y layout hacia el techo (20-oct-2026)

Alcance: 1 arnés, 2 costo, 3 compuerta, 4 descomposición e ideas. Sin hacer: layout DocLayNet con V3 como
regiones por defecto (no se tocó: ver «Layout»), vigilancia de GT 172/XFUND (no hacía falta: ningún default cambió).
Tiempos «con carga» (máquina de pruebas compartida): solo costo relativo.

## Hallazgo principal: dos métricas distintas de «orden»
- **ED por línea** (`benchmark/paddle_a_fondo/orden_variantes.py omni`): heurística 0.320, `auto` 0.197, V3 siempre 0.190.
- **Markdown del evaluador oficial** (`orden_exp.py` (no publicado); el que usa la comparativa D.1): el Markdown por regiones ya usa el orden de
  V3 cuando `hay_columnas`; ahí `auto` y V3-siempre casi empatan.

| Conjunto | `lineas` | `auto` (defecto) | V3 siempre | oráculo: regiones V3 + orden de la verdad |
|---|---|---|---|---|
| prueba (129) texto / orden | 0.0730 / 0.2048 | 0.0746 / 0.1899 | 0.0774 / 0.1886 | 0.0665 / **0.1745** |
| ajuste (62) texto / orden | | 0.0830 / 0.2114 | 0.0841 / 0.1688 | |

Pareado (IC95 bootstrap por página): V3-siempre menos `auto`: ajuste -0.043 [-0.098, 0.000]; prueba -0.001 [-0.009, +0.005];
ambas (n=189) **-0.0146 [-0.033, -0.0002]**; el texto sube +0.002 (peor). Neto marginal: **no se cambia el defecto**.

## Descomposición del error (prueba)
- **Piso oficial**: con las regiones de V3 puestas en el orden de la VERDAD el orden oficial sigue en 0.1745. El techo real de
  ordenar mejor las regiones es solo 0.014 (0.1886 a 0.1745). Ese piso NO es de orden (`orden_piso_oficial.py` (no publicado)): de 2011 elementos
  de la secuencia GT, 217 quedan sin emparejar; 146 son **fórmulas aisladas** (sin modelo de fórmulas no hay bloque `$$`),
  23 tablas, 38 otros. Quien quiera bajar el orden oficial por debajo de ~0.17 debe recuperar fórmulas (opt-in `formulas=True`),
  no mejorar el orden. (No se probó envolver el texto OCR en `$$`: sería declarar LaTeX falso.)
- Proxy rápido a nivel de bloque (`orden_proxy.py` (no publicado), bloques emitidos de verdad): V3 0.070, `auto` 0.087, `lineas` 0.114,
  oráculo de orden 0.026. El error de V3 está en periódicos (0.124), revistas (0.090) y libros de texto a color (0.128); PPT 0.
  Por pares de regiones: 54 % de las discrepancias son regiones en diagonal (columna distinta y fila distinta), 29 % cabeceras/pies
  (convención de anotación inconsistente por tipo de documento: la cabecera va primero en académicos y última en periódicos).
- ED por línea: el piso del proxy es 0 solo con (y, x) exacto dentro del bloque; con XY-cut dentro del bloque da 0.146:
  la métrica por línea castiga el orden DENTRO de un bloque, que el evaluador oficial no ve.

## Ideas probadas
| Idea | Proxy bloque (todo) | Oficial | Veredicto |
|---|---|---|---|
| V3 siempre en el Markdown | 0.070 vs 0.087 | -0.015 [-0.033,-0.0002] orden, +0.002 texto | opt-in (`ConfigRegiones(orden="v3")`) |
| huérfanas con la clave de la región cercana (`huerfanas_orden="cercana"`) | 0.064 | no medido solo | incluido en la siguiente |
| restricción «encima de» (topológico estable, `topologia=True`) | 0.065 | — | incluido |
| ambas | **0.058** | ajuste 0.1698 vs 0.1688 (n.s., +0.001 [-0.026,+0.043]) | **refutado en oficial** (el proxy exagera) |
| cabecera arriba / pie al final por geometría (`margenes_orden="geometria"`) | 0.058 sin cambio | no medido | neutro |
| XY-cut propio sobre cajas de V3 | (0.297 por línea) | — | peor que el aprendido |

Quedan como opciones sin efecto por defecto (campos nuevos en `ConfigRegiones`, default = comportamiento anterior).

## Costo de usar V3 para todo (`orden_costo.py` (no publicado), 16 págs, con carga, dos iteraciones intercaladas)
| Modo | s/pág iteración 1 / 2 (media) | RAM pico |
|---|---|---|
| heurística | 14.0 / 7.2 | 0.57 GB |
| `auto` | 12.3 / 7.3 | 0.75 GB |
| `red` (V3 siempre) | 17.9 / 8.9 | 0.76 GB |
| tablas=True + heurística / auto / red | 16.5 / 12.7 · 11.0 / 9.9 · 9.9 / 10.5 | 0.76 / 0.77 / 0.78 GB |

(la carga de la máquina mueve las medias 2x entre iteraciones). Lectura: V3 cuesta ~0.19 GB y una inferencia por página; con `tablas=True`
(V3 es el detector de tablas) la pasada es compartida y usar su orden es **gratis**: ahí el Markdown ya puede usar el orden de V3 sin costo.

## Layout (DocLayNet mAP)
Sin cambios: la fila depende de qué modelo se carga (S 0.496, L 0.646, V3 0.727). Con V3 ya cargado para tablas, sus regiones
alimentan Markdown y orden sin costo; usarlo como detector de regiones en el resto de usos cuesta la inferencia (0.59 s/pág medidos
en DocLayNet) y 0.19 GB. Decidir por defecto exige GT 172/XFUND (V3 siempre dañó el CER de formularios: 0.0477 a 0.0565).

## Reproducir
`.venv\Scripts\python.exe -X utf8 benchmark\markdown\orden_exp.py reg_auto reg_v3 reg_topo_cercana --particion prueba|ajuste` (no publicado)
(PYTHONPATH al copia de trabajo, bajo `con_tope.py --gb 8`; usa una copia privada del evaluador oficial);
`orden_proxy.py` (no publicado; rápido), `orden_lineas_exp.py` (no publicado; por línea), `orden_piso_oficial.py` (no publicado; piso oficial), `orden_costo.py` (no publicado).

**Integración (20-oct):** se integraron este informe y `resultados/orden_*.json`. NO se integró el código: las opciones `topologia`, `huerfanas_orden` y `margenes_orden` de `md_regiones.py` no mejoran la métrica oficial (quedarían como código muerto) y los scripts `orden_*.py` llevan rutas de esta máquina. El código medido queda sin integrar; este informe describe cómo reproducirlo.
