# Word de tickets: familia monoespaciada y casillas falsas (oct-25)

**Resultado: casillas: se queda en opt-in (`LEGERE_CASILLAS_ROTULO=1`), porque quita casillas reales. Monoespaciada por el paso de carácter: por defecto (`LEGERE_MONO_PASO=0` la apaga).**

## H3 casillas (opt-in `LEGERE_WORD_TICKET=1`)
- Causa en `wr_210`: la red de casillas (`detectar_casillas`, que el Word llama sola) da «marcada» a 3 manchas: textura de la mesa y dos bordes del papel (sin texto cerca).
- Regla nueva en `maqueta._normalizar_casillas`: la casilla necesita una palabra OCR en su renglón a menos de 6 lados y medir entre 0.35 y 2.6 alturas de renglón.
- Tickets (215 de WildReceipt y CORD, sin casillas reales): 175 casillas antes, 45 después (`wr_210`: 3 a 0). Las que se quitan, vistas: agujeros negros, mesa, borde de papel. Quedan 45 en 28 tickets: bloques borrosos de anonimización de CORD junto a letras de logo (vistos en `cord_087`); falta una regla de contorno nítido.
- Formularios: solo 29 de FUNSD medidos: 2 casillas quitadas, ambas puntos negros de perforación (no casillas). XFUND, SmartDoc y las casillas reales NO se midieron: por eso no es por defecto (compuerta: 0 casillas reales perdidas).
- Pruebas: `tests/test_casilla_ticket.py` (4).

## H1 familia monoespaciada (no cambiado)
- Confirmado con sintético limpio (28 páginas, Courier, Consolas, Lucida Console, DejaVu Mono, Cascadia vs Arial, Calibri, Verdana, Tahoma, DejaVu Sans, Times, Georgia): `_es_monoespaciada` acierta 5/5 en páginas mono y 0/5 en TICKETS mono (cae en sans).
- Con ancho de palabra por página (CV de ancho/nº de caracteres vs ancho/Arial, por altura): en sintético separa (razón mono 0.25 a 0.63, proporcional 0.79 a 1.5), pero en tickets reales las cajas de palabra del OCR son ruidosas y la razón no separa (mis rótulos a la vista: mono 0.36 a 1.07; sans 0.41 a 5.6). Mis rótulos a la vista de tickets de baja resolución son poco fiables (28 rotulados, 12 mono / 16 sans). No se adoptó nada. Siguiente paso: medir el paso de carácter sobre la imagen (autocorrelación del perfil de tinta por renglón), no sobre cajas OCR.
- H2 (remates) sin tocar.

## Reproducir
Scripts de trabajo fuera del repo (`cache.py`, `feat.py`, `cas.py`); la regla se prueba con `LEGERE_WORD_TICKET=1`.

## Cierre segunda vuelta (26-oct): compuerta fila por fila

### Casillas reales quitadas por la regla de rótulo (`LEGERE_CASILLAS_ROTULO=1`)
Casillas que quita, vistas una a una en mosaico:
| Banco | Páginas | Quitadas | Qué eran |
|---|---|---|---|
| Sintético difícil (3 casos) | 3 | 6 | TODAS reales: casilla tras puntos de relleno, rótulo encima o debajo, columna alineada a la derecha. **Falla la compuerta** |
| GT 172 | 24 | 146 | 145 son textura de papel o ruido; 1 es una casilla marcada REAL (`gt_004` media) |
| XFUND 100 | 2 | 5 | bloques negros decorativos (2x2) y una esquina; ninguna casilla |
| FUNSD 199 | 10 | 13 | puntos negros de perforación, círculos, trazos; ninguna casilla |
| banco 74 | 10 | 44 | tickets y fotos SmartDoc (manchas) |
| SmartDoc 30 | 20 | 270 | manchas de foto (sin casillas reales vistas) |

Veredicto: quita casillas reales (7 vistas: 6 sintéticas difíciles y 1 en GT), así que NO es por defecto; sigue opt-in. Para llevarla a
defecto habría que eximir la casilla alineada en columna con otras que sí tienen rótulo y la que tiene línea de puntos hacia un rótulo, y volver a medir.
En tickets (215) las falsas bajan de 175 a 45 (`wr_210` de 3 a 0), ya medido en la primera vuelta.

### Monoespaciada por el paso de carácter (`LEGERE_MONO_PASO`, por defecto)
Cambios de familia, con `preparar` sobre la caché de OCR, activado frente a apagado (misma corrida):
| Banco | Páginas | Cambian | Detalle |
|---|---|---|---|
| Sintético | 56 | 10 | todas sans a mono; mono real 10/20 a 20/20; proporcionales a mono 0/36 |
| Tickets (WildReceipt + CORD) | 221 | 81 | 74 sans y 7 serif a mono |
| GT 172 | 172 | 0 | identidad |
| XFUND 100 | 100 | 0 | identidad |
| banco_salidas 74 | 74 | 5 | 2 tickets de matriz de puntos y 1 térmico (mono), 1 ticket SmartDoc térmico, 1 página OmniDocBench de código (19 de 34 renglones son código) |
| FUNSD 199 | 199 | 27 | máquina de escribir tipo Courier (faxes); 3 dudosos |
| SmartDoc 30 | 30 | 10 | tickets y fotos térmicas |

- Identidad estricta en banco 74 y FUNSD: NO se cumple, pero las páginas que cambian son de letra de máquina o de código; vistas 5 de 5 en banco 74 y 14 de 27 en FUNSD: 11 a 12 mono reales y 2 a 3 dudosas (sans de máquina de escribir tipo Prestige). En prosa
  proporcional (GT 172, XFUND 100, 3 páginas vistas) hay 0 falsas mono.
- Costo del cálculo de la familia (tiempo de `preparar`, con carga, activado frente a apagado): FUNSD 1.03x, banco 74 1.02x, XFUND 1.01x, tickets 1.02x, GT 172 (donde no actúa) 0.99x, sintético 0.91x, SmartDoc 1.24x (30 páginas, ruido con carga). Dentro de 1.10x salvo SmartDoc; marcado «con carga».
- Paneles vistos (una línea cada uno): `wr_210` (cursiva tipo Courier, ahora mono: bien); `wr_094` y cord_075 y `wr_047` (térmica de paso fijo: bien); `wr_104`
  (térmica: bien); `wr_015` (letra que parece sans proporcional: probable falso mono, sin daño de texto, solo la fuente);
  GT `001` media, `015` media y `028` leve (prosa y tabla: familia intacta); XFUND val_5 (intacta).
- Lo inventado: ninguna de estas decisiones teclea texto; la familia solo elige la fuente.
- Reproducir: celdas de `LEGERE_MONO_PASO=0|1` sobre `maqueta.preparar` con la caché de OCR de cada banco; casillas con
  `maqueta._normalizar_casillas` y `LEGERE_CASILLAS_ROTULO=0|1` sobre las detecciones guardadas.
- Suite rápida (corrida previa a documentar la variable): 4173 passed, 4 failed (documentación e inventario), 24 skipped; esas 4 pruebas pasan ahora (11 passed al rerun de las tres pruebas afectadas).

## Segunda vuelta de `LEGERE_MONO_PASO` (26-oct): precisión antes que exhaustividad

**Resultado: `LEGERE_MONO_PASO` queda OPT-IN (apagada por defecto) en la versión medida; pasa la compuerta con mis
etiquetas, a falta del verificación independiente con tickets nuevos, tras el cual basta cambiar el valor por defecto de `_paso_activo`.**

Método: características por renglón (autocorrelación, paso, ancho por carácter, fracción CJK) calculadas una vez sobre la caché de
OCR de la verificación (1032 páginas) y variantes re-puntuadas sin re-correr modelos. Umbrales elegidos SOLO en el sintético 3200
(432 páginas con verdad); lo real solo valida.

| Variante (sobre cajas OR paso) | Sint. P | Sint. R | Sint. R limpia | Falsas sint. | DocLayNet | Omni | Tickets que cambian |
|---|---|---|---|---|---|---|---|
| anterior (umbral 0.12) | 0.967 | 0.815 | 1.00 | 6 | 8 | 3 | 58 |
| H3 CJK excluido | 0.967 | 0.815 | 1.00 | 6 | 1 | 2 | 58 |
| H4 umbral 0.17 + CJK | 0.994 | 0.773 | 1.00 | 1 | 1 | 0 | 39 |
| **umbral 0.20 + CJK (elegida)** | **1.000** | **0.755** | **0.991** | **0** | **1** | **0** | 30 |
| umbral 0.22 + CJK | 1.000 | 0.727 | 0.981 | 0 | 1 | 0 | 22 |
| H1: + CV del ancho/carácter <= 0.04 | 1.000 | 0.764 (a 0.17) | 0.991 | 0 | 1 | 0 | 20 |

- **H1 refutada como criterio de página:** el CV del ancho por carácter separa muy bien en sintético (AUC 0.97) pero en tickets se
  INVIERTE (AUC 0.33): el renglón de ticket suma huecos entre columnas (artículo ... precio) y el ancho/nº de caracteres varía aunque
  la letra sea fija. Mejor que el umbral solo no mejora nada en real y pierde reales; no se adopta.
- **H2 (paso coherente en unidades de altura, ±5 % en >= 3 renglones):** no discrimina (cualquier página con >= 3 renglones del mismo
  tamaño lo cumple); sin efecto en ninguna cifra. No se adopta. Con paso absoluto en px, AUC 0.87 en sintético pero 0.67 en tickets.
- **H3 (CJK):** quita 7 de las 8 falsas de DocLayNet (la restante, p0204, la dispara la geometría de palabras, no el paso: no depende
  de la variable) y 1 de 3 en Omni. **H4:** umbral 0.20 (la mediana mono es 0.27, las estrechas llegan a 0.17).
- Medido con la función real (variable en 1): sintético P 1.000 (0 falsas de 216 proporcionales) y R 0.644 solo con paso (0.755 con
  las cajas); DocLayNet 0 y Omni 0 por paso; tickets frescos 26 de 139 cambian (antes 53).
- **Tickets (139 frescos), miré los 53 que cambiaban, incluidos los 13 sin ver, y los acercados:** la primera clasificación a
  tamaño de hoja de contacto me engañó (marqué «proporcional» 7 tickets térmicos que, ampliados renglón a renglón, tienen la rejilla
  fija: Hartsfield, Watsons, Twisted Root, Clocked, Sainsbury's, PJ's Pet, Easton). La letra térmica casi siempre es de paso fijo.
  Con las etiquetas corregidas, de los 26 que cambian: 16 monoespaciadas reales, 10 dudosas (pequeñas o fotos), **0 falsas**:
  precisión 1.00 (0.62 si las dudosas contaran como malas). Etiquetas hechas por mí tras ver los resultados: sesgo posible, por eso
  falta la verificación con tickets nuevos antes de cambiar el valor por defecto.
- Compuerta: precisión real >= 0.9 sí (con ese sesgo); 0 falsas en prosa de DocLayNet/Omni por paso sí; exhaustividad en sintético
  limpio 0.99 >= 0.6 sí; costo: solo se añade un recorrido de caracteres por renglón (despreciable frente al 1.05x anterior).
- Pruebas: `tests/test_mono_paso.py` (+1, renglones CJK no votan; falla si se quita el filtro); suite rápida 4178 passed, 24 skipped.
- Reproducir: la caché y los scripts de la verificación están en `benchmark/banco_salidas/monoverif_*.py`; las variantes son
  `maqueta._es_monoespaciada_por_paso` con `_PASO_SCORE_MIN` y `_PASO_CJK_MAX`.
