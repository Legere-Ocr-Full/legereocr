# Verificación independiente del cambio (partir en huecos + renglón de 3 alturas)

Resultado: reactivacion (20-oct) medida; el defecto NO se reactiva (GT 172 empeora). Verificacion previa: 5 bancos medidos (Word con FACTOR_HUECO=1.0 mejora pero no recupera del todo).

Antes = version previa al cambio; después = version con el cambio. Perfil equilibrado salvo Markdown (maximo). IC95 pareado bootstrap 2000x (semilla 42).
Generador adversario (independiente de banco.py): `benchmark/justificado/adversario.py` (correr / comparar).

| Banco | Antes | Después | Delta [IC95] |
|---|---|---|---|
| 1. XFUND (150 docs) F1 laxo | 0.9220 | 0.9275 | +0.0055 [+0.0028, +0.0089] S |
| 1. XFUND CER libre | 0.0673 | 0.0611 | -0.0062 [-0.0095, -0.0034] S (mejora) |
| 1. 13 casos | 10/13 | 10/13 | mismos fallos (c04b, c04d, c04e) |
| 2. OmniDocBench ajuste (62) texto ED | 0.0830 | 0.0839 | +0.0009 [-0.0037, +0.0048] ns |
| 2. ajuste orden ED | 0.2114 | 0.2084 | -0.0030 [-0.0076, +0.0007] ns |
| 2. prueba (129) texto ED | 0.0746 | 0.0812 | +0.0066 [+0.0021, +0.0112] **EMPEORA** (36 págs peor, 8 mejor) |
| 2. prueba orden ED | 0.1899 | 0.1941 | +0.0042 [-0.0001, +0.0087] ns |
| 3. adversario (180 págs) CER | 0.1644 | 0.1322 | -0.0322 [-0.0574, -0.0108] S (mejora) |
| 3. adversario bolsa de palabras | 0.0522 | 0.0312 | -0.0210 [-0.0343, -0.0079] S |
| 3. cols 3c medianil 1.5-2 | 0.089 / 0.047 | 0.029 / 0.002 | S (mejora) |
| 3. formularios hueco 3 alturas CER | 0.196 | 0.0004 | S (mejora) |
| 3. tablas sin rayas gap 4 CER | 0.654 | 0.706 | +0.052 [+0.0005, +0.119] S (empeora; bolsa +0.010 S) |
| 3. Courier bolsa (cols+plano) | 0.044 | 0.071 | +0.027 [+0.013, +0.044] S (empeora) |
| 3. plano Courier (1 col, sin justificar) bolsa | 0.011 | 0.098 | +0.087 [+0.007, +0.201] S; líneas 59 -> 799 a 8 pt/300 dpi |
| 4. tablas cell-F1 | 0.9939 | 0.9939 | idéntico (12 tablas, saturado) |
| 4. Word pos. mediana / p90 (pt), sintético limpio | 0.70 / 5.5 | 1.20 / 31.1 | empeora; negrita F1 0.87 -> 0.81 |
| 4. Word sintético deg | 3.40 / 8.6 | 4.30 / 56.7 | empeora |

Causas medidas
- Word: con LEGERE_PARTIR_HUECOS=0 las cifras vuelven EXACTAMENTE a las de antes; el culpable es el partido (no el cambio de orden.py). Peores: dos_columnas (0.64 -> 12.8 pt), acta_tamanos (0.49 -> 13.1), oficio_firma_vacia (p90 0.9 -> 119.6).
- Courier/monoespaciada: el hueco de un espacio normal (~0.6 em) supera FACTOR_HUECO=0.5 altos, así que se parte en TODAS las palabras; cada pieza corta se lee peor (letras sueltas «f i l ed», «Monda y»). Rellenar 0.5 alturas de blanco a cada lado baja el error a la mitad pero no lo cierra.
- Las piezas quedan como líneas sueltas (no se re-unen): los consumidores que asumen líneas (maqueta Word, Markdown) pierden estructura.

Propuesta (no aplicada): subir FACTOR_HUECO a ~1.0 (medición en curso) y/o re-unir las piezas de una misma caja tras el rec (texto unido, caja original) antes del post.

## Variante FACTOR_HUECO=1.0 (copia de trabajo, solo medida)

| Banco | Antes | Después (0.5) | Variante 1.0 |
|---|---|---|---|
| Markdown prueba texto ED | 0.0746 | 0.0812 (S peor) | 0.0742, delta -0.0004 [-0.0025, +0.0018] ns |
| Markdown ajuste texto ED | 0.0830 | 0.0839 | 0.0821, delta -0.0009 [-0.0022, +0.0003] ns |
| Markdown orden prueba / ajuste | 0.1899 / 0.2114 | 0.1941 / 0.2084 | 0.1913 / 0.2103 (ns) |
| banco.py CER medio | 0.101 (autor) | 0.0034 (autor) | 0.0033 |
| adversario CER (180) | 0.1644 | 0.1322 | 0.1467, delta -0.0177 [-0.0351, -0.0045] S |
| adversario formularios gap 3 CER | 0.196 | 0.0004 | 0.081 |
| Courier bolsa (cols+plano) | 0.044 | 0.071 | 0.060 (aún peor que antes, S) |

Con 1.0 desaparece la regresión de Markdown y se conserva el banco del autor; se pierde parte de la ganancia en formularios con hueco de ~3 alturas.

## Banco 5 y complementos

Corpus real (solo conteos; 30 páginas OCR del corpus real, perfil equilibrado, corridas con otros procesos en paralelo: tiempos solo orientativos):
- 0.5 (valor del cambio): cambian de texto 29/30; líneas 1620 -> 2410 (+49 %), 29 páginas con más líneas; distancia relativa media entre versiones 0.043 (máx 0.34); ms/pág mediana 3730 -> 3893.
- 1.0: cambian 10/30; líneas 1620 -> 1690 (+4 %); distancia media 0.023; ms/pág 3730 -> 3404.
XFUND con 1.0: F1 laxo +0.0012 [+0.0004, +0.0022] S; CER libre -0.0033 [-0.0054, -0.0018] S (la mitad de la mejora del cambio).
Word con 1.0: pos mediana/p90 limpio 0.70/23.4, deg 3.65/23.0 (valor del cambio: 1.20/31.1 y 4.30/56.7; antes 0.70/5.5 y 3.40/8.6): mitiga, no cierra.
Veredicto: se ajusta (FACTOR_HUECO ~1.0 y re-unir piezas de cada caja tras el rec); no aplicado.


## Reactivación (20-oct-2026)

Variante probada: partir en huecos de 0.5 altos SOLO para el reconocedor y re-unir las piezas en una línea antes del orden de lectura (`reunir_piezas` en `motores/recorte.py`; sin partir las cajas de salida, el orden, el Markdown y el Word ven la geometría de siempre). Perfil equilibrado salvo Markdown (maximo); IC95 pareado bootstrap 2000x. Antes = mismo árbol con `LEGERE_PARTIR_HUECOS` apagado. Knobs de experimento: `LEGERE_FACTOR_HUECO`, `LEGERE_FACTOR_UNION` (1e9 = unir todo; 1.0 = los huecos de un alto o más quedan como líneas propias), `LEGERE_REUNIR_HUECOS=0` (comportamiento anterior).

| Compuerta | Antes | Re-unir todo | Veredicto |
|---|---|---|---|
| 1. XFUND (150 docs; la verificación usó 150, no 250) CER libre | 0.0673 | 0.0609, -0.0064 [-0.0098, -0.0037] S | pasa (F1 laxo +0.0055 S) |
| 2. Markdown prueba (129) texto / orden | 0.0746 / 0.1899 | 0.0746 / 0.1916; delta -0.0000 [-0.0003, +0.0003] / +0.0017 [-0.0001, +0.0041] | pasa (ns) |
| 3. Word sintético p90 limpio / deg | 5.40 / 6.00 pt | 5.16 / 6.00 pt (mediana 0.70 -> 0.80) | pasa |
| 4. Adversario semillas 50000+ (50 págs, paso 4): líneas | 8695 | 8695 (idéntico; Courier plano 39 -> 39) | pasa, sin explosión |
| 4. Adversario bolsa de palabras / CER | 0.0374 / 0.1742 | 0.0172 [-0.0425, -0.0001] S / 0.1640 ns; Courier bolsa +0.018 ns | mejora |
| 5. GT 172 CER micro | 0.04768 | 0.04916, delta +0.00148 [+0.00055, +0.00247] S; 47 imágenes peor, 30 mejor | **FALLA** |

Banco `banco.py` (autor): CER 0.101 -> 0.0022 (re-unir todo); las columnas con la caja del detector cruzando el medianil dependen de líneas separadas, y re-unirlas mantiene la mejora de lectura (el adversario cols CER 0.031 -> 0.002).

Variante con `LEGERE_FACTOR_UNION=1.0` (huecos mayores como líneas propias): banco.py 0.0022; adversario bolsa -0.0202 S pero líneas +25 % (cols 5754 -> 7941), y Word p90 17.7 / 20.7 pt (peor que 5.40 / 6.00): descartada, el Word necesita la geometría original.

Decisión: la compuerta 5 falla de forma significativa (el partido ayuda a XFUND y al justificado pero cuesta +0.0015 de CER en el corpus de 172, repartido en las cuatro variantes de degradación). Por tanto el partido sigue OPT-IN (`LEGERE_PARTIR_HUECOS=1`); lo que sí queda ganado es que, activado, ya no cambia la geometría (Markdown y Word neutros). No se probó el umbral 1.0 de partido (el XFUND ya perdía la mitad de la mejora) ni la guarda de monoespaciada (el adversario no muestra explosión con re-unir). Pendiente para reactivar: encontrar en GT 172 qué 47 imágenes empeoran (partir un hueco estrecho que el reconocedor leía mejor entero) y elevar el umbral solo para esas, midiendo de nuevo XFUND y Markdown con el mismo commit.
Nota: XFUND y Markdown se midieron con la versión que une con la caja original (equivalente salvo la caja: envolvente de las piezas); Word, adversario y GT 172 con el código final.
