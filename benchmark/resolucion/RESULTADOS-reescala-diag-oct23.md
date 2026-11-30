# Re-diagnosticar tras reescalar (letra diminuta, 4-10 px): oct-2026

Alcance: H1 (modos 1-5), H3 (parcial), H4 (oraculo GT); H2 solo citada (ya refutada). Sin medir: olmOCR con las variantes nuevas, Paddle sobre OmniDocBench, rd5 en el GT completo y en OmniDocBench (cola cortada por tiempo), deformacion/invencion (ver nota), "algo real con letra chica" (corpus real sin verdad). Todo bajo `con_tope.py --gb 8`, una corrida a la vez; los ms son CON CARGA (otros procesos, CPU al 100 %).

**Veredicto: queda OPT-IN** (`LEGERE_REESCALA_DIAG=1` junto con `LEGERE_REESCALA_MAX=2`). Mejora significativa en la PRUEBA fresca y cuesta ~0.7x, pero no cumple "ningun banco pierde".

## Mecanismo (medido)
En GT 172 reducido, tras reescalar (x2.5-x4) el re-diagnostico cambia dos banderas y solo esas: `ruidosa` pasa de 15-21 de 43 paginas a 0 y `borrosa` de 0 a 30/43 (30 dpi), 41/43 (40), 5 (50), 1 (70), 0 (100). Nitidez 35.8 -> 0.52 a 30 dpi. Es decir: en la pagina diminuta los glifos de 4-8 px inflan la metrica `ruido` (diferencia con la mediana 3x3) y se aplicaba una mediana a la pagina ya ampliada; y la ampliada (interpolada) esta realmente blanda pero nunca se afilaba. Sin ruido de fondo real (`ruido_fondo` mediana 0.02 en GT limpia, 0.83 en `fuerte`) esa mediana sobraba.

## Variantes
`rd<m>[t<F>]` = reescalado real con `LEGERE_REESCALA_DIAG=m`, tope F (por defecto 4). m: 1 completo; 2 nitidez/ruido/borrosa/ruidosa (en estas paginas igual que 1); 3 solo nitidez/borrosa; 4 solo ruido/ruidosa; 5 completo con `ruidosa` = ruido de FONDO de la original >= 0.5. Base `pol4` (= comportamiento actual). Solo se re-diagnostica si el factor > 1; una pagina con factor 1 es identica por construccion (prueba `tests/test_reescala_diag.py` con cualquier modo, bit a bit) y el GT 172 a 300 dpi tiene 0 de 172 paginas reescaladas (`h0_no_empeora.py` (no publicado)).

## GT 172 (43 bases limpia, CER, delta contra pol4 [IC95 pareado por base]) — AJUSTE + PRUEBA ya vistos
| dpi | pol4 | rd1 (tope 4) | rd1t2 | oraculo {sin,pol2,pol4,rd1,rd1t2} |
|---|---|---|---|---|
| 100 | 0.0281 | +0.0018 [+0.0003,+0.0040] p=.03 | +0.0005 [-0.0021,+0.0033] | 0.0251 |
| 70 | 0.0489 | +0.0004 ns | -0.0038 [-0.0085,+0.0014] ns | 0.0578 (n=21) |
| 50 | 0.1428 | -0.0060 [-0.0091,-0.0029] | **-0.0108 [-0.0155,-0.0061]** | 0.1286 |
| 40 | 0.2979 | -0.0098 [-0.0169,-0.0016] | **-0.0367 [-0.0470,-0.0263]** | 0.3357 (n=21) |
| 30 | 0.6872 | -0.0669 [-0.0954,-0.0389] | **-0.1121 [-0.1503,-0.0729]** | 0.5719 |

Ablacion a 50/30 dpi: rd3 (solo afilar) -0.0004 ns / -0.0347; rd4 (solo no aplicar la mediana) -0.0055 / -0.0603: la ganancia viene sobre todo de quitar la mediana falsa. rd1t2 llega a 0.5750 a 30 dpi contra 0.5719 del oraculo (H4): ya casi no queda techo por pagina entre estas politicas. A 200 dpi (paginas reescaladas x1.37, rd1t2 vs pol4): limpia n=35 +0.0000, media n=33 +0.0001, **fuerte n=18 +0.0117 [+0.0005,+0.0309] p=.069 (peor)**; rd5t2 no lo arregla (fuerte +0.0152, p=.02).

## PRUEBA FRESCA (documentos y semillas nuevos, una sola mirada)
XFUND val, documentos 20-29 de cada idioma (5 idiomas, n=50), reducido con INTER_AREA; texto de TODAS las lineas (como Paddle). CER libre y F1; delta contra pol4:

| banco | pol4 | rd1 (tope 4) | rd1t2 | Paddle 3.7 |
|---|---|---|---|---|
| XFUND x0.25 (~6 px) | 0.102 / F1 0.823 | +0.0051 [+0.0004,+0.0110] p=.05 (peor) | **-0.0128 [-0.0202,-0.0052]** p=.003 (0.089 / 0.845) | 0.066 / 0.892 (-0.036) |
| XFUND x0.4 (~9 px) | 0.062 / 0.894 | -0.0008 ns | -0.0027 [-0.0062,+0.0001] p=.09 | 0.045 / 0.927 (-0.017) |
| OmniDocBench EN x0.25 (n=32, 4 fuentes) | 0.410 / 0.508 | -0.0139 p=.075 | **-0.0229 [-0.0392,-0.0103]** p=.001 | no medido |
| OmniDocBench EN x0.4 | 0.272 / 0.807 | +0.0022 ns | -0.0037 [-0.0078,-0.0001] p=.055 | no medido |

(OmniDocBench: verdad = bloques de texto y titulos de 32 paginas en ingles; CER libre alto porque Legere tambien lee formulas y tablas; solo el delta pareado es informativo.) `sin` reescalar: +0.70 (x0.25) y +0.10 (x0.4) de CER en XFUND, +0.65 y +0.55 en Omni: catastrofico.

Sintetico, semilla 211 (10 paginas por celda, bolsa de palabras), rd1t2 contra pol4 [IC95]; replica con la semilla 91 (AJUSTE) entre parentesis:
| regimen | xh4 | xh5 | xh6 | xh8 |
|---|---|---|---|---|
| escaneo | -0.065 (-0.056) | -0.010 (-0.013) | -0.011 (-0.010) | -0.006 (-0.006) |
| camara | -0.059 (-0.049) | **+0.041 (+0.046)** | -0.104 (-0.081) | -0.012 (-0.009) |
| movil | +0.004 (+0.007), CER 0.99 | +0.001 (+0.004) ns | **+0.054 (+0.069)** | -0.019 ns (+0.015 ns) |
rd1 con tope 4 en sintetico: neutro en escaneo (+0.003 a +0.008 ns) y movil (0.000), mejor en camara xh6 (-0.020/-0.023); no pierde. La causa de las dos celdas que pierden NO es el re-diagnostico sino el tope x2: rd3t2 y rd4t2 dan el mismo +0.054/+0.041 en movil xh6/camara xh5 (igual que `pol2` solo en la verificacion anterior). En esas celdas `sin` reescalar es lo mejor (camara xh5 0.206 vs 0.254; movil xh6 0.755 vs 0.860), pero `sin` es catastrofico en todos los bancos reales.

## Costo (CON CARGA, mediana de la razon de ms por pagina que cambia)
rd1t2/pol4: GT 0.72, XFUND 0.58, Omni 0.64, sintetico 0.73/0.68 (imagen de trabajo mas chica). rd1 (tope 4) 1.06. Paginas no reescaladas: 0.00 de costo (ni se re-diagnostica). Cumple <= 1.10.

## Hipotesis
1. **Re-diagnostico**: confirmada como mecanismo y como mejora (arriba), pero solo rinde combinada con el tope x2; con x4 es neutra o pierde (XFUND x0.25, GT 100 dpi). Modo 2 = modo 1 en el GT limpia (las demas banderas no cambian al ampliar); no se corrio aparte.
2. **Doble remuestreo / interpolacion**: no repetida. Ya refutada en el informe anterior (`D2` +0.010 a +0.052 de CER; Lanczos/lineal peor); aqui no se probo de nuevo con el re-diagnostico (pendiente, prior bajo).
3. **Paddle a ~6 px**: Paddle NO amplia (segun su codigo: `limit_type` min con `limit_side_len` 64, o max 960 en los det v6; en ambos casos una imagen de ~250 px pasa sin reescalar) y el reconocedor lleva el recorte a 48 px como el nuestro. Reproducir "no ampliar" (`sin`) es catastrofico en Legere (+0.70 de CER). Con rd1t2 la brecha en documentos nuevos baja de -0.036 a -0.023 (x0.25) pero Paddle sigue ganando en XFUND reducido; la causa restante (deteccion/reconocimiento sobre formularios chicos) queda sin explicar. En el GT de texto denso Legere sigue ganando a Paddle (verificacion anterior: 0.143 vs 0.375 a 50 dpi).
4. **Oraculo**: arriba; rd1t2 queda a 0.003 del oraculo a 30 dpi.
5. rd5 (`ruidosa` del fondo, tope 2): refutada: peor que rd1t2 en camara sintetica (xh4 +0.042, xh6 -0.006 contra -0.104), en GT `fuerte` 200 dpi (+0.015, p=.02) y en XFUND fresco (x0.25 -0.003 ns contra -0.013). No se midio en el GT completo ni en Omni.

## Regla del default
| criterio | resultado |
|---|---|
| mejora significativa en PRUEBA fresca | SI (XFUND x0.25 -0.013, Omni x0.25 -0.023, sintetico semilla nueva) |
| ningun banco pierde | NO: camara xh5 (+0.041, replicado +0.046), movil xh6 (+0.054/+0.069), GT `fuerte` 200 dpi (+0.012, ns); rd1 con tope 4 pierde en XFUND x0.25 y GT 100 dpi |
| costo <= 1.10x en lo no reescalado | SI (identico) |
=> opt-in. Se deja `LEGERE_REESCALA_DIAG` (defecto apagado) documentado en `docs/CONFIGURACION.md`. El defecto no cambia: la suite rapida (3468 passed, 24 skipped) y el GT a resolucion nativa quedan identicos.

## Notas y límites
- Deformacion/invencion (`restauracion/trazos/deformacion.py` (no publicado)): no aplica; mide repintado sobre banco de restauracion y aqui solo se activa/desactiva una mediana 3x3 y un afilado ya existentes. Se midio por CER.
- olmOCR con rd, UVDoc y un banco real con verdad: no medidos. El 100 dpi de olmOCR perdia con `pol2` (-3.4, p=.06) y es el banco que habria que vigilar antes de proponer el default.
- Datos de trabajo fuera del repo (carpeta temporal, no versionada); scripts en `benchmark/resolucion/diminuta/` (no publicado; `nucleo.py` variantes `rd<m>[t<F>]`, `verif_lectura.py`, `verif_xfund.py --campo`, `oraculo_gt.py`).
