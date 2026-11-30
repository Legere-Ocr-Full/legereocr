# Costo de la escalada de `maximo` - 21-oct-2026

**Alcance: E0, H1, H3, H2, RAM, XFUND; sin medir: 13 casos y cell-F1 (no se propone cambio de defecto, no aplican).**
Tiempos medidos CON CARGA (máquina compartida, intercalado y pareado): son costos relativos, no cifras publicables; la cifra con la máquina quieta queda por tomar. Todas las corridas con `LEGERE_NIVEL2_TIEMPO_MAX_S=0` (el presupuesto de tiempo del nivel 2 hacía las medidas no deterministas: una misma página daba 800 o 3581 caracteres de distancia según la carga).

## E0 - de dónde sale la ganancia (25 páginas con ganancia, coincidencia por IoU >= 0.5)
| Parte | Caracteres de distancia |
|---|---|
| (a) misma línea mejor leída | ~0 (2) |
| (b) líneas nuevas | 32 (8 líneas) |
| (b') líneas mejor recortadas (la línea de la base cubría solo parte) | 2640 (205 líneas) |
| (c) líneas perdidas que la escalada no recupera | -844 (20 líneas) |

Gana el DETECTOR (b/b'), como se predijo: H3 (releer solo con el reconocedor) no aplica, no hay ganancia en (a).

## H1 - escalar por REGIONES (adoptada como modo opt-in)
Regiones = vecindario (1 altura mediana de línea) de las líneas con confianza < 0.85 o dudosas, fusionadas y ampliadas para no cortar líneas; cada una se procesa con det_server + rec, y reemplaza a las líneas que contiene solo si lee más caracteres confiables.
- GT 172, CER base 0.0488: regiones sin compuerta -0.0044 (IC95 [-0.0093, -0.0007]); página entera -0.0026. Con umbral pcb>0.07: -0.0040 [-0.0087, -0.0004].
- Banco (144 págs, base 0.1173): regiones -0.0029 [-0.0062, -0.0005] (72 % de las -0.0040 de la página entera); con pcb>0.07 -0.0025 [-0.0055, -0.0002] (86 % de la página entera).
- Variantes refutadas o ruido: tinta sin caja como fuente de regiones, solape dentro de regiones, márgenes 0.5 y 2, presupuesto de píxeles a escala nativa.
- Costo en escaneos reales (58 págs, conteos, con carga): extra sobre la base en páginas disparadas 0.42-0.58x en regiones contra 2.2x en página entera (~4x más barato). Con pcb>0.07: dispara 46.6 %, costo total 1.269x regiones vs 2.216x página.
- XFUND (150 docs, todo escalado): F1 laxo +0.0011 [-0.0005, +0.0029] (ns), CER libre -0.0033 [-0.0049, -0.0018] (significativo). Sin pérdida en el banco vigilado.

## H2 - compuerta que predice GANANCIA
Rasgos: `solape` (fracción de líneas cuya caja pisa >25 % del área menor a otra: confusión del detector), `tinta` (fracción de tinta sin caja), pcb. Umbrales simulados sin re-correr, A/B por documento.
| Compuerta | GT: ganancia retenida / disparo | Banco: ganancia retenida / disparo | Reales: disparo / costo regiones |
|---|---|---|---|
| pcb>0.07 (actual) | 89 % / 14.0 % | 87 % / 24.3 % | 46.6 % / 1.269 |
| pcb>0.15 | 88 % / 6.4 % | 40 % / 11.8 % | 29.3 % / 1.121 |
| solape >= 0.3 | 99 % / 11.6 % | 0 % / 0.7 % | 8.6 % / 1.040 |
| tinta >= 0.3 | 38 % / 24.4 % | 87 % / 16.0 % | - |
| solape>=0.3 o tinta>=0.4 | 99 % / 22.7 % | 73 % / 13.9 % | 13.8 % / 1.106 (con tinta 0.38) |
| solape>=0.3 o tinta>=0.3 | 99 % / 29.1 % | 87 % / 16.7 % | 15.5 % / 1.187 |

Ninguna compuerta cumple a la vez >= 80 % en GT y banco con disparo <= 15 % y costo <= 1.10x: las ganancias del GT son confusión del detector (solape) y las del banco son bloques perdidos (tinta); el umbral de tinta es filo de navaja (0.36 a 0.40 cambia 87 % a 73 % y 1.19x a 1.10x). Se deja `solape` como compuerta opt-in; `tinta` no se integra.

## RAM
det_server escala con los píxeles (~0.6 KB/px). Pico del trabajo (`con_tope`, lista de 52 págs sensibles): sin 1.79 GB; página entera 4.02 GB; regiones lado 1600 3.82 GB; regiones lado 1280 2.22 GB (CER 0.2447 vs sin 0.2567 vs regiones-1600 0.2394: 70 % de la ganancia); regiones lado 1024 1.96 GB (CER 0.2447); página entera lado 1280 2.19 GB pero casi sin ganancia (0.2528). El tope de lado (`LEGERE_ESCALAR_LADO`) más regiones es el mejor punto RAM/ganancia. XFUND regiones: pico 2.38 GB.

## Veredicto
No se propone como defecto de `maximo`: ninguna compuerta cumple el criterio en GT y banco a la vez. Queda OPT-IN con puntos de operación documentados en `docs/CONFIGURACION.md`:
- `LEGERE_ESCALAR=1 LEGERE_ESCALAR_MODO=regiones` (umbral pcb por defecto): ~80 % de la ganancia de la página entera, extra ~4x menor por página, pero dispara 47 % de los escaneos reales (costo 1.27x).
- Con `LEGERE_ESCALAR_COMPUERTA=solape`: costo 1.04x en reales (8.6 %), 99 % de la ganancia en GT, nada en el banco.
- `LEGERE_ESCALAR_LADO=1280`: pico ~2.2 GB en lugar de ~4 GB, ~70 % de la ganancia.

## Reproducir
`LEGERE_MODELOS=<modelos> LEGERE_NIVEL2_TIEMPO_MAX_S=0 python benchmark/con_tope.py --gb 8 -- python benchmark/fase0/escalada2_medir.py LISTA.json SALIDA.json {sin|texto|regiones}`; E0: `escalada2_volcar.py` + `escalada2_e0.py`; reales: `escalada2_reales.py`; compuerta: `escalada2_compuerta.py`, `escalada2_analizar.py`; RAM del detector: `escalada2_ram_det.py`; XFUND: `benchmark/publico/puntuar_xfund.py`. Pruebas: `tests/test_escalada_regiones.py` (nueva; ninguna prueba existente tocada). La función `tinta_sin_caja` queda en `legereocr/escalada_regiones.py` solo como herramienta de análisis (sin gancho en el pipeline).
