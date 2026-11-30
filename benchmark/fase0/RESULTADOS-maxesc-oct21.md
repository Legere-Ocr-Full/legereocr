# Escalada por regiones + solape como DEFECTO de `maximo` - 21-oct-2026

**Alcance: GT 172, XFUND, 13 casos, banco + cell-F1, costo en reales, robustez. Veredicto: ADOPTADA como defecto de `maximo`.**
ORT 1.31. Todas las corridas con `LEGERE_NIVEL2_TIEMPO_MAX_S=0` (determinista) y bajo `con_tope.py --gb 8`. Tiempos «con carga» (máquina compartida): solo valen cocientes intercalados. «sin» = `maximo` anterior (`LEGERE_ESCALAR=0`); «cand» = regiones + compuerta `solape` 0.3 (que ahora es el defecto: la corrida `def` sin variables dio 0 diferencias de distancia en las 172 paginas contra `cand`).

## Calidad (bootstrap pareado, 2000 remuestreos, semilla 42)
| Banco | sin | cand | Delta (IC95) | Dispara |
|---|---|---|---|---|
| GT 172 (CER, por pagina) | 0.0487 | 0.0444 | **-0.0043 [-0.0092, -0.0006]** significativo | 20 pags (11.6 %), 12 ganan, 8 mejoran, 3 empeoran (+16, +54, +1 caracteres) |
| GT 172 remuestreando por documento | | | -0.0043 [-0.0089, -0.0007] significativo | |
| Banco mixto del autor (144 pags, CER) | 0.1173 | 0.1173 | 0.0000 [0, 0] | 1 pag (0.7 %), sin efecto |
| Limpias sinteticas (60 pags) | 0.0504 | 0.0504 | 0.0000 | 0 (no disparan) |
| XFUND (150 docs) F1 laxo | 0.9208 | 0.9208 | +0.0000 [0.0, 0.0002] ns | 1 doc |
| XFUND CER libre | 0.0689 | 0.0687 | -0.0002 [-0.0005, 0.0] ns | |
| 13 casos | 10/13 | 10/13 | identicos (fallan c04b, c04d, c04e en los dos; el perfil `maximo` con ORT 1.31 ya los fallaba) | |
| cell-F1 de tablas (`medir.py`, `PERFIL_TABLAS=maximo`) | identico en todas las categorias (`f1_medio` 1.0 / 0.9891 / 0.9908 / 0.9939) | | 0 | |

Ninguna perdida significativa en ningun banco. (El XFUND del autor, con todo escalado, daba CER libre -0.0033; con la compuerta solo dispara 1 documento.)

## Costo
- Escaneos reales (90 pags al azar del corpus real, solo conteos, 3 pasos intercalados con orden rotado, «con carga»): **dispara 9/90 = 10.0 %** (las 9 ganan caracteres: 130 378 -> 130 535); costo total **1.07x** (mediana por pagina 1.02x). Con `LEGERE_ESCALAR_LADO=1280`: igual 10 % y 1.01x (ruido: el cociente varia +-0.05 entre corridas). Las paginas que no disparan dan texto identico (0 distintas).
- Tiempo en serie de GT (con carga, orientativo): 2.5 -> 3.0 s/pag medio; no es cifra publicable.
- **RAM pico (`con_tope`)**: reales (60 pags) sin 1.66 GB -> cand 1.76 GB (+0.10) -> cand lado 1280 1.75 GB. GT 172 (11.6 % dispara, peor caso): sin 2.07 -> cand **3.22 GB (+1.15, +56 %)** -> lado 1280 2.49 GB. Banco: 1.88 -> 2.62 GB con una sola pagina disparada (cargar la sesion de `det_server` cuesta ~0.7 GB residentes). XFUND 1.48 -> 1.58 GB.
- `LEGERE_ESCALAR_LADO=1280` retiene poco: GT -0.0013 [-0.0028, -0.0002] (30 % de la ganancia; 2 paginas empeoran). No se adopta como defecto; queda como palanca de RAM.

## Robustez (`benchmark/fase0/maxesc_robustez.py`, sin variables de escalada)
PASA: el perfil trae regiones+solape; PDF nativo limpio de 3 paginas no dispara; paginas blanca, negra, con ruido tenue y con una mota no fallan ni disparan; lote con 4 workers de 12 paginas (6 disparan) da texto identico al secuencial (0 distintas). Pico 2.86 GB.

## Criterio del dueño
Ganancia significativa en GT: si. Perdida significativa en algun banco: ninguna. Costo <= 1.10x: 1.07x (con carga; la cifra quieta la toma el lider). RAM: tipico +0.1 GB, peor caso +1.15 GB (3.22 GB, dentro del tope de 8 GB; el lider decide si el peor caso preocupa: palanca `LEGERE_ESCALAR_LADO=1280` -> 2.49 GB a costa de 70 % de la ganancia). Cambios: `legereocr/perfiles.py` (`maximo`: `escalar=True`, `escalar_modo="regiones"`, `escalar_compuerta="solape"`, `escalar_solape=0.3`), `docs/CONFIGURACION.md`, `tests/test_escalada.py` (prueba `test_ningun_perfil_escala_por_defecto` reemplazada por `test_minimo_y_equilibrado_no_escalan_por_defecto` + `test_maximo_escala_por_regiones_con_solape_por_defecto` + `test_maximo_se_apaga_con_el_entorno`; `minimo` y `equilibrado` no cambian).

## Reproducir
`LEGERE_MODELOS=<modelos> LEGERE_NIVEL2_TIEMPO_MAX_S=0 python benchmark/con_tope.py --gb 8 -- python benchmark/fase0/maxesc_medir.py LISTA.json SALIDA.json {sin|cand|cand1280|def}`; analisis: `maxesc_analizar.py SIN.json CAND.json [--grupo]`; costo en reales: `maxesc_reales.py RAIZ SALIDA.json [--n N] [--solo CONFIG]`; robustez: `maxesc_robustez.py LISTA.json`; XFUND: `benchmark/publico/puntuar_xfund.py`; 13 casos: `benchmark/validacion/casos13/probar.py --perfil maximo` (no publicado); cell-F1: `benchmark/tablas/medir.py`.
