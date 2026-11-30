# Re-medición de las filas de calidad con los defectos del 26-oct

Alcance: 13 filas de calidad. No medido: velocidad (con la máquina quieta) y foto/orientación "antes" pareado (ver notas).

Código medido: esta versión, en una copia congelada. "Antes" = primer padre de la revisión medida (juezl0), es decir, sin los seis defectos
(juezl0, color_legible v5, crudopre v5, semilla GrabCut, PDF presentable de fotos, foto falsa). Paddle no se re-mide: sus números quedan.
Perfil `equilibrado`, tope 8 GB, una corrida a la vez, con carga (los tiempos no valen). Ninguna fila empeora con significancia.

| Fila | Marcador anterior | Nuevo | Diferencia nuevo - antes (IC95 pareado) | Causa |
|---|---|---|---|---|
| GT 172, CER global | 0.0477 | **0.0473** (antes 0.0476) | -0.0003 [-0.0014, +0.0006] ns | solo `fuerte` mueve: 0.1112 -> 0.1100 (-0.0012 [-0.0057, +0.0022] ns); limpia/leve/media idénticas; nativo 0.0533, sintético 0.0256 (antes 0.0267) |
| GT 172, WER | 0.1047 | 0.1036 | | |
| XFUND F1 laxo / CER libre | 0.9221 / 0.0672 | **0.9233 / 0.0638** (antes 0.9234 / 0.0639) | +0.0001 / +0.0001 ns | la mejora frente al marcador es anterior a los seis defectos (no se bisecó) |
| 13 casos | 10/13 | 10/13 (c04b, c04d, c04e fallan igual que antes) | 0 | — |
| OmniDocBench texto/orden, ajuste (62) | 0.073 / 0.203 | **0.0463 / 0.1584** (TEDS 81.0) | caché nueva, sin par por página | variante `reg_base`, caché regenerada; la baja es acumulada de la rama, no se atribuyó |
| OmniDocBench texto/orden, prueba (129) | 0.060 / 0.184 | **0.0545 / 0.1760** (TEDS 67.2, estructura 79.6) | idem | idem |
| Orientación, 96 págs (acierto; CER por giro) | 24/24; 0.030/0.029/0.028/0.033 | 24/24 por giro; 0.0299/0.0290/0.0278/0.0331 | 0 | — |
| Falsas alarmas, 13 casos reales | 0/13 | 0/13 (línea volteada 0/13) | 0 | — |
| Orientación, escasas 240 | 240/240 | **240/240** (sin la regla: 208) | 0 | — |
| Orientación, verificación 544 | 494/544 | **496/544** (config por defecto actual `o3`; sin escasas 492) | +2 | regla `contra0` posterior al marcador |
| Orientación de línea (180°) | recall 1.000 | 1.000 (rotado); celdas verticales 1.000, horizontales 0.976 | 0 | — |
| Fotos UVDoc (25) | 0.081 | 0.0897 (antes 0.0897) | 0.0000 | verdad regenerada con el código actual: no comparable con el marcador |
| Fotos SmartDoc-QA (30) | 0.167 | 0.1474 (antes 0.1476) | -0.0002 [-0.0007, 0.0000] | cambio anterior a los seis defectos |
| Fotos CORD (30) | 0.137 | 0.0901 (antes 0.0901) | 0.0000 | idem; 12 de 30 detectadas como foto en ambos |
| Fotometría sintética 132 | 0.0063 | 0.0068 (antes 0.0068) | 0.0000 [-0.0001, +0.0001] | +0.0005 frente al marcador viene de antes de los seis defectos (no se bisecó) |
| Fotometría dura 186, defecto | 0.1805 (sin rescate) | **0.1623** (antes 0.1861) | -0.0238 [-0.0444, -0.0078] S | mejora significativa por los seis defectos |
| Fotometría dura 186, con rescate `LEGERE_FOTOMETRIA_RESCATE=1` | 0.0997 | **0.0964** (antes 0.1018) | -0.0055 [-0.0118, -0.0008] S | idem |

Paddle (sin cambio): GT 0.118, XFUND CER libre 0.088, fotos 0.321/0.251/0.229, 132: 0.0251, duro 0.0928.

## Salud
- `scripts/humo.py`: 111 líneas con texto, confianza media 0.988, código 0.
- `benchmark/verificar_e2e.py`: todos los chequeos en verde (ocr/json con tildes, pdf buscable, render idéntico, hit-test, layout, jpg->pdf).
  Se corrió con la ruta del intérprete apuntando al venv del repo principal (la copia no tiene `.venv`); el resto del script sin cambios.
- Todas las corridas terminaron con su propio código 0 y conteo completo (172, 150, 132, 186, 159, 240, 544, 85 fotos); `probar.py` (no publicado) sale 1 por diseño si algún caso falla.

## Comandos (rutas por variable de entorno; copia = `LEGERE_PAQUETE`, modelos = `LEGERE_MODELOS`/`LEGERE_MODELOS_DIR`)
Todo bajo `python -I benchmark/con_tope.py --gb 8 --`.
- GT: `benchmark/fase0/correr_legere.py --paquete COPIA --perfil equilibrado --configs legere-nivel2 --sin-repeticiones --salida X.json --jsonl X.jsonl`; `comparar_vs_paddle.py` (Paddle crudo en `benchmark/validacion/crudos-oct2026/comparativa/datos`).
- XFUND: `benchmark/publico/preparar_xfund.py DIR_JSON DIR_IMGS t.json --n 30`; `correr_legere_trabajo.py t.json o.jsonl --perfil equilibrado --motor ort --paquete COPIA`; `puntuar_xfund.py`.
- 13 casos: `PYTHONPATH=COPIA python benchmark/validacion/casos13/probar.py --perfil equilibrado` (no publicado).
- Orientación: `benchmark/orientacion/bancos.py DIR`, `correr_motor.py legere DIR/manifiesto.json o.jsonl --perfil equilibrado`, `resumen.py`; `benchmark/verificacion/orient-oct20/eval_o2.py COPIA escasas`, `eval_o3.py COPIA nuevo` (no publicados; `LEGERE_REPO_DATOS`, `DIR_XFUND`), `resumen_v.py`, `resumen_o3.py` (no publicados).
- Fotos: `benchmark/fotos/armar_banco.py --salida b.json --tmp DIR --cord PARQUET --n-cord 30 --refs r.json`; `medir_legere_banco.py --banco b.json --salida o.jsonl --perfil equilibrado`.
- Fotometría: `benchmark/restauracion/fotometria/banco.py --salida D --paginas 6` (132), `banco_duro.py --salida D` (186) con `LEGERE_CORPUS_GT`; `medir_banco.py --banco D/banco.json --salida m.jsonl [--env LEGERE_FOTOMETRIA_RESCATE=1]`; `puntuar.py`.
- OmniDocBench: `LEGERE_MD_CACHE=_rem benchmark/markdown/analizar.py` (perfil `maximo`), luego `medir.py legere --variante reg_base --particion ajuste|prueba` (`LEGERE_OMNI_BASE`).
