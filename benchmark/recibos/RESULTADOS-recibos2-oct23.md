# Recibos 2 (23-oct-2026): las dos palancas de la tanda anterior

**Alcance: 11 de 13 piezas medidas. Sin medir: R1 en OmniDocBench y en UVDoc/SmartDoc con `rec_v6_small` fijo (no medidos: la regla
"no perder en ningún banco" ya se incumple en GT 172 y XFUND, así que no cambiaba el veredicto) y D3 (mosaico/recorte).
La comparativa con Paddle quedó sin fila: `paddle_rec.py` colgó otra vez (0 salidas en el límite de 25 min).**

Métrica `alf` = presencia de los valores de la verdad CORD en el texto sin puntuación (no necesita geometría); IC95 =
bootstrap pareado (`puntuar.py`). Bancos: `aj` (validación) y `pr` (prueba) de la tanda anterior = datos de AJUSTE;
`tr` = 100 recibos de CORD train que nadie había usado, **vistos una vez** (PRUEBA). Tiempos con carga de la máquina:
no publicables.

## Veredictos

| Hipótesis | Resultado | Veredicto |
|---|---|---|
| "20 % de líneas sin caja" es la palanca | Con el detector crudo + `rec_latin` sobre la imagen original se lee aj 0.945 / pr 0.923, MÁS que el pipeline (0.920 / 0.888) y que las cajas de la verdad. Valores perdidos 165/2517: solo 56 (2.2 pt) por detección, 109 (4.3 pt) por lector. Sin caja de verdad: 14 valores, todos líneas de 1 carácter | **Refutada**: era en buena parte artefacto del pipeline y de la medición |
| D1 umbrales (`thresh` 0.1-0.3, `box_thresh` 0.2-0.5, unclip 1.2-2.0, modo fast) | todos entre -0.007 y +0.005, ninguno significativo | Refutada |
| D2 segunda pasada sobre el residuo (CLAHE, normalizada, umbral bajo, sin filtro de confianza) | aj/pr: 0.000 a +0.0025 (IC contiene 0); cuesta 1.1-2x en detección | Refutada |
| D3 mosaico / recorte | no hecho (D1/D2 no dejan residuo que rescatar) | No medido |
| **Palanca real: `pre.corregir` daña recibos** | `LEGERE_PRE=0` en aj: +0.027 [+0.001, +0.056] S. Ablación: `nada` 0.945, `sinilum` 0.942, `sinafilar` +0.004 ns, `sinfoto` peor (0.912) | **Confirmada** |
| Aplanado robusto (la mesa oscura sale del estimado de fondo) | aj 0.936 (+0.015), pr 0.909 (+0.010); aún por debajo de `nada` | Mejora real pero parcial: integrado (idéntico bit a bit en GT 172 172/172, XFUND 249/250, 13 casos 13/13; fotos UVDoc/SmartDoc CER neutro 0.0891->0.0890 / 0.1668->0.1669) |
| R1 `rec_v6_small` como lector latino general | GT 172: CER global +0.0046 [+0.0013, +0.0087] **peor** (fuerte 0.111 -> 0.130). XFUND (150 docs): F1 laxo -0.0235 [-0.0287, -0.0187], CER libre +0.0276 [+0.021, +0.035] **peor** en los 5 idiomas | **Refutada como defecto**: pierde en formularios y en GT |
| R2 desvío por línea (releer solo líneas con dígito / voto por confianza entre lectores, mismas cajas) | aj: base 0.945; `v6_small` completo 0.975; `solo_digitos` 0.970, `voto_dig` 0.970, `voto` 0.974. pr: 0.923; `v6_small` 0.962; 0.948 / 0.953 / 0.960. Los dígitos están en 56-60 % de las líneas del ticket: no ahorra frente a releer la página | Refutada: ningún híbrido supera a `v6_small` solo |
| R3 `rec_v6_medium` | aj 0.978 / pr 0.967 vs small 0.975 / 0.962 (+0.003 / +0.005, ns), 3x el tiempo del lector (0.95 vs 0.29 s/img) | No compensa |
| **Mejor configuración de recibo: sin `pre` + `rec_v6_small` en la relectura** | ver tabla PRUEBA | **Integrada, opt-in** (`LEGERE_RECIBO_AUTO=1`) |

## PRUEBA `tr` (100 recibos nuevos, vistos una vez): `alf`, pareado contra a

| Config | alf | delta vs a | s/img (con carga) |
|---|---|---|---|
| a defecto (código antiguo) | 0.921 | - | 3.22 |
| b defecto con aplanado robusto | 0.921 | -0.0001 ns | 3.02 |
| c `recibo_auto` nuevo (relectura SIN `pre` + v6_small) | 0.948 | +0.0266 [+0.011, +0.041] S | 3.62 |
| d `rec_v6_small` fijo | 0.939 | +0.018 [+0.006, +0.030] S | 3.08 |
| e `recibo_auto` antiguo | 0.937 | +0.0155 S | 5.77 |
| f sin `pre` + v6_small | 0.969 | +0.0476 [+0.025, +0.072] S | 1.55 |
| g sin `pre` solo | 0.934 | +0.0126 ns | 1.40 |

Techo con cajas de la verdad (lector por defecto / v6_small): tr 0.927 / 0.973; pr 0.912 / 0.972. La config f (0.969)
ya está en el techo de v6_small: **la detección no es el límite**. En aj/pr, `recibo_auto` nuevo: 0.963 (+0.043
[+0.021, +0.070] S; antes 0.936) y 0.929 (+0.041 S; antes 0.923).

Paddle (`PP-OCRv5_server_rec` sobre los recortes oráculo de pr): colgó de nuevo, sin salida en el límite de 25 min.
No hay fila.

## Fotos de documentos (UVDoc 25 + SmartDoc 30, CER)

antiguo 0.0891 / 0.1668; aplanado robusto 0.0890 / 0.1669 (neutro); relectura sin `pre` disparada por la compuerta
0.0995 (+0.0104 ns, dispara 2) / 0.1734 (+0.0067 ns, dispara 6). La compuerta falla en fotos de documentos: por eso
`LEGERE_RECIBO_AUTO` sigue **opt-in**.

## Integrado

- `LEGERE_APLANAR_ROBUSTO` (defecto 1; 0 = antiguo): aplanado y medición de sombra ignoran la mesa oscura (neutro en
  todos los bancos medidos).
- `LEGERE_RECIBO_PRE` (defecto 0): la instancia hija de `recibo_auto` relee SIN preprocesado.
- Pruebas: `tests/test_recibo_pre.py` (6). Suite rápida: 3333 passed, 24 skipped, 1 failed
  (`test_escalada::test_union_de_costura_no_es_cuadratica_en_python`: mide 5.3 s contra tope 5.0 s con la máquina
  cargada; no toca ningún archivo de este cambio).

## Reproducción

Desde la raíz del repo, con `LEGERE_MODELOS` apuntando a la carpeta de modelos y todo bajo
`benchmark/con_tope.py --gb 8`. `BANCOS` = carpeta con `aj/`, `pr/`, `tr/` (cada una con `img/` y `verdad/`), armada de
CORD-v2 (CC-BY-4.0); `tr` sale de la partición train.

```
python -X utf8 benchmark/recibos/d0_cache.py --raiz BANCOS --cache MAPAS --bancos aj,pr
python -X utf8 benchmark/recibos/d_leer.py --raiz BANCOS --cache MAPAS --salida RES --bancos aj,pr --variantes base,p2,c0.3.p2 [--rec rec_v6_small]
python -X utf8 benchmark/recibos/pre_lab.py --raiz BANCOS --salida RES --bancos aj,pr --variantes todo,nada,sinilum,leg
python -X utf8 benchmark/recibos/pre_identidad.py NOMBRE=CARPETA_O_BANCO.json
python -X utf8 benchmark/recibos/r2_voto.py --raiz BANCOS --res RES --otro base+rec_v6_small
python -I -X utf8 benchmark/recibos/puntuar.py --banco BANCOS/aj --base RES/base_aj RES/otra_aj
python -I -X utf8 benchmark/publico/puntuar_xfund.py TRABAJO.json defecto=a.jsonl v6s=b.jsonl --base defecto
```
