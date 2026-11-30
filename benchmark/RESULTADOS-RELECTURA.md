# Relectura de líneas volteadas 180

Herramientas: `benchmark/relectura/medir.py` (paso 1: por candidata, sin texto), `comparar.py` + `diff.py` (A/B: huella de
texto, confianza y caja por documento, relecturas y tiempos). Bancos: corpus real (30 documentos legibles, 76 páginas,
máx. 8 por documento; evidencia en carpeta gitignorada), GT fase0 (172 páginas), GT girado 180 (172), sintético de
orientación (48 imágenes, 61 pasadas con líneas a 180). Corridas bajo `con_tope.py --gb 8`, `LEGERE_WORKERS=1`.

## Paso 1: medición (antes)

| Banco | Pasadas | Cand. `textline_ori` (ganan) | Cand. rescate (ganan) | Relectura / rec |
|---|---|---|---|---|
| real | 76 | 37 = 0.49/pág (15) | 313 = 4.12/pág (15) | 5.3 % |
| GT | 173 | 43 = 0.25/pág (4) | 159 = 0.92/pág (1) | 2.4 % |
| GT girado 180 | 173 | 43 (4) | 159 (1) | 2.3 % |
| sintético | 61 | 166 = 2.7/pág (166) | 2 (2) | 16.3 % |

- El GT girado 180 da lo mismo que el GT: el giro de PÁGINA ya endereza la hoja antes de las líneas.
- El 16 % del sintético son volteos reales (166 de 166): no hay nada que ahorrar.
- Rescate: 17 ganadoras en 474 candidatas (3.6 %). 15 son tokens de 1-4 caracteres (ratio < 5); su probabilidad 180
  va de 0.005 a 0.9996, o sea que NO son volteos sino lecturas alternas de un glifo suelto: la p180 de textline_ori no
  sirve como umbral general (H1 en su forma amplia, refutada). Las 2 ganadoras largas (sintético) tienen p180 0.54 y 0.81.
- Asimetría vertical de la tinta (tercio superior menos inferior): sin separación entre ganadoras y perdedoras; descartada.

## Cambios (exactos o con margen medido)

1. **Exacto.** Una candidata cuya lectura directa ya está a `MARGEN_VOLTEO` del techo de la confianza CTC
   (`TECHO_CONFIANZA` = 1.001; un rec cuantizado se pasa ~1e-4) no puede ganar: no se relee. Cubre 74-87 % del peso
   de las candidatas `textline_ori` (falsas alarmas de negritas y mayúsculas con lectura directa >= 0.95).
2. **Con margen.** Rescate: se descartan las líneas largas (ratio >= 8) con p180 < 0.25. La p180 sale GRATIS de la
   clasificación que ya se hace para proponer (`Orientacion.lineas_p180`); las líneas sin ella (ratio < 2) se releen
   siempre. Con esos umbrales hay 0 ganadoras perdidas en 474 candidatas (con ratio >= 5 y p180 < 0.5 tampoco hay
   ninguna; se dejó holgura). Apagable con `LEGERE_RESCATE_FILTRO=0`.

## A/B (versión base frente a la nueva, procesos simultáneos, carga alta: indicativo)

| Banco | Huellas distintas | Volteadas distintas | Relecturas/pág | Tiempo de relectura | rec total |
|---|---|---|---|---|---|
| real | 0 de 30 | 0 (30 = 30) | 4.61 -> 4.41 | 8.45 -> 6.03 s (-29 %) | 215.9 -> 197.9 s |
| GT | 0 de 172 | 0 (5 = 5) | 1.17 -> 0.77 | 6.80 -> 3.66 s (-46 %) | 341.2 -> 338.4 s |
| GT 180 | 0 de 172 | 0 (5 = 5) | 1.17 -> 0.77 | 6.63 -> 3.18 s (-52 %) | 369.0 -> 359.2 s |
| sintético | 0 de 48 | 0 (168 = 168) | 2.75 -> 2.75 | sin cambio | sin cambio |

Compuerta: conjunto de volteadas idéntico y texto, confianza y caja idénticos en todos los bancos, así que el CER GT
no puede moverse. Suite rápida: 5110 passed, 25 skipped. Ahorro neto: 1-2 % del rec en real y GT (el tiempo de rec
total del A/B es ruido de carga; el ahorro fiable es la columna de relectura). Techo: la relectura restante son
volteos reales y tokens de 1-4 caracteres cuyas ganadoras no se distinguen sin leerlas.

## Hipótesis no implementadas

- **H2 (lectura parcial):** las únicas candidatas caras que quedan son los volteos reales (sintético) y requieren
  la línea completa; las ganadoras de rescate son cortas. Sin margen para ganar tiempo.
- **H3 (mismo lote que la directa):** las de rescate dependen de la confianza directa; las de `textline_ori`
  se podrían adelantar, pero entonces se leerían también las que el paso exacto 1 evita (74-87 % del peso). Peor.
