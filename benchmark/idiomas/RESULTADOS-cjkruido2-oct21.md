# CJK ruido de fondo, segunda vuelta (oct-2026): la mediana ya no pierde con textura de papel

Parte de `RESULTADOS-cjkruido-oct21.md` y de `benchmark/verificacion/cjkruido-oct21/` (no publicado): con escritura CJK
y fondo con grano, la mediana 3x3 (`ruidosa`) gana con ruido blanco y PIERDE con papel con textura (zh-tw +0.054, 12 de 12).

## Veredicto

**Se conserva la mediana, pero tras una contraprueba** (`api._procesar_pagina`): si la página CJK es `ruidosa` se lee también SIN la
mediana y se queda la lectura de mayor confianza por carácter (empate: la de la mediana). `LEGERE_CJK_CONTRAPRUEBA=0` la apaga.
Ningún indicador del fondo separó los casos (H1 refutada); H3 (retirar la mediana) perdería la mayor ganancia de ja y de zh con ruido fuerte.

## Bancos y método

Sintéticos (`benchmark/verificacion/cjkruido2-oct21/generar.py` (no publicado)): zh, zh-tw y ja, 9 condiciones (papel, papel fino, grueso, sin blanco,
sin JPEG, ruido sigma 16/20/30/40, borroso+ruido). AJUSTE (semillas 50001/50002) y PRUEBA (60001/60002, texto desplazado), 504 imágenes
cada uno; 324 disparan la mediana (las borrosas con ruido son idénticas con y sin ella). CER pareado, IC95 bootstrap sobre imágenes.
`base` = defecto anterior (`LEGERE_CJK_CONTRAPRUEBA=0`); `sinmed` = `LEGERE_CJK_RUIDO_FONDO=0` (solo en la simulación H2).

## H1: blancura del ruido (refutada, AJUSTE)

Varianza del fondo tras la mediana / antes (`razon_med`) y autocorrelación a 1 px (`ac1`), y ancho de trazo.

| condición | razon_med | ac1 | efecto de la mediana (zh-tw / zh / ja) |
|---|---|---|---|
| papel fino | 0.67 | 0.79 | pierde 0.045 / pierde 0.018 / gana 0.099 |
| ruido sigma 16 | 0.69 | 0.81 | pierde 0.009 / pierde 0.008 / gana 0.070 |
| ruido sigma 30 | 0.41 | 0.57 | ~0 / gana 0.023 / ~0 |

Papel fino y sigma 16 son indistinguibles en ambos indicadores y la mediana hace cosas opuestas en cada escritura: depende del
reconocedor y la fuente (el trazo medio es parecido: ja 4.3-4.8 px, zh-tw 4.2-4.7 px), no del tipo de ruido.

## H2: decidir con el resultado (PRUEBA, simulación con las dos lecturas)

CER medio, 324 imágenes que disparan:

| escritura | base | sin mediana | elige por confianza | oráculo |
|---|---|---|---|---|
| zh | 0.0913 | 0.0937 | 0.0881 | 0.0857 |
| zh-tw | 0.1976 | 0.1749 | 0.1749 | 0.1731 |
| ja | 0.1052 | 0.1559 | 0.1041 | 0.1029 |
| todo | 0.1314 | 0.1415 | 0.1224 | 0.1206 |

La regla queda a 0.002 del oráculo. En AJUSTE: base 0.1336, sin mediana 0.1404, regla 0.1228 (misma forma).

## Pipeline real con el cambio (PRUEBA, 324 imágenes), nuevo - base

zh -0.0040 [-0.0062, -0.0021]; zh-tw **-0.0311 [-0.0400, -0.0230]** (72 mejor, 4 peor); ja -0.0034 [-0.0086, +0.0025] n.s.;
todo -0.0128 [-0.0165, -0.0091] (128 mejor, 17 peor). **Ninguna condición pierde de forma significativa.**

| condición (CER base / nuevo) | zh | zh-tw | ja |
|---|---|---|---|
| papel | 0.043 / 0.040 | 0.127 / 0.080 sig | 0.047 / 0.047 |
| papel fino | 0.044 / 0.028 sig | 0.111 / 0.073 sig | 0.050 / 0.067 n.s. |
| papel grueso | 0.040 / 0.036 | 0.110 / 0.076 sig | 0.036 / 0.036 |
| papel sin blanco | 0.027 / 0.023 sig | 0.143 / 0.072 sig | 0.025 / 0.024 |
| papel sin JPEG | 0.032 / 0.024 sig | 0.127 / 0.060 sig | 0.025 / 0.019 |
| ruido 16 | 0.051 / 0.047 sig | 0.155 / 0.146 sig | 0.104 / 0.104 |
| ruido 20 | 0.070 / 0.071 | 0.189 / 0.186 | 0.114 / 0.123 n.s. |
| ruido 30 | 0.166 / 0.168 n.s. | 0.306 / 0.305 | 0.198 / 0.192 |
| ruido 40 | 0.350 / 0.350 | 0.510 / 0.501 | 0.346 / 0.304 sig |

Se conserva la ganancia de la mediana con ruido blanco fuerte (sigma 30: zh 0.166 contra 0.210 sin mediana). Las peores cifras
(ja papel fino +0.017, ja ruido 20 +0.009, zh ruido 30 +0.002) son n.s.: la confianza elige mal en pocas imágenes. Paddle: el banco no lo trae.
Los 9 desacuerdos entre la simulación y el pipeline en una muestra de 81 vienen de páginas que disparan por el criterio débil: `sinmed` de la
simulación dejaba la mediana, el pipeline la quita de verdad.

## Otros bancos

- XFUND zh/ja (100 págs): 6 disparan; nuevo - base ≤ 0 en las 6 (una de ja baja 0.017); el resto, idéntico.
- Latino: el camino exige `diag["cjk"]`; sin escritura CJK no se lee dos veces (`tests/test_cjk_contraprueba.py`). Huella idéntica por construcción.
- Suite rápida (`-m "not slow"`) verde.

## Costo (con carga de la máquina, no publicable)

Una lectura más SOLO en páginas CJK `ruidosa`: 3.2 s (con mediana) y 2.6 s (sin ella) por imagen sintética, o sea ~+2.6 s (~+80 %) en esas
páginas. En XFUND, 6 de 100 páginas. Falta medirlo con la máquina quieta.
