# CJK con ruido `fuerte`: el CLAHE era la causa (oct-2026)

Sin hacer: comparar reconocedores PP-OCRv6 multilingües sobre las cajas verdaderas
(`cjkruido_rec.py` falla: el ONNX no embebe el charset; sin correr).

## Banco
`cjkruido_datos.py`: las 18 páginas de `cjk_banco` (7 líneas, letra 22/26/30 px) degradadas con 3 semillas: `fuerte`
(la de `medir.degradar`), `fuerte0` (igual sin giro, para el techo) y `media`; n = 54 por condición. Más `palida*`
(contraste bajo, sin ruido) y XFUND zh/ja (50 + 50).

## Descomposición (E0)
- Diagnóstico de una página `fuerte`: `ruidosa` = False (ruido global 1.2-1.9 < 4: el desenfoque lo baja) y
  `bajo_contraste` = True en parte. El único preprocesado que corría era el **CLAHE**, que realza el grano y parte las
  líneas: 9.5 líneas leídas frente a 7 reales.
- Detección (líneas leídas vs 7) CLAHE: 9.5; sin CLAHE: 7.0. Apagar niveles (`LEGERE_NIVELES_ZONA=0`) o la
  mediana no cambia nada (no actuaban).
- Oráculo (mejor de 12-36 recetas por página, con la verdad): 0.270 (fuerte) frente a 0.277 del cambio adoptado:
  queda ~0.007 por ganar en recetas; el resto es el reconocedor.

## Hipótesis
| | Veredicto | Número (CER `fuerte`, n=54, pareado contra el CLAHE) |
|---|---|---|
| H1 denoise que preserve trazos (NL-means h=8, bilateral, gauss 0.7) | refutada | NL-means 8: +0.09 a +0.28 (parte líneas); afilar tras el filtro: +0.02 a +0.19 |
| Causa real: CLAHE | confirmada | sin CLAHE -0.091 [-0.111, -0.071] |
| Mediana 3x3 sobre lo anterior (`ruidosa`) | gana en `fuerte`, neutra en `media` | -0.022 [-0.033, -0.010] en `fuerte` |
| H2 ampliar (umbral 24/32, x1.5, x2) | refutada | +0.007 a +0.017, no significativa o peor |
| H3 detección (umbral de caja 0.3/0.6, unclip, umbral binario) | sin efecto con CLAHE apagado | 0.000 |
| Binarizar (Otsu, Sauvola) | peor | +0.18 |

## Cambio adoptado (compuertas por diagnóstico, solo CJK)
1. `LEGERE_CJK_CLAHE_CT` (defecto 0): sin CLAHE en CJK.
2. `LEGERE_CJK_RUIDO_FONDO` (defecto 0.7): fondo muy ruidoso => `ruidosa` => mediana 3x3.
Latino: bit a bit igual (`cjk` solo se marca con idioma CJK; prueba en `tests/test_cjk_clahe.py`).

## Resultados (fuerte, antes -> después, Paddle, techo del rec con cajas verdaderas y mediana)
| Idioma | Letra | n | Antes | Después | Dif. pareada [IC95] | Paddle | Techo del rec (cajas verdaderas, mediana) |
|---|---|---|---|---|---|---|---|
| zh | 22 | 6 | 0.409 | 0.192 | -0.217 [-0.282, -0.162] | 0.106 | 0.165 |
| zh | 26 | 6 | 0.079 | 0.060 | -0.019 [-0.025, -0.016] | 0.028 | 0.056 |
| zh | 30 | 6 | 0.024 | 0.017 | -0.007 [-0.010, -0.005] | 0.005 | 0.018 |
| zh | todas | 18 | 0.171 | 0.089 | -0.081 [-0.135, -0.036] | 0.046 | 0.080 |
| zh-tw | 22 | 6 | 0.790 | 0.626 | -0.164 [-0.235, -0.092] | 0.475 | 0.585 |
| zh-tw | 26 | 6 | 0.475 | 0.418 | -0.057 [-0.072, -0.043] | 0.227 | 0.367 |
| zh-tw | 30 | 6 | 0.276 | 0.233 | -0.043 [-0.062, -0.020] | 0.089 | 0.186 |
| zh-tw | todas | 18 | 0.514 | 0.426 | -0.088 [-0.126, -0.056] | 0.264 | 0.379 |
| ja | 22 | 6 | 0.803 | 0.593 | -0.210 [-0.261, -0.145] | 0.223 | 0.536 |
| ja | 26 | 6 | 0.462 | 0.271 | -0.191 [-0.231, -0.159] | 0.076 | 0.262 |
| ja | 30 | 6 | 0.209 | 0.084 | -0.125 [-0.143, -0.107] | 0.012 | 0.085 |
| ja | todas | 18 | 0.491 | 0.316 | -0.175 [-0.205, -0.146] | 0.104 | 0.295 |
| todos | 22 | 18 | 0.668 | 0.470 | -0.197 [-0.236, -0.159] | 0.268 | 0.429 |
| todos | 26 | 18 | 0.339 | 0.250 | -0.089 [-0.128, -0.054] | 0.110 | 0.228 |
| todos | 30 | 18 | 0.170 | 0.111 | -0.058 [-0.083, -0.034] | 0.035 | 0.096 |
| todos | todas | 54 | 0.392 | 0.277 | -0.115 [-0.141, -0.090] | 0.138 | 0.251 |

Residual: Paddle (PP-OCRv5 por defecto) sigue por delante en ruido fuerte (0.138 contra 0.277 global; zh-tw 0.264,
ja 0.104). El techo del reconocedor de Legere con cajas verdaderas ya es 0.251, así que lo que falta está en el
reconocedor (rec_v5_server frente al reconocedor de Paddle) y no en detección ni preprocesado.

## Sin pérdida
- `media` (n=54): 0.0315 con y sin la compuerta de fondo (idéntico).
- Páginas pálidas (`palida3`, contraste de tinta 27-42, n=54): CLAHE apagado -0.0020 [-0.0043, +0.0001], zh-tw -0.008 significativo; `palida4`: -0.0018 n.s.
- XFUND zh/ja (100 págs): 0.3620 -> 0.3618, dif -0.0002 [-0.0012, +0.0005]; 1 mejor, 1 peor, 98 iguales.
- No corridos (latino no cambia por construcción y por prueba): GT 172, 13 casos, OmniDocBench.

## Reproducir
`cjkruido_datos.py DIR` -> `cjkruido_e0.py DIR SALIDA.jsonl --vars base,sc_med3,...` (bajo `con_tope.py --gb 8`) ->
`cjkruido_analizar.py SALIDA.jsonl --cond fuerte --ref antes`; Paddle: `cjkruido_paddle.py`; techo: `cjkruido_techo.py`;
tabla: `cjkruido_tabla.py`; XFUND: `cjkruido_xfund.py` + `--banco`.
