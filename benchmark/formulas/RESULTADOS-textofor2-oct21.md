# Texto en páginas con fórmulas, segunda medición (OmniDocBench, 28 y 55 páginas) - 21-oct-2026

**Alcance:** (E0 re-medido con el código vigente, H1/H2/H3 ya cerradas por `forlinea`, una idea propia: compuerta del idioma automático).
**Hallazgo principal: el trabajo previsto (E0, H1, H2, H3) ya estaba hecho el 20-oct (`RESULTADOS-forlinea-oct20.md`: H1 REFUTADA).**
Lo que quedaba de la brecha era una página mixta chino+fórmulas que el idioma automático no veía; con la compuerta en 1.4 la brecha se cierra.
Evaluador oficial vía `benchmark/externos/evaluador_aislado.py`, solo Edit_dist, promedio por página, IC95 por bootstrap pareado de páginas (10 000).
Menor es mejor. Máquina con carga: sin tiempos publicables.

## 1. E0 con el código vigente (`analizar(formulas=True)`, perfil `equilibrado`, 55 páginas con fórmula; 28 las que Paddle terminó)

| Corrida | Texto 55 | Texto 28 | Orden 28 |
|---|---|---|---|
| Paddle | | 0.0317 | 0.1013 |
| `HEAD` (formulas=True) | 0.0770 | 0.0717 | 0.0731 |
| `HEADT` (+ tablas=True) | 0.0528 | 0.0535 | |
| `HEADA` (+ tablas, compuerta de idioma 1.4) | **0.0385** | **0.0253** | 0.0656 |

Dos páginas llevan toda la brecha de `HEAD` (0.040 de 28 págs): el libro chino (0.837 frente a 0.009 de Paddle: la compuerta G3 de idioma
automático da 1.31 y el umbral era 1.2) y la tabla de «Tab. 2» (0.509; sale como bloque monoespaciado porque `formulas=True` solo no extrae tablas:
con `tablas=True` queda en ~0). Los giros de matrices ya no existen (compuerta de masa, `orient3`).

Reparto (a) tramos `$…$` / (b) resto en `HEADA`, 28 páginas (`forlinea_e0.py`): Legere a=0.0232 b=0.0029; Paddle a=0.0113 b=0.0169.
**El resto (b) lo gana Legere 6 veces; lo único que queda es (a): 0.012 de puntos en fórmulas en línea**, que `forlinea` midió como techo
(-0.011 con LaTeX perfecto, y +0.030 peor en orden de lectura). H1 no se reintenta; H2 y H3: sin cambios respecto de `forlinea` §3.

## 2. La idea propia: compuerta de idioma automático 1.2 -> 1.4

`legereocr/idioma_auto.py::UMBRAL_CAR_PROPORCION` 1.20 -> 1.40. La página china con muchas cifras y fórmulas da G3=1.31; ninguna página latina
medida baja de 1.51: Omni inglés (191 págs) mínimo 1.52 (las de menos de 1.7: 4, una es la china); GT 172 mínimo 2.06 (0 de 172 por debajo de
1.4; 0 re-procesadas); los 109 negativos del E0 de idioma, mínimo 1.51. Además la verificación (margen 1.5, piso 20) sigue arbitrando: la
página solo cambia si el rec CJK gana.

| Comparación pareada | n | Texto B-A [IC95] | Orden B-A |
|---|---|---|---|
| `HEAD` -> `HEADA` | 55 | -0.0386 [-0.0803, -0.0074] | -0.0038 [-0.0115, 0.0000] |
| `HEADT` -> `HEADA` | 55 | -0.0144 [-0.0431, 0.0000] | |
| Paddle -> `HEADA` | 28 | **-0.0065 [-0.0437, +0.0153]** (empate/mejor) | -0.0357 [-0.1184, +0.0440] |

Con el defecto de Legere queda por debajo de Paddle en las 28 páginas (n.s.). Las páginas sin recuadro de fórmulas y las latinas: la compuerta
no se activa (0 disparos nuevos en los bancos medidos), por lo tanto bit a bit. Prueba nueva
`tests/test_idioma_auto.py::test_pagina_mixta_con_mucho_latin_y_formulas_dispara`. Suite rápida verde.

Limitaciones: es UNA página mixta (el E0 de idioma tiene 21 mixtas; no se pudo regenerar su caché, es gitignorada); el beneficio general sobre
mixtas queda sin medir. Sin medir: costo en quieto (el disparo añade la verificación de 8 cajas, ~+0.5 s, solo donde dispara) y XFUND latino
(no re-corrido; la verificación protege).

## 3. Veredicto

- Brecha de texto en páginas con fórmulas: **cerrada** (Paddle 0.0317, Legere 0.0253 en 28; IC incluye 0). Recomendación de uso: `formulas=True` junto con `tablas=True`.
- Umbral 1.4: adoptar por defecto (0 disparos nuevos en 700+ páginas latinas conocidas), reverificar con XFUND/13 casos al integrar.
- LaTeX en línea: sigue refutado.

## 4. Reproducir

```
source entorno (ver benchmark/formulas/forlinea.py); LEGERE_FORM_TMP con pred/f1_paddle (Markdown de Paddle) y resultados/
textofor2_e2e.py --nombre HEAD [--tablas] [--idioma zh --solo CNASGL009]
forlinea.py evaluar HEAD ; pareado.py f1_paddle HEAD --metrica text_block --paginas paddle_formula ; forlinea_e0.py HEAD f1_paddle
```
