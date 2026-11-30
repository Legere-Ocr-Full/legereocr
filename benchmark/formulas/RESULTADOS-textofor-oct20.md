# Texto de las páginas con fórmulas en bloque (OmniDocBench) - 20-oct-2026

**Alcance:** (descomposición, oráculo, arreglo probado con IC95, vigilancia sin pérdida). Fuera de alcance:
caracteres chinos y la página girada 270 grados (ver §1). Evaluador oficial de OmniDocBench (copia propia, `quick_match`,
solo Edit_dist), 55 páginas del banco de fórmulas; IC95 por bootstrap pareado de páginas (10 000 remuestreos). Menor es mejor.
Máquina cargada: sin tiempos.

> **Corrección tras la verificación independiente (`VERIFICACION-textofor-oct20.md` (no publicado)).** Las cifras de Paddle de este informe
> (0.0739 y «empate») están **contaminadas** por dos motivos:
> - una página que Paddle terminó después de la evaluación contaba como vacía (ED 1.0);
> - el filtro de `pareado.py` perdía las páginas `.jpg` (ya corregido), y por eso salían 25 páginas en lugar de 28.
>
> Cifras correctas en las 28 páginas con fórmula que Paddle terminó (promedio por página):
>
> | Motor | Texto ED |
> |---|---|
> | Paddle | 0.032 |
> | Legere antes | 0.165 |
> | Legere después | 0.094 |
>
> La diferencia de Legere frente a Paddle es +0.063 (IC95 −0.012 a +0.154): no es significativa, pero tampoco es un empate.
> La mejora propia de Legere (−0.079 en las 55 páginas) sí se reproduce.

## Hallazgo

La brecha de texto con Paddle (0.140 contra 0.036) **no es de OCR ni de fórmulas en línea**: es de ENSAMBLADO. Las páginas del
banco de fórmulas se armaban con la geometría pura porque `analizar(formulas=True)` no adjuntaba las regiones de PP-DocLayoutV3
al Markdown (solo `tablas=True` lo hace). Y, con regiones, un segundo defecto: los recuadros `inline_formula` de V3 (una
fórmula dentro de un renglón) son la región más pequeña que contiene el centro de la línea, así que **le roban la línea entera a su
párrafo** y esta sale como párrafo aparte, fuera de orden, partiendo el bloque del GT. Eso pasa también en el banco general.

## 1. Descomposición (25 páginas con fórmula que Paddle terminó; ED de texto promedio)

| | total | 1 página china | 1 página girada | resto (23) |
|---|---|---|---|---|
| Legere antes (geometría) | 0.1528 | 0.0346 | 0.0241 | 0.0941 |
| + regiones de V3 (T1) | 0.1340 | 0.0342 | 0.0241 | 0.0758 |
| + `inline_formula` no roba líneas (T2) | **0.0827** | 0.0342 | 0.0241 | **0.0244** |
| Paddle (PP-StructureV3) | 0.0739 | 0.0004 | 0.0000 | 0.0735 |

- **Chino:** Legere no tiene reconocedor chino en este perfil (la página sale sin caracteres CJK): 0.035 de la brecha. No es de
  fórmulas; es de idioma (la prueba general de la comparativa es solo inglés).
- **Página girada** (matrices que la orientación pone a 270 grados; V3 las ve como tabla): 0.024. Ya anotada en
  `RESULTADOS-formulas-oct20.md` §5.
- **Fórmulas en línea:** el evaluador convierte el LaTeX en línea de la verdad a Unicode (`textblock2unicode`) y quita
  símbolos antes de comparar; el Unicode de Legere (`∆x`, `x1`) cuesta casi nada. Poner LaTeX en línea (como Paddle) NO se
  probó porque no hay pérdida que recuperar: el resto de la brecha tras T2 es 0.
- **Texto de la fórmula en bloque:** ya lo calla el bloque `$$`; sin pérdidas apreciables. Guiones, griegas y emparejado: sin
  diferencia medible tras T2 (las pérdidas de la verdad como `1/3 < c`, cortes de palabra con guion, salen igual en Paddle).

**Oráculo:** arreglar las dos causas de ensamblado baja el texto de 0.1528 a 0.0827 (-0.070); lo que queda (0.059 de 0.083) es el
chino y la página girada. Sin ellas, Legere 0.0244 frente a Paddle 0.0735 en las 23 restantes.

## 2. Resultados con IC95 pareado

| Comparación | Páginas | Texto (B-A) | Orden (B-A) |
|---|---|---|---|
| Antes -> T1 (regiones) | 55 | -0.043 [-0.077, -0.010] | -0.050 [-0.100, -0.009] |
| Antes -> **T2** (regiones + inline) | 55 | **-0.079 [-0.109, -0.052]** | -0.055 [-0.105, -0.014] |
| T1 -> T2 | 55 | -0.036 [-0.051, -0.023] | |
| Antes -> T2 | 25 con Paddle | **-0.070 [-0.114, -0.032]** | -0.041 [-0.121, +0.007] |
| Paddle -> T2 | 25 con Paddle | +0.009 [-0.107, +0.125] **empate** | |
| Fórmula (ED) | 40 | 0.278 -> 0.277 (sin cambio) | |

Los 55: texto 0.153 -> 0.074, orden 0.147 -> 0.092. Sobre las 40 páginas que Paddle terminó: Legere 0.065, Paddle 0.062.

## 3. Sin pérdida: banco general (partición completa de OmniDocBench, V3 con tablas, `benchmark/markdown/medir.py`)

`reg_base` (antes) contra `reg_inline_texto` (la opción `inline="texto"`):

| Partición | Texto | Orden | TEDS |
|---|---|---|---|
| prueba (129) | 0.0746 -> **0.0598**, -0.0148 [-0.0224, -0.0082] | 0.1899 -> 0.1841, -0.0058 [-0.0106, -0.0019] | 63.8 = 63.8 |
| ajuste (62) | 0.0830 -> **0.0730**, -0.0100 [-0.0170, -0.0042] | 0.2114 -> 0.2026, -0.0088 [-0.0179, -0.0019] | 67.2 = 67.2 |

Mejora significativa en ambas, sin pérdida en tablas. GT 172 y XFUND: no se re-corrieron, porque no tocan el OCR ni las regiones
(solo cambia a qué párrafo va una línea ya leída en el Markdown). Suite rápida: 2184 pasan, 16 omitidas.

## 4. Veredicto y cambios de código

- **`ConfigRegiones.inline="texto"` POR DEFECTO** (`legereocr/salidas/md_regiones.py`): los recuadros `inline_formula` ya no
  capturan líneas. Gana significativamente en el banco general y en el de fórmulas, sin pérdida. `inline="region"` devuelve el
  comportamiento anterior.
- **`analizar(formulas=True)` adjunta las regiones de V3** cuando la página tiene fórmulas (`legereocr/api.py`): V3 ya corrió
  sobre esa página para encontrarlas, así que el costo extra es cero (caché compartido por página). Páginas sin fórmulas no cambian.
  Comprobado de punta a punta con la API en dos páginas del banco (Stewart_014 queda con el párrafo completo en orden).
- Test nuevo `tests/test_md_regiones.py::test_recuadro_inline_formula_no_roba_la_linea_a_su_parrafo`.
- Herramientas: `benchmark/formulas/textofor.py` (etapas `regiones` y `armar` sobre las cachés de `descomponer.py`),
  `benchmark/formulas/pareado.py` (IC95 pareado), `benchmark/markdown/medir.py` admite `LEGERE_OMNI_SRC` y `LEGERE_PM` (copia propia
  del evaluador) y usa el código del árbol en que corre; variante `reg_inline_texto` en `variantes.py`.
- Las salidas crudas de Paddle no se perdieron: seguían en la carpeta de trabajo de las fórmulas (43 Markdown); no se
  volvió a correr Paddle.

## 5. Reproducir

```
set LEGERE_OMNIDOC=... LEGERE_FORM_TMP=... LEGERE_MODELOS=... LEGERE_OMNI_EVAL=... LEGERE_PY_OMNI=...
descomponer.py ocr / detectar / leer --cajas V30.4 --modelo pix2text --nombre V304_p2t     (cachés ya existentes)
textofor.py regiones
textofor.py armar --nombre T2 --latex V304_p2t --regiones si          (inline="texto" es el defecto)
textofor.py armar --nombre T1 --latex V304_p2t --regiones si --cfg inline=region
descomponer.py evaluar T2 --completo ; pareado.py V304_p2t T2 --metrica text_block --paginas paddle_formula
General: LEGERE_MD_CACHE=_v3 medir.py legere --variante reg_inline_texto --particion prueba (y ajuste)
```
