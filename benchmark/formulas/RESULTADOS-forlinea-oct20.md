# Fórmulas en línea y la brecha de texto con Paddle (OmniDocBench, 28 y 55 páginas con fórmula) - 20-oct-2026

**Alcance:** (E0 descomposición, H1 `formulanet_m` en los recuadros `inline_formula`, oráculo/techo, H2/H3 solo diagnóstico).
**Veredicto: H1 REFUTADA, no se adopta ni se cablea.** El render queda como pieza opt-in sin conectar (campo `Pagina.formulas_linea`), porque
hace falta para reproducir el techo. Evaluador oficial vía `benchmark/externos/evaluador_aislado.py` (copia propia por corrida), solo Edit_dist,
promedio por página, IC95 por bootstrap pareado de páginas (10 000). Menor es mejor. Máquina muy cargada: los tiempos son «con carga».

## 1. E0: de dónde sale la brecha (28 páginas con fórmula que Paddle terminó)

Texto ED: Paddle 0.0317, Legere (`T2`, defecto actual; reproducido al dígito: 55 págs 0.0737, orden 0.092) 0.0944; +0.063 [-0.012, +0.154].

**Tres páginas llevan toda la brecha, y ninguna es de fórmulas en línea:**

| Página (por tipo) | Legere | Paddle | Causa |
|---|---|---|---|
| libro chino | 0.855 | 0.009 | idioma: sin reconocedor CJK en este perfil |
| libro de álgebra lineal (matrices) | 0.602 | 0.000 | la página gira a 270 grados; sale basura |
| artículo con tabla (Tab. 2) | 0.520 | 0.000 | el texto cae dentro de una tabla de V3 |

Suman 1.977 de los 2.643 puntos totales de Legere: 0.0706 de 0.0944. Sin ellas (y sus páginas hermanas del mismo libro/artículo: 5 páginas
por prefijo, quedan n=23):

| n=23 | Texto ED |
|---|---|
| Paddle | 0.0367 |
| Legere `T2` | **0.0258** (Legere - Paddle = -0.011 [-0.057, +0.015], n.s.) |

Es decir: en las páginas donde el problema ES de texto con fórmulas, Legere ya está igual o mejor. La brecha del 28 es de idioma, giro y tabla.

Reparto (a) tramos de la verdad con `$…$` en línea / (b) resto, promedio por página (aproximado: se reparte el ED de cada par entre los pares de la
página; `forlinea_e0.py`): Legere a=0.037 b=0.063, Paddle a=0.011 b=0.017. En (b) las tres páginas de arriba son 0.0706; el (a) real de Legere
es 0.037 - 0.016 (chino) = ~0.02, contra 0.011 de Paddle: hay algo, pero es pequeño (ver oráculo).

## 2. H1: LaTeX en línea (y su techo)

Se leen los 946 recuadros `inline_formula` de V3 (41 de las 55 páginas, 23 por página con alguno) con `formulanet_m` y se emiten como `$…$` en el
lugar de las palabras OCR que caen bajo el recuadro (≥ 50 % del área de la palabra). **Techo** = el LaTeX de la verdad (`$…$` del bloque que
contiene el recuadro) pegado en el recuadro, alineado por programación dinámica monótona con el LaTeX leído: 903 de 946 recuadros con tramo.

| Columna | 55 págs texto | 55 orden | 28 págs texto | 28 págs orden |
|---|---|---|---|---|
| Legere `T2` (inline = texto OCR) | 0.0737 | 0.0920 | 0.0944 | 0.0898 |
| + `formulanet_m` en línea | 0.0728 | 0.1223 | 0.0922 | 0.1145 |
| + techo (LaTeX de la verdad) | **0.0570** | 0.1228 | **0.0832** | 0.1139 |
| Paddle (28) | | | 0.0317 | 0.101 |

Pareados (B - A, IC95):

| Comparación | texto 55 | texto 28 | orden 55 | orden 28 |
|---|---|---|---|---|
| `T2` -> `formulanet_m` en línea | -0.0009 [-0.0095, +0.0089] | -0.0022 [-0.0113, +0.0078] | **+0.0303 [+0.0122, +0.0509]** | +0.0248 [0.0000, +0.0554] |
| `T2` -> techo | -0.0167 [-0.0330, -0.0027] | -0.0111 [-0.0189, -0.0020] | **+0.0308 [+0.0146, +0.0494]** | +0.0241 [+0.0017, +0.0522] |
| Paddle -> `formulanet_m` en línea (28) | | +0.0605 [-0.0152, +0.1501] | | |
| Paddle -> techo (28) | | +0.0515 [-0.0233, +0.1419] | | |
| Paddle -> techo, 23 págs sin las 5 ajenas | | -0.0209 [-0.0680, +0.0084] | | |

Lectura:
- `formulanet_m` en línea **no mejora** el texto (-0.002, n.s.) y **empeora el orden de lectura** de forma significativa (+0.030 en 55). Ni el
  techo lo arregla (+0.031): el empeoramiento del orden es del formato (el evaluador trata distinto un párrafo con `$…$` en el emparejado de
  orden), no de errores de lectura. Por eso no hay variante «adoptar» posible.
- El techo del texto es -0.011 en las 28 y -0.017 en las 55 (significativo), pero deja 0.083 contra los 0.032 de Paddle en las 28: aunque se leyeran
  perfectas todas las fórmulas en línea, la brecha restante (+0.052) sigue siendo el chino, la página girada y la tabla. **No cierra la brecha.**
- Costo (no se adopta, pero se mide): `formulanet_m` 1.07 s por recuadro con carga (946 recuadros, 1009 s); 23 recuadros por página con alguno,
  ~25 s por página con fórmulas en línea y 18 s promedio en las 55, contra ~1.3 s/página del OCR. Pico de memoria 3.5 GB.
- Sin pérdida en páginas sin recuadros: las 14 páginas sin `inline_formula` de V3 salen **idénticas bit a bit** (`T2` vs variante); el cambio no
  existe si `formulas_linea` está vacío (prueba `test_sin_formulas_en_linea_el_markdown_es_identico`).

## 3. H2 y H3 (solo diagnóstico, páginas sin las 5 ajenas)

Pares con ED > 0.12 en `T2` (14 mayores): ensamblado — la leyenda/cabecera repetida de un problema de Putnam (0.43 y 0.68: el final de un
párrafo se pega con el título del siguiente, «**converges, and evaluate S.:** B4 In a tournament…»), un renglón de un pie de autor perdido, huecos
`____` de ejercicios escolares que el OCR no emite. Lectura: sumas/límites aplanados (`∑j=0x2`, `an+1/an`) y exponentes anidados — H3 (rec en
letras de estilo matemático, estructura 2D que el texto plano pierde); ahí SÍ ayudaría el LaTeX, pero el techo anterior dice cuánto: -0.011 y con
el orden peor. H2 (número de ecuación pegado a un bloque) no aparece entre los 14 mayores. Un renglón de cada familia es ya todo lo que se ve; no
hay una causa sistemática que arreglar con ensamblado en estas páginas.

## 4. Código y pruebas

- `Pagina.formulas_linea` (campo opcional nuevo; `tipos.py` sigue congelado). `salidas/markdown.py::_con_formulas_inline`/`_poner_inline`: el render
  marca (caracteres privados) las palabras bajo cada recuadro, deja el TEXTO ORIGINAL tras la marca (así el avance por carácter que mide títulos
  y el último carácter del renglón, que decide si el párrafo sigue, no cambian) y sustituye al final por `$latex$`; un recuadro en dos renglones
  sale una vez. Sin extractor cableado: nada lo activa por defecto ni con `formulas=True`.
- Dos trampas que costaron una medición mala (`I_fnm`: texto 0.1368, orden 0.1629): `dataclasses.replace` pierde `regiones` (atributo dinámico,
  no campo) y la página caía a la geometría; y cambiar el texto del renglón (largo o último carácter) cambia títulos y párrafos. Cubiertas por
  `tests/test_formulas_linea.py` (no publicado; 6 pruebas, las 6 fallan sin el cambio). `pytest -q -m "not slow"`: 2370 passed, 16 skipped.
- Pendiente: la comparación de Paddle usa la evaluación de la verificación (mismo evaluador, `T2` reproduce 0.0737 al dígito); no se re-evaluó
  Paddle con la copia aislada (la corrida se cortó por la carga de la máquina).

## 5. Reproducir

```
source entorno (LEGERE_OMNIDOC, LEGERE_FORM_TMP, LEGERE_MODELOS, LEGERE_OMNI_SRC, LEGERE_OMNIEVAL_PY, LEGERE_PADDLE_PRED)
forlinea.py leer --modelo formulanet_m --nombre fnm ; forlinea.py oraculo ; forlinea.py armar --nombre T2n
forlinea.py armar --nombre J_fnm --inline fnm ; forlinea.py armar --nombre J_oraculo --inline oraculo ; forlinea.py evaluar T2n J_fnm J_oraculo
forlinea_e0.py T2n f1_paddle ; pareado.py A B --metrica text_block|reading_order --paginas paddle_formula ; forlinea_resto.py A B
```
(cachés de `descomponer.py ocr` y `textofor.py regiones` ya existentes.)
