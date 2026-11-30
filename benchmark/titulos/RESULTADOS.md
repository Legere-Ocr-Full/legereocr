# Niveles de título: Legere frente a Paddle (sonda con niveles escritos a mano)

Sonda: `sonda_niveles.py` (21 listas: 10 originales + 11 adversas; cuerpo = 20 px). Paddle =
`title_level.compute_levels_for_entries` (venv `venv_paddle37_ort`); Legere = `post/titulos.py` (con este cambio).
Una lista acierta solo si TODOS sus niveles coinciden.

| Motor | Originales (10) | Adversas (11) | Total (21) |
|---|---|---|---|
| Legere regla vieja de `markdown.py` | 5/10 | n/m | n/m |
| Paddle | 9/10 | 8/11 | 17/21 |
| Legere `titulos.py`, sin cambios | 9/10 | 10/11 | 19/21 |
| Legere + este cambio (entero sin punto, niveles sin saltos) | 9/10 | 11/11 | 20/21 |
| Legere + `dominio="es-legal"` (`profundidad_titulo`) | 10/10 | 11/11 | 21/21 |

- La única lista que el núcleo no resuelve es «CAPÍTULO I / ARTÍCULO 1» a una sola altura: la jerarquía es de
  convención jurídica, no de geometría ni de numeración. Vive en `dominios/es_legal.py::profundidad_titulo`
  (ranura opcional del contrato, `OpcionesMd(dominio=...)`); el núcleo no lleva palabras legales.
- Paddle falla las adversas por el ruido de medición (alturas 37/40/41 → niveles 1,2,1), por tres alturas casi
  iguales (2,3,1) y no usa negrita (el dato no existe en su entrada).
- Lo que NO se portó de Paddle: KMeans k=4 (peor que las clases por salto relativo: parte clases con ruido de 3 px) y
  la lista de palabras clave ABSTRACT/REFERENCES… (dependiente de idioma; ninguna lista de la sonda la necesita).
  El voto de tres de Paddle no se necesitó: tamaño + numeración basta.
- Limitaciones: sonda sintética (alturas dadas, no medidas por OCR); no hay verdad de niveles en OmniDocBench.

## Arnés de Markdown (sin regresión)

`benchmark/markdown/medir.py legere --variante base --particion ajuste` (62 págs, defaults actuales):
texto ED 0.1717 y orden ED 0.2542, idénticos a `p_prosa_tit` anterior (0.1717 / 0.2542): el evaluador ignora los
`#`, así que lo que cambia es solo el nivel. TEDS 56.9 (antes 62.2): la tabla la mueven los cambios aún no integrados de
`legereocr/tablas/`, no este cambio (que no toca tablas).
