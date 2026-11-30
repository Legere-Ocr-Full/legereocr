# Notas al pie y cabeceras frente a Paddle (20-oct-2026)

**Alcance: H0 cerrada; efecto en texto ED medido; H1 y H2 sin potencia.** Sin medir: H1/H2 sobre la imagen
CORREGIDA y la variante `v3_prod` (la del producto tras el cambio de márgenes, sin `footnote`).

## H0: era un artefacto de la medición (y un hueco del producto)

`margenes.py` contaba como margen de V3 solo `header/footer/number`; Paddle sí contaba `footnote` y las imágenes de
cabecera/pie. V3 SÍ tiene `footnote`, `header_image`, `footer_image`. El producto (`salidas/md_regiones.py`,
`margen="descartar"`) tenía el mismo hueco: `MARGENES` sin nota al pie, que quedaba como texto de cuerpo.

Detección por línea de Legere (unidad = línea; positivo = su centro cae en una caja `header/footer/page_number/
page_footnote` de la verdad). Prueba, 129 págs, 345 positivas (`margenes.py deteccion`):

| Detector | P | R | F1 |
|---|---|---|---|
| V3 `header/footer/number` (antes) | 0.979 | 0.690 | 0.810 |
| V3 + `footnote` | 0.981 | 0.736 | 0.841 |
| **V3 + `footnote` + `header_image` + `footer_image`** (ahora) | 0.970 | **0.757** | **0.850** |
| Paddle (layout L) | 0.959 | 0.754 | 0.844 |
| Techo (verdad) | 1 | 1 | 1 |

Recall por clase de la verdad (antes / ahora / Paddle): `page_number` 0.99 / 0.99 / 0.97; `footer` 0.91 / 0.91 / 0.95;
`header` 0.64 / 0.67 / 0.68; **`page_footnote` 0.09 / 0.56 / 0.47**. Con la nota al pie V3 supera a Paddle en nota
(0.56 contra 0.47) y empata en F1 (0.850 contra 0.844). Los 8 falsos positivos restantes son `title` (4), `text_block` (2) y
sin clase (2).

Ajuste (62 págs, 185 positivas): F1 0.799 -> 0.819 (R 0.697 -> 0.757, P 0.935 -> 0.892); `page_footnote` 0.07 -> 0.31.
En ajuste la precisión baja más (9 -> 17 falsos positivos), pero el F1 sube igual en ambas particiones.

**Cambio en el producto** (`legereocr/salidas/md_regiones.py`): `MARGENES` = `header, footer, number, header_image,
footer_image`, y el descarte de margen se evalúa antes que el de gráficos (la imagen de cabecera/pie cuenta como margen).
**`footnote` NO entra** (decisión del equipo): en contratos y documentos legales la nota al pie lleva contenido y quien pide
`margen="descartar"` quiere quitar cabeceras, pies y folios, no notas. El defecto sigue en `conservar`. La MEDICIÓN
(`margenes.py`, `V3_MARGEN`) sí incluye `footnote`, porque es lo que el banco define como ignorable y es la comparación
justa con Paddle: el F1 de detección 0.850 contra 0.844 es de esa definición; el producto solo añade las dos clases de imagen.
Prueba: `tests/test_md_regiones.py::test_margen_descartar_quita_cabecera_e_imagen_de_pie_pero_conserva_la_nota`.

## H1 y H2: sin potencia (inconcluso, no refutado)

`notas.py filas` guarda las filas crudas de V3 (piso 0.05) para barrer el umbral por clase por debajo de 0.4 (la caché solo
trae regiones >= 0.4). Problema: la caché de análisis se hizo sobre la imagen CORREGIDA (enderezado + borde) y las filas
crudas se calculan sobre la ORIGINAL; solo coinciden en las páginas que el preprocesado dejó intactas. En ajuste son 10 de
62 (16 positivas), insuficiente para decidir. Con esa muestra (indicativo, no concluyente):

| Config (ajuste, 10 págs, 16 pos.) | P | R | F1 |
|---|---|---|---|
| V3 (umbral 0.4 todo) | 0.786 | 0.688 | 0.733 |
| `footnote` a 0.3 / 0.2 / 0.1 | 0.786 | 0.688 | 0.733 (sin cambio) |
| `header` a 0.2 | 0.800 | 0.750 | 0.774 |
| regla geométrica de nota (< 0.85x cuerpo, último tercio, marca inicial) | 0.786 | 0.688 | 0.733 (0 notas halladas) |
| misma regla sin exigir marca | 0.367 | 0.688 | 0.478 (peor) |

Lectura: bajar el umbral de `footnote` no añade nada (las notas que V3 no ve no están en la lista de filas); el único
indicio es `header` a 0.2 (+1 línea), sin significancia. La regla geométrica no halló ninguna de las 4 notas de la muestra y,
relajada, hunde la precisión. **Para decidir bien**: guardar las filas crudas DESDE el pipeline (sobre la imagen corregida,
gancho en `Legere._adjuntar_regiones`) y repetir `notas.py barrido` en ajuste y prueba.

## Efecto en el texto ED

Corrida terminada (20-oct, prueba, 129 págs, con carga; el script imprime el IC95 pareado pero no lo guarda en el JSON,
y no se repitió por su costo: horas por variante). Texto ED (menor es mejor) y diferencia contra `base` (conservar):

| Variante (qué se quita) | Texto ED | Δ contra base | Orden ED |
|---|---|---|---|
| `base`: nada (defecto `conservar`) | 0.0598 | — | 0.1841 |
| `gt`: márgenes del oráculo | 0.0617 | +0.0019 | 0.1862 |
| `v3`: cabecera, pie, folio, sus imágenes y `footnote` (la medición) | 0.0683 | +0.0085 | 0.1853 |
| `v3_antes`: sin imágenes de cabecera/pie ni `footnote` | 0.0685 | +0.0087 | 0.1853 |
| `pad`: márgenes que marca Paddle | 0.0704 | +0.0106 | 0.1883 |

Lectura: quitar márgenes cuesta texto ED aun con el oráculo (+0.002), porque parte del texto de cabecera y pie está en la
referencia. Con las regiones de V3 cuesta +0.0085, menos que con las de Paddle (+0.0106). En B.5 el IC95 de `v3_antes` era
[−0.0048, +0.0221] (n.s.) con un efecto parecido. **`margen` sigue en `conservar` por defecto**, y `descartar` es la opción
para quien no quiere cabeceras en la salida, con este costo conocido.

Texto previo a la corrida:

`margenes.py efecto` (ahora sobre `evaluador_aislado`, copia propia del evaluador y predicciones únicas por PID) con las
variantes `base, v3_antes, v3, gt, pad`. Bajo la carga de la máquina cada variante tarda horas (emparejamiento en prioridad
baja), por lo que al cierre no hay cifras. Base de esta corrida (prueba, 129 págs): texto 0.0598, orden 0.1841. NO es comparable con el 0.0781 de B.5: la diferencia es deriva de código, no del evaluador (el texto ED no usa TEDS ni su tope de tiempo). `textofor` bajó el texto de prueba de 0.0746 a 0.0598 (`benchmark/formulas/RESULTADOS-textofor-oct20.md`) y las regiones V3 van ahora por defecto en el Markdown; el 0.0781 es anterior a ambos cambios. Solo valen las diferencias pareadas de esta misma corrida.

Referencia ya medida (B.5): oráculo -0.0016, n.s.; `v3_antes` +0.0054
(IC95 [-0.0048, +0.0221]). Esperable: `v3` entre `v3_antes` y el oráculo, sin pérdida significativa.

## Veredicto

- **Adoptar** (hecho): `header_image` y `footer_image` en `MARGENES` del producto; la medición cuenta además `footnote`. F1 de detección 0.810 -> 0.850 en prueba (Paddle 0.844); 0.799 -> 0.819 en ajuste. Condición de la regla
  («sin pérdida significativa de texto ED») sin medir por tiempo; `margen` sigue en `conservar` por defecto.
- **H1 umbral por clase / H2 regla geométrica**: sin potencia; el hueco principal ya se cerró con H0.

## Reproducir

```
# entorno: omni.py (LEGERE_OMNI_DATOS, LEGERE_SINDATO_TRABAJO, LEGERE_MD_CACHE=_v3, LEGERE_MODELOS; evaluador: LEGERE_OMNI_SRC / LEGERE_OMNIEVAL_PY)
python -I -X utf8 benchmark/sindato/margenes.py deteccion --particion prueba
python -I -X utf8 benchmark/sindato/margenes.py efecto --particion prueba --variantes base,v3_antes,v3,gt,pad
python -I -X utf8 benchmark/sindato/notas.py filas && python -I -X utf8 benchmark/sindato/notas.py barrido --particion ajuste
```
