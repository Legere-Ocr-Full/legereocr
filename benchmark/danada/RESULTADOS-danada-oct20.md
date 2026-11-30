# Páginas muy dañadas (GT fuerte): hacia el techo (20-oct-2026)

**Límites: faltan los tiempos con máquina quieta y la prueba de que la señal barata
(sin pase extra del detector) reemplaza a `contar_no_rectas`.** Todo es el estrato `fuerte` del GT de 172 imágenes
(43 bases), perfil `auto`, nivel 2 activo. Partición ajuste/prueba por base, semilla 42 (`benchmark/danada/comun.py`).
Corridas (requieren `LEGERE_CORPUS_GT` = carpeta del corpus GT): `benchmark/danada/correr.py NOMBRE [--env K=V] [--forzar] [--dir D]` (resultados en
`benchmark/danada/resultados/`, gitignorados). IC95 = bootstrap pareado por base, 2000 remuestreos.

## Resultado

| lectura de fuerte | CER | delta vs base [IC95] | ajuste | prueba |
|---|---|---|---|---|
| base (defecto `equilibrado`) | 0.1112 | - | - | - |
| `LEGERE_PLIEGUES=1` anterior (UVDoc compuertado, ahora `=uvdoc`) | 0.0794 | -0.032 [-0.065, -0.008] | -0.028 | -0.036 |
| UVDoc siempre que haya señal (sin compuerta de confianza) | 0.0690 | -0.042 [-0.075, -0.016] | -0.046 | -0.037 |
| **`LEGERE_PLIEGUES=1` nuevo (rectificación por columnas, 2 candidatas)** | **0.0391** | **-0.072 [-0.112, -0.038]** | **-0.077** | **-0.066** |
| techo: la misma página limpia | 0.0260 | | | |
| oráculo por página entre las 14 variantes medidas | 0.0311 | | | |

Significativo en ajuste y en prueba. La señal (>= 3 líneas con polígono no recto) no dispara en las 129 imágenes
limpia/leve/media (129/129 textos idénticos con la opción encendida), ni en los 13 casos (0/13), ni en XFUND dentro del
pipeline (2 de 250 imágenes la disparan con la imagen cruda y ninguna con la corregida: diagnóstico idéntico).

## 1. Descomposición del error (fuerte base, 0.1112; limpia 0.0260)

Operaciones de edición sobre el texto plano (`descomponer.py`): borrados largos (>= 12 car.: texto perdido) 0.037,
borrados cortos 0.032, inserciones largas (líneas fantasma / fuera de orden) 0.010, inserciones cortas 0.013,
sustituciones 0.019. Es texto perdido y fragmentado, no mal leído. Dudosas descartadas: incluirlas EMPEORA (0.1211),
no cuestan nada. Volteos: 1 en 43 páginas. Por bolsa de palabras (`bolsa.py`): WER ordenado 0.206, falta de palabras 0.146;
el orden/fragmentación aporta 0.060 (limpia 0.029). Concentración: 12 de 43 páginas, todas con `Folding`, explican casi
todo el exceso (25 con pliegue: 0.170; 18 sin: 0.036, hallazgo previo de `benchmark/restauracion`).
Causa mirada en imágenes: el pliegue desplaza el texto en vertical hasta 1 alto de línea según la columna; las líneas
se parten en 2-4 fragmentos que el orden de lectura separa; las cajas del detector se solapan. La lectura de cada
fragmento es buena (confianza ~1.0): el daño es de geometría, no de reconocimiento.

## 2. Oráculos

- Por página entre base / UVDoc compuertado / UVDoc forzado: 0.0652. Con UVDoc dos veces y relleno: 0.0584.
- Entre todas las variantes medidas (14): **0.0311** (techo 0.0260). Quedan ~0.005 sobre el techo alcanzable con lo
  existente, y la mayor parte de lo que falta es la página gt_025 (CER 0.30 con la mejor candidata de la API).
- La compuerta `gana_despliegue` (confianza media + retención) rechaza ganancias reales (p. ej. 0.197 -> 0.053).
  Entre base y UVDoc forzado, sobre las 23 páginas disparadas: confianza total (confianza x caracteres de líneas
  buenas) acierta 20/23 (dist 3647 frente a 3777 siempre-UVDoc y 3501 oráculo); confianza media 12/23 (peor que no elegir).

## 3. Ideas probadas (todas con número)

| idea | fuerte | veredicto |
|---|---|---|
| UVDoc forzado (sin compuerta) | 0.0690 | mejor que la compuerta, pero UVDoc recorta márgenes y no corrige el desplazamiento por columnas |
| UVDoc dos veces | 0.0829 | peor (oráculo 0.0584: sirve solo como candidata) |
| papel añadido (6 %) antes de UVDoc | 0.0801 | refutado: conserva márgenes (visto en gt_007) pero la lectura empeora |
| rectificación por columnas `dy(x)`, sobre imagen cruda y re-preprocesada (`col2`) | 0.0445 | gran palanca, SIN modelo |
| ídem con cizalla `x + k y` (pliegue inclinado, k elegido por nitidez) | 0.0503 | peor que sin cizalla |
| ídem, memoria 8 / ancho 12 / paso 4 (`col2`) vs memoria 12 (`cv2`), ancho 16 memoria 6 paso 5 (`cv3`), memoria 16 (`cv4`) | 0.0445 / 0.0440 / 0.0498 / 0.0454 | insensible a los parámetros salvo `cv3` (más ancho y paso: peor) |
| rectificar la imagen YA corregida (candidata A, `col_api`) | 0.0447 | gt_018 empeora (0.164 -> 0.272) con A sola |
| rectificar la cruda y re-preprocesar (candidata B, `col_api2`) | 0.0461 | similar, falla en otras páginas |
| tres rastreos con memoria 8/16 sobre B (`col_api3`) | 0.0455 | sin ganancia: no complementan |
| **A y B, gana la de más confianza total (`col_api4`)** | **0.0391** | **adoptada como `LEGERE_PLIEGUES=1`** (A y B fallan en páginas distintas) |
| re-OCR por línea no recta, ensanchar cajas, multi-hipótesis por línea | no repetidas | `benchmark/restauracion/RESULTADOS.md` §Pliegues ya midió re-OCR por línea (-0.015 a -0.023) y la causa no es de reconocimiento; el oráculo de orden por línea no se midió |

Mecanismo (`legereocr/pre/columnas.py`): mapa de tinta de 900 px; bandas de 12 columnas; cada banda se alinea (paso
máximo 4 px del mapa entre bandas contiguas, así el seguimiento es continuo) con el perfil de filas acumulado de las 8
bandas anteriores ya alineadas; `dy(x)` lineal a tramos; `cv2.remap` a resolución completa; sin modelos, ~0.3 s a 8 MP.
Intentos previos del repo (alabeo por rejilla, nitidez por búsqueda coordenada) empeoraban: la búsqueda coordenada de
el primer prototipo se queda en el alias de un paso de línea; el seguimiento continuo de el segundo no.

## 4. Veredicto

- **Opt-in (sin cambiar el defecto): `LEGERE_PLIEGUES=1` = columnas** (fuerte 0.1112 -> 0.0391); `=uvdoc` conserva el
  modo anterior. Documentado en `docs/CONFIGURACION.md`. Sin pérdida medida: limpia/leve/media idénticas, 13 casos
  idénticos, XFUND sin disparos dentro del pipeline.
- **No default todavía**: la señal exige un pase extra del detector por página (el costo que ya frenó el default) y los
  pliegues reales casi no existen (1 de 284 páginas reales con >= 3 líneas no rectas). Para promoverlo falta una señal
  gratis (derivada del primer pase) y que el equipo tome el costo con la máquina quieta. Los tiempos de esta corrida
  (con carga) no valen.
- Costo en páginas disparadas: dos OCR extra completos (A y B) más el pase de señal; en las demás, solo el pase de señal.
- La geometría cambia al ganar la candidata (como en fotos): el PDF buscable usa la imagen rectificada;
  `Transformacion` es la del preprocesado de la candidata ganadora, no modela el desplazamiento por columnas.
- Sin resolver: gt_025 (0.30), señal barata, página real con pliegue para validar fuera del sintético
  (augraphy `Folding` es agresivo), cizalla/2D para pliegues horizontales.

## Segunda verificación (verificación independiente, 20-oct-2026)

**Alcance: sospecha del generador, no-disparo en páginas sin pliegue, revisión de api.py, suite.**
Código en `benchmark/verificacion/danada/` (no publicado; `generar.py`, `medir.py`, `conteos_reales.py` (no publicado); reciben las rutas por argumento).

**Sospecha confirmada en su causa, refutada en su efecto.** El estrato `fuerte` usa el `Folding` de augraphy, que
desplaza el texto en vertical según la columna (`construir_corpus.py`): justo lo que la rectificación por columnas
deshace. Para separar «aprende el artefacto» de «sirve», se generaron 301 páginas nuevas (43 bases `limpia` x 7 tipos,
semillas 40000+): `columnas_x` (control positivo, dy(x) como augraphy), `cilindro` (abombado 3D), `diagonal`, `arruga`
(campo 2D), `libro` (lomo), y controles `perspectiva` y `horizontal` (pliegue horizontal). CER micro, sin/con
`LEGERE_PLIEGUES=1`, IC95 bootstrap pareado por imagen:

| tipo | sin | con | delta [IC95] | disparos (de 43) |
|---|---|---|---|---|
| columnas_x (control) | 0.3076 | 0.2283 | -0.079 [-0.122, -0.039] | 36 |
| cilindro | 0.2463 | 0.1741 | -0.072 [-0.112, -0.040] | 38 |
| libro | 0.0998 | 0.0816 | -0.018 [-0.038, -0.002] | 32 |
| diagonal | 0.1328 | 0.1137 | -0.019 [-0.055, +0.016] n.s. | 34 |
| arruga | 0.0905 | 0.0846 | -0.006 [-0.019, +0.007] n.s. | 37 |
| perspectiva, horizontal | idéntico | idéntico | 0 | 0 |
| **todas (301)** | 0.1371 | 0.1093 | **-0.028 [-0.038, -0.017]** | 177 |

De las 122 páginas cuyo texto cambia, 99 mejoran y 23 empeoran (peor caso +0.28 de CER en una `diagonal`; la
selección por confianza total no es infalible). La ganancia generaliza a curvaturas que no son dy(x), aunque es menor
que en augraphy (0.1112 -> 0.0391); en diagonal y arruga no se distingue de cero. Pliegue horizontal y perspectiva
no disparan la señal: sin efecto.

**Fotos reales deformadas** (UVDoc benchmark, 50, verdad = texto de Legere sobre la textura plana; SmartDoc-QA, 30):
sin efecto práctico. UVDoc 0.0901 -> 0.0895 (2 disparos), SmartDoc 0.0525 -> 0.0525 (4 disparos, 2 textos distintos);
el preprocesado de fotos ya endereza la página antes de la señal. `=uvdoc` da 0.0901 y 0.0525 (1 victoria en total).
**No hay evidencia de pliegue real**: el único respaldo es sintético.

**Sin pliegue:** 80 páginas reales nuevas (corpus de solo lectura, semilla 40000, incluye PDF nativos): 0 disparos, 0
textos distintos. XFUND: 168 de 250 imágenes medidas (se cortó por carga de la máquina): 0 disparos, 0 diferencias.
Perspectiva y horizontal sintéticos: 0 de 86 disparos.

**api.py:** el diff es correcto (ramas `columnas`/`uvdoc` separadas, `_pliegues_activo` conservado, `cv2.error` y
`ValueError` caen a «sin candidatas», tipos de `Transformacion` intactos; con `=uvdoc` la transformación no cambia).
Observaciones menores: `rectificar_columnas` no acota imágenes degeneradas (una de 1 px de ancho crea un mapa de
millones de filas), inalcanzable tras la señal de >= 3 líneas; y la geometría del PDF buscable sigue sin modelar el
desplazamiento. Suite `not slow`: 2148 passed, 15 skipped.

**Veredicto:** verificado como opt-in (ayuda sin dañar en páginas con deformación, neutro en fotos reales y en páginas
sin pliegue); parcial en el alcance (la cifra 0.0391 es del Folding de augraphy; con deformaciones propias, -0.028 global).
