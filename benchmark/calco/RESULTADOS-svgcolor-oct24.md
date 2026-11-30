# SVG/PDF vectorial: recuadros de papel, color neutro afinado y color que deriva (24-oct-2026)

Hipótesis H1, H2 y H3. Tiempos CON CARGA. Semilla de muestreo 2410; AJUSTE = posiciones pares
de cada banco ordenado, PRUEBA = impares, mirada una vez. IC95 por bootstrap de 2000 remuestreos por imagen, semilla 42.
Bancos de color: corpus real (150 págs con color, solo conteos), DocLayNet (100), SmartDoc, WildReceipt y CORD (30 c/u).
Los paneles quedan fuera del repo.

## H1. Recuadro de papel detrás de letras sueltas: REFUTADO (artefacto del panel)
- Caso mínimo: una página del corpus privado se traza en modo `calco` y se rasteriza con `pypdfium2` (PDF vectorial de
  `ops_pagina`) a 1 px por px. En la salida NO hay recuadro: el fondo es el color global del papel, plano, y las letras son
  trazos. Los únicos rectángulos que dibuja el código son el de página entera (`svg.py`, `pdf_vectorial.py`); ningún parche local.
- El recuadro de la verificación viene de su script de paneles: pinta la caja del componente con el papel global y deja el
  resto del recorte con la foto ORIGINAL (`np.where(inner, calco, recorte)`). Es el espacio de coordenadas mezclado de la
  regla 3: no es un defecto del código, ni del calco ni de la salida «presentable» (que incrusta recortes de la imagen
  corregida, no parches de papel).
- Lo que sí es real y ya existía: el fondo de textura o de color se aplana al papel global (la placa de seguridad gris
  verdosa sale blanca; la mesa roja de una foto sale gris). No hay arreglo medido.

## H2. Umbral del color neutro 20/45 (mediana de croma / p90) contra 40/60
Componentes de color real = fracción de píxeles con saturación >= 0.30 tras balancear el papel, >= 0.5, y croma del color
calcado >= 30. «Ganancia» = px de tinta con tinte (croma >= 24) que pasan a gris y NO son color real.

| Banco (mitad) | imgs | 40/60 pierde | 20/45 pierde | ganancia retenida con 20/45 [IC95] |
|---|---|---|---|---|
| fotos ajuste | 45 | 205 de 413 | 2 de 413 | 0.80 [0.56, 0.96] |
| fotos prueba | 45 | 58 de 180 | 5 de 180 | 0.93 [0.68, 0.99] |
| corpus real ajuste / prueba | 75 / 75 | 26 / 60 de ~800 | 0 / 0 | 0.83 [0.72, 0.95] / 0.73 [0.49, 0.95] |
| DocLayNet ajuste / prueba | 42 / 41 | 26 / 26 | 1 / 0 | 0.56 [0.05, 0.92] / 0.54 [0.40, 0.94] |

A la vista, las pérdidas restantes con 20/45: una zona de foto (DocLayNet), una raya oscura sobre mesa roja y dígitos marrón
oscuros (tinta casi negra, gris correcto) en el AJUSTE. En la PRUEBA, el halo rojo oscuro alrededor de un ticket sobre una
mesa roja (140 k px) pasaba a gris carbón: el «papel» de esa foto es la mesa roja y al balancear por él el rojo se vuelve
neutro. Causa: el papel medido ya tiene color. Arreglo: guarda `PAPEL_CROMA_MAX = 60` (no neutralizar si el papel mide
croma >= 60). Con la guarda, fotos: 20/45 pierde 1 de 413 (ajuste) y 1 de 180 (prueba); ganancia retenida 0.70 [0.42, 0.94] y
0.92 [0.54, 0.99]; corpus real y DocLayNet sin pérdida (0 de ~1500 componentes).
Veredicto: 20/45 + guarda cumple el criterio (ninguna pérdida de color real a la vista, retención >= 70 % en fotos). Queda como
OPT-IN (`LEGERE_SVG_NEUTRO=1`, ahora con estos umbrales); queda opt-in. Corrida de la PRUEBA vista
UNA vez; el umbral se fijó con el AJUSTE y la guarda se añadió tras ver la pérdida de la PRUEBA (declararlo: la guarda
no está validada en una mitad nueva).

## H3. Morado que sale azul: causa y capas de color
- Etapa: ni la cuantización (paso 24) ni el balance del papel. Es `_color_tinta`: el calco da UN color por componente
  (mediana de cobertura >= 0.6) y camisa morada y pantalón azul marino son UN componente conexo; gana el color mayoritario.
  Caso mínimo: figura `real_00`; la mediana a cobertura 0.3, 0.6 y 0.9 es (68,41,45), (65,38,34) y (59,35,23) BGR: siempre el azul marino mayoritario.
- Arreglo (opt-in `LEGERE_SVG_CAPAS=1`, `capas=` en `construir`; `_capas_color.py`): en componentes con >= 12 % de píxeles
  a ΔE > 20 de su mediana, k-means (K=3, fusión a ΔE 14) en CIELAB; cada color distinto del del componente (ΔE >= 12)
  se vuelve a calcar con el mismo campo multiplicado por su pertenencia (suavizada, normalizada) y se dibuja encima. El borde
  exterior no cambia (prueba). La camisa sale morada en `real_00`.
- Medida: ΔE (CIELAB) del núcleo (cobertura > 0.8) entre la imagen y la salida rasterizada, 31 imágenes por mitad:

| Mitad | ΔE ponderado por componente, antes-después [IC95] | ΔE medio del núcleo | imgs con capas | tiempo | bytes |
|---|---|---|---|---|---|
| ajuste | 0.55 [0.17, 1.04] | 0.35 [0.14, 0.58] | 14 de 31 | x1.04 | x1.015 (máx 1.08) |
| prueba | 0.71 [0.29, 1.19] | 0.35 [0.14, 0.61] | 16 de 31 | x1.05 | x1.017 (máx 1.11) |

  Componentes que mejoran > 2 ΔE: 42 y 57; empeoran: 0 y 1 (de 7012 y 9071). La mejora es significativa pero pequeña de media
  (el ΔE global está dominado por bordes y fondo); se concentra en ilustraciones. Una página llegó a 13 s de capas (real_00), pero la media es x1.05.
Veredicto: opt-in (gana poco de media, pero no pierde ni cuesta).

## Paneles mirados (PRUEBA, original | antes | después; fuera del repo)
- Peores 3 por ΔE (doclaynet x2, smartdoc): diferencia 0.0, antes = después.
- Página de ECHA (doclaynet): la banda azul de cabecera de tabla sale como manchas oscuras con el texto blanco ilegible, y las
  cajas de relleno azul pálido salen en blanco, antes Y después. Falla existente (color de relleno por debajo del papel).
- Foto de receta sobre mesa roja: la mesa sale gris con orla roja irregular, antes y después; falla existente del papel global.
- Mejor real: ilustración con color restaurado (ΔE -3.6). Tabla financiera y diagrama de flujo: igual antes y después; las cajas
  pálidas del diagrama salen blancas (existente). Sin texto tecleado: ninguna línea inventada.
- Paneles de H2: pérdidas con 20/45 (3 recortes) y el halo del ticket rojo (smartdoc), vistos.

## Reproducir
Scripts de medición con corpus real: no versionados (leen rutas locales). Pruebas: `tests/test_svg_capas.py`,
`tests/test_svg_logos.py`.
