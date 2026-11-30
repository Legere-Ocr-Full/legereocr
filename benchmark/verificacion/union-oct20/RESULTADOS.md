# Segunda verificación de `mejora-union`, 20-oct-2026

Piezas: banco nuevo, pareado con IC95, búsqueda de falsas, reales, pruebas. Defecto encontrado y corregido.

## Veredicto: CONFIRMADO CON SALVEDADES (y una corrección)

Las mejoras ganan recall significativo en datos nuevos, pero la regla «retícula perdonada con puntaje >= 3.5» unía tablas
distintas con la misma cabecera y otros anchos. Con la cuenta de numeración como condición, las falsas nuevas desaparecen y
el recall se conserva.

## Datos nuevos (generador propio `generar.py`, semillas 50000, 52000 y 54000; ninguna usada antes)

Dos páginas por documento; 18 tipos de caso (+6 de retícula): numeración con punto, entero pegado a texto, cabecera de
2 filas, cabecera que difiere solo en el año, dos listas numeradas seguidas, misma cabecera con otros anchos, tablas de otra
oferta con la misma plantilla. Los `limite_*` son indistinguibles por forma de una partida y se informan aparte.
vA 108 docs, vB 36, vC 72 (216 saltos). OCR una vez; «antes» = `LEGERE_UNION_MEJORAS=0`, mismo OCR.

| Conjunto (216 saltos) | Recall | Falsas (tasa sobre negativos) |
|---|---|---|
| enviado (0 -> 1) | 0.648 -> 0.750, +0.102 IC95 [+0.043, +0.171] | 0.469 -> 0.500, +0.031 [-0.016, +0.082] |
| sin `limite_*` | 0.648 -> 0.750, +0.102 [+0.044, +0.169] | 0.348 -> 0.370, +0.022 [-0.037, +0.084] |
| corregido (0 -> 1 + fix) | 0.648 -> 0.750, +0.102 [+0.043, +0.171] | 0.469 -> 0.453, -0.016 [-0.048, +0.015] |
| corregido, sin `limite_*` | igual recall | 0.348 -> 0.315, -0.033 [-0.073, 0.000] |

La tasa absoluta de falsas es alta (0.35 sin límite) porque el banco es adverso a propósito y la mayoría ya se unían ANTES
del cambio (misma cabecera o año distinto en la cabecera, glosarios sin cabecera: `cab_anio` 7 de 8, `dos_listas_texto` 4 en vA,
`plantilla_otra_oferta`, `cab_igual_texto`). Eso es preexistente, no del cambio, pero es el límite real de la función.

## Falsas que el cambio creaba (hallazgo)

Con el código enviado: 1 en vA, 1 en vB y 3 en vC se unían solo por `reticula_distinta` perdonada con
cabecera_repetida (3.0) + columnas_compatibles (1.0) = 4.0 >= 3.5, sin numeración (casos «otra oferta con la misma
cabecera» y «cabecera con año distinto y otros anchos»). Por el lado bueno, el reinicio de numeración tras cabecera propia
quita 3 falsas (cabecera casi igual/igual con numeración que reinicia) y el entero pegado/retícula perdonada con numeración
ganan 5 continuaciones en vA/vB y 4 en vC. Neto enviado: +2 falsas en vA/vB (netas +0.022, no significativo) y +3 en vC.

Corrección: la retícula solo se perdona si, además del puntaje, está la señal
`numeracion_continua`. Resultado: las 9 continuaciones con retícula desplazada se conservan, 0 falsas nuevas en los tres
bancos. Prueba nueva `test_reticula_desplazada_sin_numeracion_no_se_perdona` (falla sin el arreglo). Coste conocido: una
continuación con cabecera repetida y otros anchos pero SIN numeración ya no se une (recall perdido, no medido en el banco
porque `cab_rep_otra_reticula` lleva numeración).

Quedan como límite aceptado (`limite_cab_casi_num_otra_reticula`, +1): cabecera casi igual (una palabra más) con numeración
que sigue y otros anchos; por forma es una continuación.

## Búsqueda específica

* Numeración con peso 2 sola: dos listas seguidas 1..N y N+1..M con cabecera propia NO se unen (`sigue_num_cab_propia`,
  `listas_num_otra_reticula`: 0 uniones en 20 docs; con título nuevo, 0 en 8). Sin título ni cabecera propia sí se une, y eso
  ya ocurría antes (límite).
* Entero pegado: sondeo sin OCR de 240 combinaciones (cabecera igual/año/otra/casi/ninguna x 4 clases de cuerpo x
  numeración x 4 desplazamientos x 2 consensos): los únicos cambios 0 -> 1 son retícula perdonada (arreglada) y 12
  reinicios de numeración pegada que ahora se separan (mejora).
* Cabecera comparada entera: cabeceras que difieren solo en un dígito (año, trimestre) se tratan como repetidas (ya ocurría
  con igual número de columnas; el cambio no lo agrava).

## Documentos reales (solo lectura; solo conteos)

15 documentos con tablas numéricas de varias páginas (ventana de 6 páginas, seleccionados por densidad numérica, sin
nombres), 42 fronteras con tabla a ambos lados, OCR una vez bajo tope de 8 GB. Uniones: antes 18, enviado 18, corregido 18;
0 fronteras cambian, así que no hubo nada que inspeccionar a mano. Sin verdad por salto: solo «no hay daño».

## Pruebas

`pytest -q tests/test_union*.py`: 49 passed en el código enviado; 50 passed con la corrección y su prueba. `-m "not slow"`
verde. `casa` (banco propio de la versión) sin cambio: 32/32, 0/96 con la corrección.

## Reproducir

    generar.py DIR 108 50000 ; generar.py DIR 36 52000 ; generar.py DIR 72 54000 reticula
    segunda/analizar_a_pkl.py RAIZ DIR SALIDA.pkl      # OCR una vez, bajo con_tope.py --gb 8   (no publicado)
    LEGERE_UNION_DATOS=<carpeta con vA.pkl vB.pkl vC.pkl y sus json> benchmark/union/senales.py --bancos vA vB vC --salida r.json
