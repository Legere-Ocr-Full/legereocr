# Página híbrida: de la suma de imágenes a imágenes grandes con tinta sin explicar

Regla anterior: `nativa` exigía que la SUMA de las áreas de los objetos imagen fuera < 0.30. Logos, sellos y
firmas sueltos que sumaban 30 % o más mandaban a OCR completo una página con texto exacto (2.5 s en vez de 0.3 s,
y texto de OCR en vez del exacto). Regla nueva: ver `LEGERE_OCR_REGIONES` en docs/CONFIGURACION.md.

## Censo (corpus real privado, solo lectura; evidencia local en `benchmark/validacion/hibrida/` (no publicado), gitignorada)

130 páginas con capa útil y alguna imagen, de 28 PDF. Regla anterior = híbrida: 68. Todas tienen una componente
grande (0.28 a 1.0 de la página): en este corpus NO hay páginas de «muchos logos pequeños».

Hallazgos que cambiaron el diseño:

| Hallazgo | Consecuencia |
|---|---|
| Solo E1 con corte en 0.30 sobre la componente grande pasaba 3 páginas a nativa (28-30 %): eran diagramas con texto dentro de la imagen; recall del texto de OCR en la capa nativa 0.67-0.78 | E1 solo descarta si NO hay componente de 10 % o más; el resto va a E2 |
| 16 páginas son un membrete o marca de agua clara de fondo (89 % de la página) con la tabla nativa completa | E2 las pasa a nativa |
| Medir la tinta sobre el render de la página falla: las rayas y rellenos vectoriales de la tabla cuentan como tinta | La tinta se mide sobre los píxeles de la imagen |
| A 50 ppp con promedio de área el texto fino del escaneo sube por encima de gris 140 (una página con texto escaneado pasaba a nativa, recall 0.19) | Umbral gris 200 sobre el render de la imagen |

Separación de la tinta sin explicar (fracción del área grande): marcas de agua y membretes ≤ 0.0048; páginas con texto
en la imagen ≥ 0.0132. Umbral `TINTA_MAX` = 0.008 (corte entre ambos grupos; margen 1.7x y 1.6x).

## Antes y después

| | Antes | Después |
|---|---|---|
| Páginas híbridas (68 de las 130) | 68 | 52 |
| Páginas que pasan a nativa | | 16 (membretes o marcas de agua claras de fondo, de 3 documentos; revisadas a la vista) |
| Páginas que pasan a OCR (nativa→híbrida) | | 0 (la regla solo convierte híbrida→nativa) |

Recall de las palabras del OCR actual dentro del texto nativo, en las 16 páginas que cambian: 13 de 16 con recall
≥ 0.92; las 3 restantes (0.62-0.83) son páginas donde el OCR lee la propia marca de agua («fragmentos» de ella):
excluidos esos fragmentos el recall es 0.96-0.99. Es decir, el texto nativo es completo y el OCR añadía ruido.

## Costo (por página con imágenes, una vez calientes pdfium y cv2)

- Páginas con suma < 0.30 (solo E1): mediana 1.0 ms, p90 6.7 ms, máx 16 ms (domina la extracción de cajas de
  pdfium, que ya existía; la rejilla y las componentes cuestan ~0.3 ms).
- Páginas con suma ≥ 0.30 (E1 + E2): mediana 73 ms, p90 93 ms, máx 143 ms (decodificar la imagen). Las que siguen
  híbridas pagan esos ~70 ms antes de los ~2.5 s del OCR; las que pasan a nativa ahorran ~2.4 s.

## Límites conocidos

- Las páginas de este corpus con una imagen de 20-30 % de la página con texto dentro (diagramas, 13 páginas de un
  mismo documento) siguen como nativas, como antes (suma < 0.30): su texto de imagen se pierde. Es un hueco
  anterior a este cambio; E2 podría cubrirlo ampliando la puerta de E1, con el costo de ~70 ms por página con imagen
  grande. No se hizo: queda como decisión.
- El umbral 0.008 se fijó con pocas familias de marca de agua; una más oscura que gris 200 cae a OCR (dirección segura).
- El texto de una página rotada o con más de 64 imágenes no se mide: va a OCR como antes.
