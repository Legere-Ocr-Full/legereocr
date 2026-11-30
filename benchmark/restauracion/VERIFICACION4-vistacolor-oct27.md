# Verificación independiente de «vista digital por defecto» (27-oct-2026)

Alcance: R1-R4 y el banco fresco; veredicto **DEFECTO CON ARREGLO** (arreglo aparte, medido). Sin cerrar: R2 parcial (ver abajo).

Verificación independiente. `techo` = `LEGERE_VISTA_RELLENOS/SEGURA/SUAVE/DIGITAL=0`; `variante` = por defecto.
Banco fresco (nada de las listas del autor): 540 páginas + 150 de confirmación + 6 fotos de recibo, imagen del OCR comparada por md5 (corregida, `techo` contra `variante`).

| grupo (fuente) | n | digital con el criterio original | con el arreglo |
|---|---|---|---|
| diapositivas/capturas JPEG | 120 (60+60) | 100 | 88 |
| PDF nativos rasterizados 150 y 300 dpi | 60+60 | 58 + 58 | 58 + 58 |
| infografías y gráficos | 70 | 50 | 43 |
| escaneos con defectos (manchas, sombras, desenfoque, PDF escaneados) | 99 | 47 | 41 |
| corpus real (páginas y 5 imágenes sueltas; solo conteos) | 45 | 43 | 41 |
| fotos de documento (inv3d) y de pantalla simulada | 10+10 | 0 | 0 |
| FUNSD test (escaneos binarizados) | 50 | 50 | 50 |
| SROIE (recibos escaneados) | 30 | 18 | 17 |
| escáner con papel saturado a 255 (sintético sobre manchas y sombras) | 30 | 26 | 21 |
| página nativa con una foto o escaneo pegado | 15 | 14 | 14 |
| digital recomprimido JPEG calidad 75 | 30 | 25 | 24 |
| viñeta de escáner con papel saturado (nuevo, confirmación) | 40 | 11 | 0 |
| subexpuesta con gradiente (nuevo, confirmación) | 20 | 1 | 0 |

Imagen del OCR idéntica (md5) en las 696 páginas. Fotos: 0 de 360 inv3d, 0 de 151 escenas, 6 de 148 fotos reales de recibos (4 %).

## R1, escaneos declarados digitales: la preocupación se confirma, en pequeño
- FUNSD es escaneo binarizado: 50 de 50 «digital», pero techo y variante son iguales (diferencia 0.003): inocuo. Los SROIE: 102 de 178 (57 %) «digital».
- Dañinos, con la vista de techo claramente mejor (mirados a la vista, original | techo | variante en `vistaverif4_vis/`):
  - escaneo subexpuesto con sombra: papel casi negro, la variante lo deja oscuro e ilegible (5 de 25 `sombra_gt`, fracción del color dominante 0.08-0.11);
  - viñeta con papel saturado: la variante deja esquinas grises y texto desvaído, techo lo aplana (5 de 30 saturados);
  - recibo con marco negro (SROIE) y una foto sobre mesa negra: papel gris frente al blanco de techo (4 de 178 y 1 de 148; leve).
- Manchas oscuras y reverso (show-through): techo no los quita; variante = techo, neutral.
- A favor de la variante (confirmado a la vista): en el escudo y en el certificado de colores del corpus real el techo tiñe (cian, piel pálida) y la variante conserva el original.

**Arreglo** (`pre/digital.py`): además de `exacto >= 0.70` pide
1. `uniforme >= 0.50`: la fracción de la región plana mayor que es de UN solo color (digitales verdaderos: p1 0.73; sombra cuantizada ~0.1);
2. `esquina <= 0.30`: la segunda esquina más afectada no tiene oscuro suave (viñeta; se mide en la página entera);
3. `papel_grano < 0.03` solo si la región mayor es oscura (< 60): papel claro con grano dentro de un marco plano.
Efecto: viñeta 11 -> 0, subexpuestas 1 -> 0, marco negro 5 -> 0; se pierden 12 de 120 diapositivas y 7 de 70 infografías (diseños con degradado en las esquinas), que vuelven a techo sin daño. Sin pérdida en PDF nativos. Pruebas: 5 nuevas en `tests/test_vista_digital.py`; suite rápida 4415 passed, 24 skipped.
Margen honesto: el umbral 0.03 del punto 3 separa 5 de 5 positivos, pero una diapositiva oscura de la confirmación lo supera (cae a techo, sin daño); no tiene más respaldo que ese.

## R2, página mixta: límite que NO se arregló
Una página nativa con una foto o escaneo oscuro pegado: 14 de 15 declaradas digitales; en 4 la vista de techo mejora el recorte pegado (en `mix_09` el escaneo pegado queda oscuro e ilegible en la variante). El parche es una región, no la página: distinguirlo de una foto legítima dentro de una infografía no se resolvió con un criterio simple. Queda como límite; el kill-switch `LEGERE_VISTA_DIGITAL=0` lo cubre.

## R3, digital recomprimido
JPEG calidad 75: 24 de 30 siguen detectadas (80 %; las fuentes: PDF 97 %, infografías 82 %). Diapositivas ya en JPEG: 73 %. Perder la detección solo devuelve la vista de techo.

## R4, falsos digitales en fotos
0 en fotos de documento (inv3d), 0 en pantallas simuladas (moiré, perspectiva, viñeta, JPEG 82), 0 en 151 escenas. En fotos reales de recibos, 6 de 148: 5 con el arreglo; en uno la variante es peor (papel gris con mesa negra, arreglado por el punto 3: ahora 5), en otro mejor que techo (techo borra el texto).

## Otros hallazgos (fuera de H0)
- En una foto de pantalla simulada (`pant_00`) la variante dibuja un rectángulo gris pálido que ni el original ni techo tienen (formato falso, atribuible a RELLENOS/SUAVE, no a la señal digital): revisar antes de dejar RELLENOS por defecto.
- Costo con carga: la señal añade ~0.056 s por página (0.043 s la del autor; +0.013 s el arreglo), un 2 % del tiempo total de página (~1-2 s con OCR). Contra la sola corrección previa de techo (0.18 s) es ×1.3: no cumple «≤ 1.10×» si se mide así; el costo total variante/techo (con las otras funciones de la vista) fue 1.1-1.5 en no digitales y 2-3 en digitales.

## Veredicto: DEFECTO CON ARREGLO
Por defecto sí, con el arreglo. Compuerta: digital verdadero detectado (PDF 97 %); escaneos declarados digitales con vista de techo mejor: 0 en el banco de 99 escaneos y viñetas tras el arreglo, 1 leve residual de recibo con marco; OCR idéntico; suite verde. Residuales: R2 (mixtas) y el rectángulo gris.

Reproducir: manifiestos y arnés intercalado (`techo`/`variante`) no versionados (rutas locales).
