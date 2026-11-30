# Llamadas al det por página (31-oct-2026 + 3-nov)

Instrumentación: envoltorio de `Detector.detectar` (sitio de llamada, forma, límite, segundos, sha de la entrada y de las
cajas). Perfil `equilibrado`, sin variables `LEGERE_*`, bajo `con_tope.py --gb 8`. Servidor con carga ~75 %: los
segundos son indicativos, los conteos no.

## Resultado de la medición (camino por defecto)

| Sitio | Banco fase0 (172 pág): llamadas / s / % del det | Corpus real (33 docs, 65 pág, 43 con OCR): llamadas / s / % |
|---|---|---|
| `_ocr_nucleo` (det del cuerpo, `api.py:2923`) | 172 / 55.8 / 83.7 | 43 / 21.0 / 79.2 |
| Compuerta de tickets (`_recibo_directo`, `api.py:1839`, 800 px) | 163 / 9.3 / 14.0 | 35 / 3.5 / 13.3 |
| Giro (`api.py:2494`, reducido) | 18 / 1.1 / 1.6 | 19 / 1.0 / 3.9 |
| Alterna (`dc`, `api.py:2612`) | 1 / 0.5 / 0.7 | 1 / 1.0 / 3.6 |
| Total | 354 / 66.7 (18.3 % del tiempo) | 98 / 26.6 |
| Repeticiones exactas (misma entrada y límite en el documento) | **0** | **2 (0.2 s)** |

Conclusión: el 2.06 llamadas por página del banco son el cuerpo (1) más la compuerta de tickets (0.95, a 800 px, ~0.057 s
frente a 0.32 s del cuerpo). En el camino por defecto no hay trabajo repetido que quitar sin cambiar un bit.
No quedan restos de jueces: `pre/*` (jueces, `foto.py`, deconvolución, rescate) no se ejecuta en estos bancos.

## Dónde SÍ había repetición exacta: jueces de `color_legible` (H1, confirmada)

Con páginas sintéticas papel/tinta isoluminantes (naranja/verde, 4 páginas) el modo por defecto (`LEGERE_COLOR_LEGIBLE=1`)
hace 8 detecciones por página; en `recetas._juez_candidatas` la cruda y HOY se detectan otra vez a `JUEZ_LADO` tras haberlo
hecho para la proyección de croma (`recetas.py:872` y `:453`): 8 de 20 llamadas del juez son idénticas bit a bit.

Cambio: memoria exacta en `Detector.detectar` (`motores/deteccion.py`): clave = (forma, dtype, límite, sha256 de los bytes),
6 entradas por detector, solo llamadas con límite <= 1024 (jueces y compuertas; la del cuerpo no se repite y su hash no
compensaría), cajas copiadas al entrar y al salir. `LEGERE_DET_MEMO=0` la apaga. Cuesta ~5 ms por entrada de página
completa y ~1 ms en reducidas.

| Medida | Sin memoria | Con memoria |
|---|---|---|
| Tiempo de det de los jueces (8 pág sintéticas) | 1.13 s | 0.64 s (8 aciertos) |
| Det total, 4 pág color, 3 rondas intercaladas | 1.6 / 1.6 / 1.5 s | 1.5 / 1.4 / 1.4 s |
| Tiempo de pared (mismas rondas) | 9.7 / 10.3 / 9.1 s | 10.9 / 10.3 / 9.6 s (dentro del ruido) |

Ganancia: ~0.04-0.06 s/pág, SOLO en páginas con `color_legible`; 0 en el resto. Es exacta.

## Compuerta (exactitud)

Texto y cajas (hash de texto + caja redondeada a 0.01 px de cada línea) idénticos antes/después en las 172 páginas del banco
(8064 líneas), en los 33 documentos reales (4687 líneas; 2 PDF cifrados dan el mismo error) y en las 8 sintéticas.
Suite rápida `-m "not slow"`: 5103 passed, 24 skipped. Tests nuevos: `tests/test_det_memo_exacto.py` (5).

## No hecho, con la razón

- H2 (alternas con lectura parcial): en 172 + 65 páginas hubo UNA alterna; sin base para medir parecido de recortes.
- H3 (lotear cruda y candidata): las dos entran al mismo lado (800) pero la memoria ya elimina las repetidas; lo no repetido
  son imágenes distintas de tamaño distinto en el camino por defecto. Sin sitio con pares del mismo tamaño en el camino caliente.
- H4 (giro con las cajas del cuerpo): giro corre en 18 de 172 páginas del banco (1.1 s en total): techo de ganancia 0.3 %.
- La compuerta de tickets es el único trabajo extra por página (~0.057 s, 2.6 % del tiempo del banco, 4 % del real). Quitarla
  exige una compuerta inexacta (p. ej. 640 px) que debe pasar `benchmark/recibos`; queda como siguiente paso medido.
- No se cubrieron `foto.py:306`, `juez_ocr`, `deconvolucion`, `rescate`, `sellos`: no se disparan en ningún banco disponible
  aquí (el banco de fotos de `benchmark/fotos` depende de conjuntos externos ausentes).
