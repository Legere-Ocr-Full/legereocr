# RAM de la escalada de `maximo`: detección por franjas - 21-oct-2026

**Alcance: E0, H1, H2 (descartada por E0), H3 (descartada por E0); H4 no hizo falta. Veredicto: ADOPTAR por defecto en `maximo` (franjas de 640 px, solape 192).**
ORT 1.31, `LEGERE_NIVEL2_TIEMPO_MAX_S=0`, todo bajo `con_tope.py --gb 8`. Pico = «pico del trabajo» de `con_tope` (memoria comprometida). Tiempos «con carga»: solo cocientes.

## E0 - de dónde salía el +1 GB (`escram_e0.py`, un proceso por medida, bloque real de página a resolución nativa, `det_server`, arena OFF)
| Paso | Working set (MB) | Pico WS (MB) |
|---|---|---|
| tras importar | 36 | 36 |
| sesión de `det_server` creada, sin inferir | 165 | 326 (carga del ONNX) |
| infer lado 640 / 960 / 1280 | 164 / 166 / 168 | 399 / 693 / 1106 (2.ª pasada) |
| infer lado 1600 | 170 | 1635 |
| infer lado 2048 / 2560 | 176 / 182 | 2575 / 3932 |

- **La sesión pesa ~130 MB residentes** (no 0.7 GB): H2 (prepacking, descargar la sesión) no tiene de dónde ganar; tras inferir el WS vuelve a ~170 MB.
- **Todo el resto son activaciones de la inferencia: ~0.5 KB por píxel** de entrada (lineal; lado 1600 = +1.3 GB sobre la sesión). La 2.ª pasada sube el pico ~11 % más (fragmentación del malloc, arena OFF).
- **Python (H3): `tracemalloc` pico 66 MB** a lado 1600 (copias de región, tensor f32, mapa): despreciable. Descartada.
- Una región típica (A4 a 300 DPI, lado de detección ~1817 px) cuesta pues ~1.5-1.8 GB de activaciones: es el +1 GB.

## H1 - franjas del mismo tamaño (implementado en `Detector._detectar_bandas`)
La región se reduce UNA vez al lado de siempre (misma resolución que la pasada entera) y se detecta en franjas de ancho completo y `banda` px de alto, con solape; cada franja se queda con las cajas cuyo CENTRO cae en su zona propia (sin cortes de línea en las costuras).
Error evitado: el primer intento aplicaba `fusionar_cajas` (dedupe IoU/contención) a la unión y borraba las cajas solapadas legítimas que la pasada entera conserva (esa es justamente la señal de la escalada): GT salía peor que sin escalar. Sin dedupe, las cajas de franjas coinciden con las de la región entera (128 de 131 en la página de prueba).

20 páginas que disparan de GT 172 (suma de distancias, menor es mejor; sin escalar 6845, defecto actual 5622), pico de esas 20 (sin escalar 1.80 GB, defecto 2.95):
| Config (alto/solape) | Distancia | Pico GB | Añadido | Reducción |
|---|---|---|---|---|
| región entera (actual) | 5622 | 2.95 | +1.15 | - |
| 960 / 192 | 5690 | 2.35 | +0.55 | -52 % |
| 768 / 192 | 5659 | 2.25 | +0.45 | -61 % |
| **640 / 192** | **5264** | 2.19 | **+0.39** | **-66 %** |
| 640 / 256 | 5810 | 2.20 | +0.40 | -65 % |
| 640 / 320 | 5792 | 2.20 | +0.40 | -65 % |
| 480 / 192 | 5671 | 2.12 | +0.32 | -72 % |

Las diferencias de distancia entre configuraciones (±200 de 35 000 caracteres) son ruido del reparto de cajas en 5 páginas (gt_009, gt_025, gt_029...), no tendencia; se elige 640/192 por el menor pico con ΔCER igual o mejor.

## Resultado completo con el defecto nuevo (`maximo`, sin variables)
| Banco | Antes (región entera) | Franjas 640/192 | Nota |
|---|---|---|---|
| GT 172 CER (pareado, IC95 bootstrap 2000) | sin 0.0487 -> 0.0444 (Δ -0.0043 [-0.0092, -0.0006]) | **0.0431: Δ vs sin -0.0056 [-0.0110, -0.0011]**, significativo; 13 ganan, 9 mejoran, 3 empeoran | contra el defecto actual: Δ -0.0013 [-0.0047, +0.0008] ns (dentro del IC actual) |
| Pico GT 172 completo | sin 2.02 GB | 2.47 GB (**+0.45**) | antes 3.22 GB (+1.15, medido el 21-oct): -61 % |
| Tiempo `cand/sin` GT (con carga) | 1.0x referencia | 0.93x | detección de franjas no es más lenta; 20 págs intercaladas: det 43-46 s vs 36-48 s |
| XFUND (1 doc dispara) | - | texto idéntico | |
| Banco (1 pág dispara) | 1592 | 1592 | |
| 13 casos `maximo` | 10/13 | 10/13 (mismos fallos c04b/d/e) | |
| cell-F1 | - | no dispara en sus 3 casos: sin efecto | |

Criterio: pico añadido -61/-66 % (>= 40 %), ganancia GT dentro del IC (incluso mayor), tiempo <= 1.03x (0.93x con carga; la cifra quieta la toma el equipo), sin pérdida en bancos. **Adoptado.** `LEGERE_ESCALAR_BANDA=0` vuelve a la región entera.

## Cambios
`legereocr/motores/deteccion.py` (`Detector(banda_alto, banda_solape)`), `legereocr/api.py` (`_escalada_banda`), `legereocr/perfiles.py` (`escalar_banda`, `maximo=640`), `docs/CONFIGURACION.md` (`LEGERE_ESCALAR_BANDA`, `_SOLAPE`), pruebas nuevas en `tests/test_escalada.py`. Ninguna prueba borrada.

## Reproducir
`escram_e0.py IMG LADO [--tracemalloc]` (E0); `LEGERE_MODELOS=<modelos> LEGERE_NIVEL2_TIEMPO_MAX_S=0 LEGERE_ESCALAR_BANDA=640|0 con_tope.py --gb 8 -- python benchmark/fase0/maxesc_medir.py LISTA.json SALIDA.json def`; análisis `maxesc_analizar.py SIN.json CAND.json`.
