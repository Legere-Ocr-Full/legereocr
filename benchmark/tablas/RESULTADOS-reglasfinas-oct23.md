# Tablas escaneadas con reglas finas (oct-23)

No medido: coste en tiempo del modo 4 (segunda pasada de `construir_tablas`, no medido) y un banco
real con celdas verdaderas (no existe).

Variable: `LEGERE_TABLAS_REGLAS_FINAS` (0 apagado = defecto; 1 = F2 original; 2, 3 variantes de medida; 4 = candidato aceptado
solo si ajusta al OCR). Detalle en `docs/CONFIGURACION.md`.

## Premisa corregida
En el HEAD de partida, el caso de referencia (dos tablas escaneadas de reglas grises, verdad 15x4 y 7x4) ya sale por el
defecto como 15x4 y 8x4 (la segunda dudosa), tanto en `extraer_tablas` como en el Word/Excel (nivel 3). El "todas las
filas en una celda" ya no ocurre, asi que H3 no hace falta.

## Descomposicion del error (banco sintetico, 60 paginas, verdad conocida)
El motor de lineas aislado (sin SLANet ni consenso) falla donde hay sombreado: bandas de cabecera oscuras y cebra
(escalones de fondo, no lineas). Sobre reglas finas grises/negras/discontinuas sin sombra ya funciona. Oraculo: el motor
de lineas con modo 3 sin puerta llega a lf1 0.96-0.97.

## Resultados (cell-F1 de extremo a extremo; IC95 bootstrap pareado vs defecto)
| Banco | Politica | f1 e2e | diferencia vs 0 | motor de lineas solo (lf1) |
|---|---|---|---|---|
| Desarrollo (semilla 2310) | 0 | 0.9039 | - | 0.10 |
| Desarrollo | 3 sin puerta | 0.9623 | +0.058 [0.009, 0.119] | 0.96 |
| Desarrollo | 4 (puerta final) | 0.9494 | +0.0455 [0.0077, 0.0935] | 0.636 |
| Reservado (semilla 777) | 0 | 0.9341 | - | 0.07 |
| Reservado | 1 (F2 original) | 0.9123 | -0.022 [-0.054, -0.001] | 0.20 |
| Reservado | 3 sin puerta | 0.9709 | +0.037 [-0.008, 0.095] | 0.97 |
| Reservado | 4 (puerta final) | 0.9319 | -0.0022 [-0.0051, 0.0] | 0.595 |

`benchmark/tablas/medir.py`: sin cambio (el motor no cambia salvo con modo 4; 12 tablas detectadas, 0 dudosas).

## Corpus real y OmniDocBench (solo conteos)
| Politica | Corpus (37 tablas) | Pliegos (258) | Omni prueba100 (19) |
|---|---|---|---|
| 1 (F2) | 8 cambian | 24 cambian (8 nuevas) | 3 cambian (1 nueva) |
| 3 sin puerta | 25 de 33 cambian; dudosas 6 a 25 | 47 de 252 pares | no corrido |
| 4 | 0 cambian | 0 cambian | 0 cambian |

## Veredictos
- H0 (paneles imagen | defecto | politica, en carpeta fuera del repo): los cambios de F2 en tablas reales NO son mejoras
  (parten formularios, inventan rejillas). F2 refutado como defecto.
- H1/H2: el filtro por cajas de palabras del OCR (quitar tinta fina bajo el nucleo de las cajas) y la puerta de consenso por
  ajuste al OCR reproducen la mejora en sombreado sintetico sin tocar lo real. El modo 3 sin puerta rompe fotos reales
  (franjas a lo largo del texto): solo para medir.
- Modo 4: opt-in seguro. 0 cambios en 295 tablas reales y 19 Omni, asi que TEDS/cell-F1 reales son identicos por
  construccion. En el banco sintetico gana en desarrollo y es neutro en el reservado. No se cambia el defecto.
- Correccion de fondo (activa siempre): el orden de palabras dentro de una celda del motor de lineas se ordenaba por
  (y, x) y volteaba renglones cercanos; ahora se agrupa por renglones y se ordena por x.

## Ideas y numeros (incluidas las fallidas)
- F2 original (modo 1): reservado -0.022 [-0.054, -0.001]; en real, cambios malos. Fallo.
- Modo 2 (contraste 14, sin tinta bajo palabras, puente de trazos, bloques solidos): insuficiente solo.
- Modo 3 sin puerta: mejor en sintetico, rompe real. Medida solamente.
- Modo 4 primera version: acepto 3 cambios malos en real (logo perdido, dos tablas fundidas, 17x5 a 19x7). Se anadieron
  cobertura >= 0.9, area <= 1.3x, columnas <= base y guarda de fusiones: 0 cambios malos.
- Tabla nueva en pagina de periodico (Omni): se exige corroboracion de una region de SLANet.

## Reproducir
```
LEGERE_REGLAS_DATOS=DIR python benchmark/tablas/generar_reglas.py --n 60 --semilla 2310
LEGERE_REGLAS_DATOS=DIR python benchmark/tablas/medir_reglas.py --pols 0 3 4 --salida r.json --paneles PAN
LEGERE_REGLAS_CACHE=DIR python benchmark/tablas/reglas_real.py cachear   # no publicado
LEGERE_REGLAS_CACHE=DIR python benchmark/tablas/reglas_real.py comparar --pols B C F --salida s.json --paneles PAN   # no publicado
```
(Corridas pesadas bajo `benchmark/con_tope.py --gb 8`.)
