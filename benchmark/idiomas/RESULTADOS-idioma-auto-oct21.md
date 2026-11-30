# Idioma automático por página (escritura CJK) - 21-oct-2026

Alcance: E0, implementación, criterio de defecto, extra de orientación. Sin cubrir: páginas MIXTAS latín+chino
(abajo), escritura vertical, y la cifra de tiempo con la máquina quieta.
**Veredicto: por defecto (`LEGERE_IDIOMA_AUTO=1`; `0` lo apaga).** Latino bit a bit, costo dentro del ruido, CJK y Omni chino suben.

## 1. Diseño

Tras la PRIMERA pasada latina (sin re-inferir): compuerta sobre las líneas ya leídas; si dispara, el rec CJK (`rec_zh_server`) lee las 8
cajas más anchas y, si su puntaje (suma de confianza x largo) supera 1.5x el latino (y >= 20), la página entera se re-procesa como `zh`
con una instancia hija `Legere(idioma="zh")` (mismo perfil y overrides; sin LM, hotwords ni dominio; banderas `cjk` del diagnóstico y de
`partir_en_reglas`). Un fallo o la falta del modelo (sin red) deja el latino con un aviso. No aplica con `idioma=` ni `rec_modelo=`.
Campo nuevo opcional `Pagina.idioma_detectado` y `diagnostico['idioma_auto']`. Código: `legereocr/idioma_auto.py`, `Legere._idioma_auto`.

## 2. E0: separación de los rasgos (cachea la primera pasada; `idioma_e0.py`, `idioma_e0_analizar.py`)

Positivos 93 (banco `cjk_banco` zh/zh-tw/ja 18, XFUND zh/ja 50 de 100, Omni chino 25 de 91), mixtos 25 (Omni `en_ch_mixed`, solo informados),
negativos 109 (GT 172: 26, XFUND latino 25, Omni latino 25, 13 casos: 13, corpus real: 20 páginas). Omni: el idioma sale de la verdad
(fracción CJK del texto; la muestra «inglés» de la comparativa trae páginas chinas mal etiquetadas) y se bajaron 143 páginas chinas/mixtas
más (públicas, investigación) a la carpeta local de datos.

| Rasgo | AUC | mediana pos / neg | 0 negativos disparados |
|---|---|---|---|
| G1 confianza media (por largo / simple) | 0.980 / 0.990 | 0.68 / 0.99 | recoge 6 / 24 de 93 |
| G2 fracción de líneas con conf < 0.5 | 0.964 | 0.43 / 0.00 | 0 |
| **G3 caracteres por proporción de caja** | **0.999** | **0.35 / 2.55** | umbral 0.796: recoge 89 de 93 |
| G4 cruces de trazo / tinta por línea | 0.78 / 0.38 | 6.7 vs 5.7 | 0 (no sirve) |
| Verificador V (puntaje CJK / latino, 8 cajas) | 0.999 | 8.0 / 0.89 | umbral 1.065: 92 de 93 |

Elegido: **G3 < 1.2** (disparan 2 de 109 negativos, ambos de UNA línea; el siguiente negativo está en 1.51; recoge 89 de 93) y verificación
**M = 1.5** (máximo de un negativo: 1.07) con piso 20. Con ese par: 0 victorias en los 109 negativos. Las 4 positivas que escapan a G3 son
formularios XFUND zh llenos de dígitos y latín (el rec latino ya los lee bien: V ~ 1) y un informe financiero con tablas.

## 3. Positivos (CER y «bolsa» = 1 - solapamiento de caracteres, orden aparte; menor es mejor)

Latino = primera pasada con el rec latino (E0, nivel 2 apagado). `auto` = el nuevo defecto. Paddle = PP-OCRv6 por defecto (ONNX, venv propio), mismas
páginas. IC95 por bootstrap pareado de páginas.

| Grupo (n) | CER latino | CER auto | Bolsa latino | Bolsa auto | Bolsa Paddle | detectadas |
|---|---|---|---|---|---|---|
| banco zh (6) | 0.999 | **0.001** | 0.999 | 0.001 | (0.0021*) | 6 |
| banco zh-tw (6) | 0.999 | **0.007** | 0.999 | 0.007 | (0.0079*) | 6 |
| banco ja (6) | 0.975 | **0.000** | 0.975 | 0.000 | (0.0023*) | 6 |
| XFUND zh (25) | 0.766 | **0.424** | 0.700 | 0.070 | 0.036 | 22 |
| XFUND ja (25) | 0.850 | **0.333** | 0.803 | 0.065 | 0.048 | 25 |
| Omni chino (25) | 0.980 | **0.754** | 0.881 | 0.062 | 0.031 | 24 |
| Omni mixto (25) | 0.925 | 0.838 | 0.475 | 0.345 | 0.179 | 8 |

(*) CER del banco de páginas de `RESULTADOS-cjk-oct20.md`, no recalculado aquí.
Diferencias pareadas auto - latino (bolsa): Omni chino -0.819 [-0.877, -0.734]; XFUND ja -0.737 [-0.766, -0.708]; XFUND zh -0.630
[-0.716, -0.529]; Omni mixto -0.130 [-0.217, -0.054]. Peor que el latino: 0 páginas en bolsa (2 en CER ordenado de XFUND zh). El CER ordenado de
Omni es alto por el orden de lectura de páginas de varias columnas, no por el rec (la bolsa baja a 0.06): vale solo la comparación pareada.
Vs Paddle: CER ordenado Omni chino -0.273 [-0.404, -0.142] (mejor), XFUND a la par (-0.007, n.s.); en bolsa Legere queda a +0.02 a +0.03
(significativo en XFUND; Paddle usa un detector más grande). **Techo:** la página re-leída es exactamente la de `idioma="zh"` (misma
hija), así que en las páginas detectadas auto = techo. En las 22 positivas/mixtas NO detectadas, `idioma="zh"` explícito daría bolsa
0.00-0.41 (mediana ~0.04) frente a 0.11-0.70 de auto: queda ganancia en esas (mixtas).

## 4. Criterio de defecto

- **Latino bit a bit.** 702 páginas latinas con el código nuevo encendido: GT 172 (172), XFUND latino (250), Omni inglés (185), 13 casos (13),
  corpus real (82 páginas de PDF/imagen, solo conteos). 2 disparos de la compuerta (páginas de una línea), 0 victorias de la verificación,
  0 cambios. En una corrida pareada intercalada (latino y auto en el mismo proceso, 67 páginas de esos grupos) el hash del texto es
  idéntico en las 67. Por construcción: la verificación solo lee; sin victoria la página sale de la primera pasada intacta.
- **Costo en latino: 0.987x** (suma de ms, pareado intercalado, 67 páginas, MEDIDO CON CARGA; mediana 0.983x): dentro del ruido, <= 1.01x. La
  compuerta cuesta una suma sobre líneas ya leídas.
- **CJK y Omni chino suben** (arriba). Una página china paga la primera pasada latina + la hija completa (~2x una página latina).
- Pruebas: `tests/test_idioma_auto.py` (11); `pytest -q -m "not slow"`: 2501 passed, 21 skipped. Ninguna prueba existente borrada.

## 5. Extra: orientación

En 39 páginas positivas (XFUND zh/ja 16, Omni chino 15, mixtas 8) la primera pasada latina y la hija dejan el ángulo en 0 en todas: **0 fallos
de orientación** en este banco (las pérdidas de `orient2` en CJK eran de otra página). Las páginas que ninguna lectura arregla: 2 con
escritura VERTICAL (cajas altas), que el pipeline no soporta con ningún rec.

## 6. Refutado / residual

- Compuerta por baja confianza (G1, G2) o por rasgos de trazo (G4): peor que G3 (arriba).
- **Páginas mixtas latín+chino**: G3 no las ve (el latín domina). Variante probada offline (`idioma_e0.py` con las líneas de menor confianza):
  compuerta «>= K líneas anchas de conf < 0.5» y verificación sobre ellas. En 116 negativos y 21 mixtas, K=2 dispara 7 negativos y 7 mixtas, y
  con M=1.5 UN negativo gana (el rec CJK alucina ideogramas en una línea latina mala); con M=2 no gana ninguno pero tampoco recoge las mixtas
  (5 de 21). No se adopta: sin margen seguro. Para corpus mixtos, `idioma="zh"`.
- Pendiente: escritura vertical; el rec CJK sobre páginas mixtas necesita un criterio por línea, no por página.

## 8. Reproducir

```
LEGERE_MODELOS=<modelos> python benchmark/idiomas/idioma_e0.py LISTA.json e0.jsonl      # primera pasada + lecturas CJK
python benchmark/idiomas/idioma_e0_analizar.py e0.jsonl                                  # AUC, umbrales, verificación
python benchmark/idiomas/idioma_auto_medir.py LISTA.json out.jsonl --modo latino|auto|zh [--pareado] [--grupos g1,g2]
```
`LISTA.json` = `[{grupo, nombre, ruta, gt, pagina}]` (grupos `cjk_banco_*`, `xfund_zh|ja`, `omni_cjk|mixto|latino`, `gt172`, `xfund_latino`,
`casos13`, `real`). Corridas bajo `benchmark/con_tope.py --gb 8`; tiempos con la máquina cargada (sin cifra final con la máquina quieta).
