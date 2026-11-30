# Tinta de `comparar` con el escaneo registrado, 21-oct-2026

Alcance: 3 hipótesis medidas en E0 (H2 adoptada; H1 y H1 tras H2 descartadas; H3 no hizo falta); implementada, probada y verificada en desalineado, alineado y sintéticos.
Solo conteos y métricas; las páginas reales (47, corpus real B, solo lectura) viven fuera del repo y sus derivados se borraron.

## Problema
`TintaArchivos` medía la tinta del escaneo en la misma FRACCIÓN de página que la caja del texto nativo. Con el escaneo girado (±1.5°), corrido (±12/±10 px) y a escala 0.98/1.02 (200 dpi), la tinta del renglón vecino entra en la caja y un `quitado` real se toma por «texto que el OCR no leyó».

## E0: razón de tinta (escaneo / nativa) de los `quitado` candidatos, umbral 0.30
Candidatos: 47 páginas, 2 pares por página (con ediciones y sin ellas). «Ediciones ocultas» es MALO (un quitado real escondido); «ajenos ocultos» es BUENO (texto que el OCR no leyó, que la tinta debe esconder).

| condición | método | ediciones ocultas | ajenos ocultos |
|---|---|---|---|
| alineado | actual (sin registro) | 4 / 32 | 112 / 115 |
| alineado | H2 ECC afín global | 4 / 32 | 110 / 115 |
| alineado | H1 plantilla local (±2 %) | 28 / 32 | 113 / 115 |
| alineado | H2 + H1 | 4 / 32 | 110 / 115 |
| desalineado | actual | **11 / 33** | 95 / 115 |
| desalineado | **H2 ECC afín global** | **3 / 33** | 112 / 115 |
| desalineado | H1 plantilla local | 29 / 33 | 114 / 115 |
| desalineado | H2 + H1 | 5 / 33 | 112 / 115 |

- H2 deja el desalineado igual que el alineado (3/33 contra 4/32; ajenos 112/115 contra 95/115 de antes).
- H1 sola falla: la plantilla (caja + contexto de renglones) se parece a cualquier renglón y encaja sobre texto vecino aunque falte la palabra; oculta casi todo. Refinar tras H2 no mejora (5/33).
- H3 (afín por mínimos cuadrados con las palabras que casan) no se probó: H2 ya separa, y exigiría pasar cajas del diff al medidor.
- Las 3 ediciones que quedan ocultas tras H2 son las mismas en alineado: razones 0.94/0.84/0.37 con 1-4 palabras, tinta ajena real en la caja (no es registro).

## Implementación
`legereocr/comparar.py`: `_registrar(nat, escaneo)` = `cv2.findTransformECC` (afín) sobre mapas de tinta a 1/4 de escala y desenfocados (sigma 2), 60 iteraciones; el escaneo se lleva con `warpAffine` al marco nativo. Se descarta (se mide como antes) si no converge, si la tinta es nula, o si la afín no parece un escaneo (desplazamiento > 6 %, escala > 10 %, giro > 0.10). `TintaArchivos.fijar_nativo(lado)` lo llama `_marcar_texto_con_tinta`; el lado nativo no se toca; el registro se guarda por página. Apagable con `LEGERE_COMPARAR_REGISTRO=0` (documentada en `docs/CONFIGURACION.md`). Medidores de tinta ajenos (funciones) no cambian.

## Criterio sobre `comparar` completo (47 páginas reales, 193 ediciones; `real.py run` (no publicado)/`run2`, `banco.py stats`)
Δ contra la base sin tinta ni imágenes; IC95 por bootstrap pareado por página.

| | alineado antes | alineado ahora | desalineado antes | desalineado ahora |
|---|---|---|---|---|
| aciertos/pág, tinta completa | −0.043 [−0.106, 0] | −0.043 [−0.106, 0] | **−0.170 [−0.277, −0.064]** | **−0.021 [−0.064, 0]** |
| falsos/pág, par con ediciones | −1.64 [−3.32, −0.62] | −1.60 [−3.28, −0.60] | −1.36 [−3.04, −0.40] | −1.53 [−3.36, −0.49] |
| falsos/pág, par sin ediciones | −1.57 | −1.57 | −1.49 | −1.68 |

Desalineado: el IC95 de aciertos vuelve a incluir 0 y los falsos conservan 93 % del beneficio del alineado (≥ 80 %). Alineado: sin pérdida (falsos 98 %, aciertos idénticos). Las ediciones perdidas son 22 en todas las condiciones (no dependen de la tinta).

Sintéticos (`banco.py`, semilla NUEVA 71000 vía `BANCO_SEM`; grupos G2 ruido 40 págs, G3 pie 25, G4 desalineación 54): resultados idénticos con y sin registro en los tres (G4: 105 cambio / 105 incierto / 5 perdidas igual que la base; G2 sigue en −0.225 [−0.350, −0.100] por las manchas sobre cifras, límite conocido que el registro no altera).

## Costo
`_registrar` sobre páginas de 918×1188: 38 ms de media por par de páginas (máx. 49 ms), medido CON CARGA (otra corrida pesada en marcha) → ≤ 50 ms. Solo se paga en páginas con candidatos de tinta. La cifra limpia la toma el equipo.

## Veredicto
Adoptar por defecto (afín global, `LEGERE_COMPARAR_REGISTRO=1`): arregla la pérdida de aciertos con escaneo desalineado sin costo en alineado ni en sintéticos. Pruebas nuevas en `tests/test_comparar.py` (5); suite rápida: 2734 passed, 20 skipped.

## Reproducir
`LEGERE_CORPUS_REAL_B=<carpeta real, solo lectura> python benchmark/verificacion/compfp-oct21/real.py gen --datos D --n 47` (no publicado), luego `gen2`; `benchmark/verificacion/tintareg-oct21/candidatos.py` (no publicado) + `razones_reg.py` (no publicado) + `resumen_reg.py` (no publicado; E0); `real.py run|run2` (no publicado) y `banco.py stats` con y sin `LEGERE_COMPARAR_REGISTRO=0`. Con el copia de trabajo, `PYTHONPATH` debe apuntar a él (si no, el script importa el paquete del repo principal).
