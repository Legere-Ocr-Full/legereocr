# Selector sin verdad: cerrar la brecha entre el defecto y el oráculo (20-oct-2026)

Cubre: descomposición, señales y selector con validación cruzada, fusión por línea, compuerta con curva
calidad-costo y vigilancia GT 172 / XFUND / 13 casos. Todo el GT sale de re-puntuar las salidas
guardadas (líneas, confianzas, cajas y diagnóstico por config); la única corrida nueva fue XFUND con `--lineas`
(defecto en 150 docs, variante en los 60 de menor confianza). Tiempos: «con carga» (máquina al 96 % de CPU).

## 1. Descomposición del oráculo (GT 172, `descomposicion.py`)
Defecto `equilibrado` 0.0477; oráculo por ítem: 6 configs 0.0418, solo {defecto, max con det_server} 0.0428.
- `eq_v6` es idéntica al defecto (mismos CER por ítem): en realidad hay 5 configs distintas.
- Por estrato: `fuerte` aporta 0.0037 de los 0.0059 de ganancia (63 %); limpia/leve/media 0.0008/0.0009/0.0005.
- Concentración: 4 ítems con ganancia > 0.05 dan 0.0032 (55 % del oráculo); 122 ítems con ganancia <= 0.002 dan 0.0002.
  Los grandes son páginas `fuerte` donde el detector tiny deja de ver bloques: la variante con `det_server` lee ~60 caracteres
  más. Es cobertura, no lectura: el reconocedor es el mismo.
- Ruido de la verdad: pequeño en lo que importa (la ganancia grande es texto no detectado, verificable), pero el oráculo sobre
  ganancias < 0.01 (el 21 %) es selección sobre variación.
- Rasgos del defecto en los ítems donde el oráculo gana > 0.01 (n 18): confianza media 0.924 frente a 0.973, 2.2 dudosas frente a 0.8.

## 2. Señales sin verdad y selector (`senales.py`, `cv_compuerta.py`)
AUC de cada señal del defecto para «la variante gana > 0.01 de CER» (n 12 de 172): confianza media 0.80, fracción de baja
confianza 0.80, calibrada 0.75, dudosas 0.68, p10 0.67, caracteres leídos 0.52. Para «ganancia del oráculo > 0.05» (n 4): 0.86 /
0.87 / 0.83 / 0.80. El acuerdo entre configs (distancia media a las demás) NO sirve (AUC 0.13-0.25, invertido: la config que
discrepa suele ser la que lee más) y el medoide no mejora (0.0475).
Selector de página (elige entre configs ya corridas, sin compuerta):
| regla | CER |
|---|---|
| defecto | 0.0477 |
| mayor confianza media (entre eq y max_ant) | 0.0491 (peor) |
| p10 / dudosas / más líneas / calibrada | 0.0450 / 0.0469 / 0.0469 / 0.0475 |
| **la que lee más texto confiable** | 0.0450 (P2), 0.0462 (3 configs) |
| ridge por config, VC por documento (5 pliegues x 5 semillas) | 0.0470 +- 0.0006 |
La confianza NO elige entre configs (la misma variante lee más texto con confianza media algo menor); lo que funciona es la
cantidad de texto confiable leído, que detecta las regiones perdidas. Con 5 señales y reglas probadas hay riesgo de
selección: por eso se valida aparte (§5).

## 3. Fusión por línea (`fusion.py`, `fusion_medoide.py`) — REFUTADA
Alinear líneas por caja (IoU >= 0.3) entre configs y quedarse con la de más confianza (delta 0 a 0.08, con o sin voto): 0.0477-0.0487,
nunca mejor que el defecto; medoide/ROVER por línea con 3-4 configs: 0.0476-0.0477. Añadir líneas «huérfanas» de la variante:
0.0485-0.0645 sin filtro (duplica texto); con filtro de novedad (`partial_ratio` < 75) y solo en el 10-20 % de menor confianza:
0.0469-0.0471, inferior a elegir la página entera (0.0446). Razón: las configs usan el mismo reconocedor, así que las líneas
que coinciden en caja se leen igual; la diferencia es cobertura y orden de lectura, que la página entera conserva. Difiere del
re-OCR existente (mismo modelo, mismo recorte ampliado, sustituye si gana >= 0.08): aquí la hipótesis era combinar detectores
y no aporta más que el nivel de página.

## 4. La escalada existente y la compuerta (`escalada_vs_seleccion.py`, `curva.py`)
`LEGERE_ESCALAR` (opt-in, ya existía) repite la página con `det_server` si `prop_conf_baja` > 0.07 y REEMPLAZA siempre. Con base
tiny (umbral no medido hasta hoy) en el GT 172: 23 páginas (13 %) pagan; reemplazar siempre da **0.0491 (peor que el defecto
0.0477)**, elegir por «líneas buenas» (criterio del nivel 2) 0.0464, **elegir por texto 0.0446** (IC95 pareado por documento de
la diferencia con el defecto [-0.0067, -0.0001]). Margen del 5 % empeora (0.0461). Compuerta por confianza media con eleccion por texto:
| fracción que paga | CER GT | costo relativo (r 1.41) |
|---|---|---|
| 0 % | 0.0477 | 1.00 |
| 5 % | 0.0448 | 1.07 |
| 10 % | 0.0448 | 1.14 |
| 20 % | 0.0447 | 1.28 |
| 50 % | 0.0443 | 1.71 |
| 100 % (sin compuerta) | 0.0446 | 2.41 |
Techo de compuerta con la verdad: 0.0434 al 10 %. r = 1.41 es el cociente medido (con carga) tiempo variante / tiempo defecto en los
mismos 60 docs de XFUND. VC (puntaje, fracción, margen ajustados en entrenamiento): 0.0445 +- 0.0004, paga el 18 % de las páginas;
suele escoger la fracción de baja confianza y margen 0.

## 5. Vigilancia sin pérdida
- GT 172: arriba (mejora). Advertencia: el 55 % de la ganancia viene de 4 documentos.
- XFUND 150 docs (`validar_xfund.py`, independiente de donde se eligió la regla): defecto F1 0.9220 / CER 0.0673. Con la compuerta 0.07
  (41 docs, 27 %): reemplazar 0.9229 / 0.0652 (IC95 delta [-0.0048, +0.0001]); **texto 0.9225 / 0.0664** ([-0.0025, +0.0004]); líneas
  buenas 0.9220 / 0.0667. Ninguna pierde; ninguna es significativa. Costo medido 1.41 x sobre esos docs.
- 13 casos (equilibrado, `LEGERE_ESCALAR=1` frente a 0): 10/13 en ambos, mismos ids (c04b, c04d, c04e fallan igual).
- Suite rápida `-m "not slow"`: verde (sin fallos) en el copia de trabajo; `tests/test_escalada.py` 12 pasadas (4 nuevas).

## Veredicto
- Fusión por línea y selector de config por confianza/acuerdo/ridge: **refutados**.
- Escalada con elección por texto: **compuerta opt-in** (`LEGERE_ESCALAR=1`, ahora con `LEGERE_ESCALAR_ELECCION=texto` por defecto; en
  `docs/CONFIGURACION.md`). Domina al reemplazo en GT y no pierde en XFUND ni en los 13 casos, pero la mejora es significativa solo en el GT
  y concentrada en pocas páginas `fuerte`; no justifica el default (+14-19 % de tiempo y 88 MB de modelo). Recomendación: opt-in para documentos
  degradados; reevaluar con un banco de páginas `fuerte` más amplio.
- El oráculo (0.0418) queda a 0.003 del selector; el resto es selección con la verdad.

## Reproducir
`LEGERE_REPO_DATOS=<repo> python benchmark/selector/{descomposicion,senales,fusion,fusion_medoide,curva,cv_compuerta,escalada_vs_seleccion}.py`;
XFUND: `benchmark/publico/correr_legere_trabajo.py ... --lineas` (equilibrado y `--perfil maximo --det-modelo det_server`) y
`python -I benchmark/selector/validar_xfund.py REPO TRABAJO.json EQ.jsonl VAR.jsonl`. Los JSON de salida están en esta carpeta.
