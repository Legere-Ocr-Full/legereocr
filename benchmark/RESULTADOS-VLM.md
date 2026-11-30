# Consenso rec + VLM (opt-in): medición, oct 2026

Módulo `legereocr/consenso/vlm.py`, servicio `servicios/vlm/` (PaddleOCR-VL-1.6 GGUF, Apache-2.0, llama.cpp en Docker/WSL,
127.0.0.1:8460, 8 hilos, CPU compartida con otras cargas). Perfil `maximo`, `LEGERE_ARENA=0`. Script: `benchmark/vlm/medir.py` (no publicado).
Los resultados crudos (texto de casos reales) quedan en `benchmark/validacion/vlm/` (no publicado; gitignorado).

## Qué hace (iteración 2, oct 2026)

Para cada renglón del OCR con campos críticos (fecha, monto/cifra, código; patrones agnósticos) recorta el renglón y se lo
manda al VLM con el prompt `OCR:`. Compara los campos críticos de ambas lecturas.
* **Discrepancia = información, no pérdida:** el renglón NO pasa a dudoso ni cambia de sitio; la lectura alternativa queda en
  `diagnostico["consenso_vlm"]["discrepancias"]` (índice, orden, caja, lectura del rec y del VLM, campos de cada uno), que viaja en
  el JSON. Antes la línea salía del texto plano y el CER subía en 3 de 5 páginas limpias; ahora el CER es idéntico por construcción.
* **Comparación tolerante:** cada campo crítico de un lado debe estar, en forma canónica (alfanumérico, mayúsculas), dentro del texto
  completo del otro. No cuentan mayúsculas, puntuación, separadores de miles, espacios, orden ni cifras partidas/unidas por el recorte.
* **Reemplazo** del texto: solo si la lectura del rec viola la restricción de forma (fecha imposible o con letras, monto con grupos
  mal formados) y la del VLM la cumple.
* **Presupuesto por página:** `LEGERE_VLM_MAX` / `max_recortes=` (8). Orden: valor de un campo de la capa relacional, monto, fecha,
  cifra/código; sube un id largo con dígitos y letras O/I/l/S/B (donde más confunde el rec) y la forma inválida.
* Cableado: `Legere(vlm=URL)` o `LEGERE_VLM` (llamada en `_pagina_ocr` tras construir la `Pagina`), CLI `--vlm URL`. Sin URL: cero
  cambios y cero red. Servicio caído/timeout: aviso y sin consenso. Recorte máx. 1.5 MPx, PNG 4 MB, respuesta 256 KB, solo localhost.

## 13 casos reales (maximo), tras los cambios

Idéntico a antes: **9/13 → 10/13**. c01c corregido por reemplazo (fecha con letra → fecha válida del VLM); c01b sigue como
discrepancia visible (el VLM leyó otro año; el texto del rec, que era el bueno, no se toca); c01a y c02a, acuerdo. Los otros 9 casos no
tienen campos críticos por patrón. Sobre 4 consultados el efecto es +1 caso; no es estadística.

## Falsas alarmas en 15 páginas GT limpias (gt_001..gt_015, maximo)

110 recortes consultados (hasta 10 por página, para poder simular el presupuesto offline con las respuestas crudas, sin repagar el VLM).
Con la comparación anterior (huella por token) daban alarma 6 de 110 (5.5 %); clasificación:

| Causa | Casos | Tratamiento |
|---|---|---|
| Segmentación del recorte: el rec parte o une tokens (códigos con guiones partidos por espacios, una palabra pegada a un número, un identificador largo con espacios intercalados) | 4 | normalizado (campo dentro del texto del otro lado) |
| Cifra sola pegada a una letra (`0Recomendación` vs `0 Recomendación`) | 1 | normalizado |
| Id largo de URL con O por 0 (el GT lleva 0): error REAL del rec | 1 | se conserva como discrepancia |
| Espacios/miles/puntuación/mayúsculas | 0 en estas páginas (cubiertos por tests sintéticos) | normalizado |

Resultado: 6 → 1 alarma, y la que queda es el error real. Con el presupuesto de 8 (simulado sobre las respuestas crudas): 98 recortes,
1 discrepancia (el id con O/0, que la prioridad por letras confundibles mantiene dentro de los 8), 0 reemplazos, 0 cambios de texto.

## Costo

34.9 s por recorte y **228 s por página** (media de 6.5 recortes/página con el presupuesto de 8; antes 293 s con hasta 40) medidos con
la CPU compartida con otras cargas y el OCR corriendo en paralelo; sin contención se vieron 15-25 s por recorte (casos). El tiempo es de
generación (≈1 s por token en esta máquina, ~17-31 tokens por renglón) más ~10 s de prefill del recorte: el presupuesto es la palanca;
bajar más exige un servidor con más CPU o GPU.

## Conclusión

Sirve como segunda opinión explícita y barata en pérdida (ya no quita texto) sobre fechas/montos/códigos; sigue sin ser un default:
~4 min por página densa. Valor medido: +1/13 (c01c) y el error 0/O de un id; sobre texto limpio ya no hay ruido (1 alarma en 98, real).

## Cableado

Hecho en `api.py` (`vlm=`, `self._vlm`, llamada en `_pagina_ocr`) y `cli.py` (`--vlm`). Servicio: ver `servicios/vlm/LEEME.md`. Datos crudos: `benchmark/validacion/vlm/` (gitignorado, no publicado;
`benchmark/vlm/recolectar.py` los genera, `benchmark/vlm/medir.py` (no publicado) mide casos y páginas).
