# Superresolución por línea, re-detección adaptativa y det_dpi_min 200 (oct-2026)

**Decisión: no se adopta nada por defecto y no se deja código en `legereocr/`.** Tres hipótesis medidas, ninguna cumple
«mejora significativa que paga su costo». Arnés reproducible en esta carpeta (`medir_sr.py`, `puntuar_sr.py`,
`sr_linea.py`, `redeteccion.py`). Perfil `equilibrado` (det_v6_tiny), nivel 2 del producto, pre activo, ORT; todo bajo
`con_tope.py --gb 8` (pico 1.4-1.9 GB por proceso).

## Bancos
GT 172 (43 bases x limpia/leve/media/fuerte); «bajares» = limpia y fuerte a 100 y 120 dpi (172 imágenes, INTER_AREA);
banco de fotometría (`fotometria/banco.py`, 12 páginas x c225 y x5/x6 tinta tenue, ll18/ll30 poca luz; 60 imágenes);
XFUND val (250 documentos, 5 idiomas). IC95: bootstrap por base, 2000 remuestreos, semilla 42.

## 1. Superresolución por línea (solo dudosas)
Se sustituye el Lanczos x2 del re-OCR de dudosas (`_reocr_dudosas`) por: Lanczos + unsharp (sigma 1, 0.6) y Real-ESRGAN
x2plus ONNX. Modelos en `<descargas>\`:
`sr_realesrgan/real_esrgan_x2.onnx` sha256 `7115ba92e8a1bfa63d68558ef006ef3d91273a068d321b1439f8bb1c9179002c` (BSD-3, repo
SceneWorks/real-esrgan-onnx, pesos de xinntao); `sr_swin2sr/model.onnx` sha256
`6dde3fe2440543ccae7c40d175609f83c18aeaa3d8456745c4329ef97ae744bd` (Xenova/swin2SR-classical-sr-x2-64, base Apache-2.0).

| banco (n) | Lanczos (actual) | + unsharp | Real-ESRGAN x2 |
|---|---|---|---|
| GT 172 CER | 0.0477 | 0.0477 (d 0.0000) | 0.0477 (d 0.0000 [-0.0000,+0.0000]) |
| bajares 172 CER | 0.0820 | 0.0820 | 0.0820 (d 0.0000) |
| banco tenue/ll18 60 CER | 0.0200 | 0.0200 | 0.0200 |
| ll18 (12) CER | 0.0749 | 0.0749 | 0.0749 |

**Dígitos (riesgo principal).** Sobre las 404 imágenes: dígitos del GT leídos como OTRO dígito: iguales en las tres variantes
(GT 172: 14/14/13; bajares: 48/48/48; banco: 18/18/18); dígitos inventados y perdidos, idénticos. Números completos
correctos y falsos, idénticos salvo 1 (GT 172: 3415 → 3414 con ESRGAN). Es decir, no inventa dígitos... porque casi no
cambia nada: el re-OCR solo intenta 159 líneas en las 404 imágenes (0.4 por página), la relectura mejora 19-20, y la
sustitución de ampliador no cambia el desenlace de ninguna con efecto en el CER. En el banco de poca luz el re-OCR se
intentó 1 vez en 60 páginas: el error de ll18 no son dudosas releíbles (líneas no detectadas o ruido), no hay población
donde la SR actúe.
**Costo:** 159 líneas = 3559 s de SR con la máquina cargada (≈22 s/línea; 1.6 s/línea de 40x1000 px en reposo);
s/imagen en bajares fuerte 12 → 41 s. Swin2SR: 12 s por línea en reposo (64 s la primera): no se corrió el banco; se descarta
por costo con el mismo argumento de población vacía.
Veredicto: **descartada** (efecto 0.0000, costo x2-3). No queda código.

## 2. Re-detección adaptativa
Indicador «tinta huérfana» (tinta fuera de cajas) no discrimina: mediana 0.89-0.90 en c225, ll18 y ll30 (CER 0.017, 0.076,
0.006) y 0.00-0.66 en el GT sano; no es una señal usable. Antes de afinarlo se midió la COTA SUPERIOR: re-detectar SIEMPRE
(`redet=...!`, sin gatillo) con `det_v6_medium` al mismo lado:

| banco | base | siempre medium | delta [IC95] | tiempo |
|---|---|---|---|---|
| ll18 (12) | 0.0749 | 0.0707 | -0.0042 [-0.0129,+0.0034] | 6.4 → 15.7 s |
| c225 (12) | 0.0161 | 0.0172 | +0.0011 [-0.0005,+0.0029] | 4.9 → 12.2 s |
| ll30 (12) | 0.0056 | 0.0053 | -0.0003 [-0.0018,+0.0010] | 6.2 → 12.2 s |
| GT fuerte (43) | 0.1112 | 0.1205 | +0.0092 [-0.0199,+0.0364] | 10.7 → 24.9 s |
| GT media (43) | 0.0264 | 0.0319 | +0.0056 [-0.0017,+0.0186] | 8.9 → 22.9 s |

Ni la cota superior mejora de forma significativa, y empeora el GT. Con el default actual la tinta tenue ya sale bien
(c225 0.016, x5/x6 0.001-0.002, tras `niveles_por_zona`), así que no hay holgura. La prueba a lado 2560 se interrumpió
(9 de 36 imágenes, ll18 -0.0071, sin significancia por n); no cambia la conclusión. **Descartada**, sin código.

## 3. `det_dpi_min` 150 → 200 (`LEGERE_DET_DPI=200`, ya existe como override)
| | 150 (actual) | 200 | delta [IC95] |
|---|---|---|---|
| GT 172 CER | 0.0477 | 0.0502 | +0.0025 [-0.0034,+0.0113] (n.s.; peor en limpia/leve/media) |
| XFUND F1 laxo | 0.9182 | 0.9217 | +0.0035 [+0.0007,+0.0064] S |
| XFUND CER libre | 0.0703 | 0.0666 | -0.0037 [-0.0060,-0.0015] S |

Dígitos GT 172: «pierde» 462 → 551 y «inventa» 247 → 361 (más ruido en páginas limpias). Costo: el detector procesa
1.78x píxeles en A4 a 300 dpi (2338 vs 1754 px de lado); s/pág medidos con la máquina compartida (CPU 59 % de otros
procesos): 2.7-3.2 s (150) frente a 2.2-4.1 s (200), sin resolución útil; XFUND 12.6 vs 4.1 s/doc es ruido de carga (la base
corrió con más contención). RAM pico 1.44-1.47 GB en ambos. La compuerta exige GT y XFUND: el GT empeora (no significativo) y
el beneficio de XFUND, aunque significativo, es de 0.004. **No se adopta**; sigue disponible con `LEGERE_DET_DPI=200` para
formularios escaneados tipo XFUND.

## Limitaciones
Tiempos con la máquina compartida: solo el orden de magnitud es fiable. La compuerta oficial (`correr_legere.py` +
`orden_cer_e2e.py`) no se corrió porque ninguna candidata llegó a la fase de adopción; las cifras GT salen de `medir_sr.py`
con el mismo perfil y la misma normalización (`benchmark/fase0/metricas.py`). Sin 13 casos ni corpus real.
