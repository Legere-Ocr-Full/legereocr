# Segunda verificación: estructura `auto` — 20-oct-2026

Piezas: generador propio, digitales con color, patrón de pérdidas, costo/robustez, reales nuevos.
Verifica `RESULTADOS-escaneo-oct20.md`. Antes = `LEGERE_TABLAS_ESTRUCTURA=slanet` (comprobado igual al defecto de la
versión previa, en una copia de trabajo: 30 de 30 tablas con TEDS idéntico). Después = defecto del perfil `maximo` (sin variable).
`xl` = SLANeXt siempre. Todo pareado, bootstrap IC95 (4000). Scripts en esta carpeta: `generar_v2.py`, `medir_v2.py` (no publicados),
`analiza_v2.py`, `costo_v2.py`, `real_v2.py` (no publicados). Datos y resultados por tabla fuera del repo (`<tmp>\vt_datos`).

Hallazgo de método: el arnés del autor (`variantes_por_tabla.py`) fija la variable de entorno y nunca llama con `perfil=`,
así que el defecto por perfil (`auto`) no estaba ejercitado por él; aquí se pasa `perfil=ocr._perfil` y se mide el defecto real.
Además la etiqueta `verificacion["estructura"]` se pierde cuando el consenso reescribe la tabla (rescate por líneas), por lo
que «dispara» se cuenta por la decisión (`fondo < 254`), no por la etiqueta.

## 1. Generador propio (semillas 40000-40399; 60 tablas por grupo, verdad con rowspan/colspan)

Rulado completo/horizontal/solo cabecera/ninguno, celdas combinadas, fondo gris/amarillento, sello, inclinación, ruido, JPEG.

| grupo | n | dispara | antes | después | después−antes (IC95) | xl−antes (IC95) |
|---|---|---|---|---|---|---|
| esc (escaneo) | 60 | 42 | .757 | .799 | +0.042 (+0.003, +0.086) | +0.040 (0.000, +0.085) |
| foto | 60 | 41 | .386 | .466 | +0.080 (+0.036, +0.125) | +0.088 (+0.042, +0.135) |
| blanco (control) | 60 | 0 | .951 | .951 | 0.000 | −0.043 (−0.076, −0.013) |
| todas (incl. digitales con color) | 240 | 87 | .764 | .795 | +0.031 (+0.016, +0.048) | +0.020 (+0.001, +0.040) |

Replica la tendencia del autor (ganan escaneo y foto; blancas intactas) y confirma que `auto` protege: forzar SLANeXt en
blancas pierde significativamente. Por rulado, en esc+foto: ninguno +0.044 (+0.018, +0.074), horizontal +0.040, solo cabecera +0.062
(ns), completo +0.006 (ns). Hay pérdidas individuales: 11 de 120 tablas esc/foto caen más de 0.03 (hasta −0.34), todas
idénticas a `xl` (es el motor, no el selector); sin patrón de rulado claro (6 de 11 son «solo cabecera»). 27 de las 74 tablas
esc/foto con fondo < 254 dan el mismo resultado con cualquier modo porque el consenso con líneas las reescribe.

Banco público, tablas DISTINTAS de las del autor (prueba, posiciones 60-119 de cada banco):

| banco | n | antes | después | después−antes (IC95) |
|---|---|---|---|---|
| PubTabNet escaneo simulado | 60 | .593 | .691 | +0.098 (+0.053, +0.144) |
| TabRecSet (fotos) | 60 | .570 | .566 | −0.005 (−0.042, +0.031) |
| PubTabNet limpio | 60 | .926 | .926 | 0.000 (nunca dispara) |
| FinTabNet | 60 | .826 | .826 | 0.000 (nunca dispara) |

El 0.540 -> 0.678 del autor se replica en dirección y magnitud (aquí 0.593 -> 0.691).

## 2. Tablas nacidas digitales con color (¿las manda a SLANeXt sin necesidad?)

Sin degradar, PNG limpio. Grupo `dig` (60): cabecera sombreada, cebra (una fila sí, otra no), pastel total, cabecera corporativa
oscura con cebra clara. Grupo `dig2` (45, semillas 40400+): TODAS las filas sombreadas (cebra de dos tonos, cabecera oscura sobre
fondo gris, gris total).

| subgrupo | n | dispara | antes | después | después−antes (IC95) | s/tabla antes/después |
|---|---|---|---|---|---|---|
| cabecera sombreada | 24 | 0 | .968 | .968 | 0 | .16/.18 |
| cebra (filas blancas alternas) | 16 | 0 | .950 | .950 | 0 | .17/.20 |
| corporativa oscura + cebra clara | 9 | 0 | .933 | .933 | 0 (xl: −0.093, sig.) | .14/.17 |
| pastel total | 11 | 4 | .989 | .996 | +0.007 (0.000, +0.018) | .13/1.34 |
| dig2 cebra de dos tonos | 10 | 10 | .984 | .969 | −0.016 (−0.080, +0.025) | .22/1.56 |
| dig2 cabecera oscura | 18 | 14 | .896 | .893 | −0.004 (−0.046, +0.038) | .32/1.63 |
| dig2 gris total | 17 | 17 | .934 | .962 | +0.029 (+0.004, +0.065) | .25/1.76 |
| dig2 total | 45 | 41 | .930 | .936 | +0.006 (−0.019, +0.030) | .27/1.66 |

Veredicto: el temor se cumple solo cuando el sombreado cubre casi todo el recorte (41 de 45 en `dig2`, 4 de 60 en `dig`):
entonces SÍ van a SLANeXt sin necesidad, pero NO empeora de forma significativa (+0.006, IC incluye 0); solo cuesta, unas
6 veces más tiempo por tabla (1.66 s contra 0.27 s). El caso común (cabecera sombreada, cebra con filas blancas) no dispara. El
umbral 254 sobre «mediana del p90 por bloque» detecta papel, no tinta de fondo de plantilla: un fondo de plantilla gris/pastel
total es indistinguible de un escaneo para esa señal.

## 3. Tablas perdidas por TabRecSet/PubTabNet: ¿patrón?

Solo se pudo analizar la segunda tanda (no están los archivos por tabla del autor). En TabRecSet (60 nuevas), por fondo:

| fondo | n | después−antes (IC95) |
|---|---|---|
| < 200 (oscuras) | 24 | −0.042 (−0.090, −0.005) |
| 200-225 | 9 | −0.019 (−0.111, +0.089) |
| 225-254 | 11 | +0.081 (−0.057, +0.226) |
| blancas (>= 254) | 16 | 0.000 |

Y por TEDS de partida: las tablas que SLANet ya hacía bien (TEDS >= 0.7) pierden −0.043 (−0.101, +0.003); las malas (< 0.4) ganan
+0.032 (ns). Patrón real aunque pequeño: fotos oscuras donde SLANet ya acertaba. En el generador propio la foto oscura (fondo
< 200, n=32) GANA +0.118 (+0.058, +0.182), así que el patrón depende de la foto real (perspectiva, textura) que el simulador no
reproduce. Veredicto: la tendencia negativa de TabRecSet no se convierte en pérdida neta (−0.005 sobre 60 nuevas), pero queda un
subconjunto (fondo < 200) donde la pérdida es significativa en solitario; no hay datos para un umbral de fondo mínimo y la
ganancia de 225-254 y de los escaneos pesa más.

## 4. Costo y robustez (perfil `equilibrado`, 5 páginas con 4-6 tablas c/u, máquina con carga: los tiempos NO valen en absoluto, solo la razón)

| documento | estructura | tiempo | pico RSS | SLANeXt cargado |
|---|---|---|---|---|
| páginas con tablas blancas | slanet | 61.7 s | 787 MB | no |
| páginas con tablas blancas | auto (defecto) | 58.9 s | 789 MB | no |
| páginas con tablas escaneadas | slanet | 60.5 s | 774 MB | no |
| páginas con tablas escaneadas | auto (defecto) | 102.2 s | 1330 MB | sí (`wired`) |

Carga perezosa verificada: con tablas blancas SLANeXt no se carga y la RAM es idéntica. Con escaneo: +556 MB de pico y ×1.7 de
tiempo por documento (el pipeline completo, no solo la estructura). Una tabla más detectada en la página 0 del escaneo con
`auto` (6 contra 5 en ese doc; no se investigó si es ruido del layout).

Modelo ausente (carpeta de modelos sin `slanext_*.onnx`): cae limpio a SLANet-plus, mismas tablas por página que `slanet`
(`[4,4,6,5,4]`), sin error ni páginas vacías, pero SIN ningún aviso en el registro (el usuario no se entera de que pidió y no
tuvo SLANeXt). Parcial.

Modelo presente pero TRUNCADO/alterado (2 MB de `slanext_wired.onnx`): `ModeloAlteradoError` (SHA-256 no coincide) sube hasta
`_extraer_tablas`, que lo traga con un `warning` y la página NO recibe tablas (en las 5 páginas con fondo no blanco; `pagina.tablas`
queda sin asignar y quien lo lea sin `getattr` falla con `AttributeError`). Antes del cambio ese archivo era irrelevante por
defecto; ahora un SLANeXt corrupto hace perder TODAS las tablas de todo documento no blanco. No se tocó (es integridad de modelos,
terreno de la revisión de concurrencia): arreglo propuesto, atrapar el error en `_estructura_xl`, avisar y caer a SLANet-plus. Refutado
parcialmente el «nunca páginas vacías».

## 5. Reales nuevos (solo conteos)

Otras páginas que las del autor: corpus (`corpus real A`) páginas 3-9 de los 28 PDF y 0-2 de los no usados por él; pliegos
páginas 8-15 de los 65. Mismas páginas, mismo proceso, A = slanet, C = defecto.

| | corpus | pliegos |
|---|---|---|
| tablas A / C | 132 / 132 | 334 / 334 |
| tablas por SLANeXt (`auto` dispara) | 13 | 4 |
| tablas con alguna celda distinta | 11 | 2 |
| celdas distintas / totales | 340 / 3204 (10.6 %) | 40 / 8022 (0.5 %) |
| dimensiones distintas | 3 | 1 |
| dudosas A / C | 54 / 54 (0 cambian) | 116 / 116 (0 cambian) |
| rescates por líneas (`solo_lineas`) A / C | 13 / 13 | 45 / 45 |
| relaciones aritméticas A / C | 0 / 0 | 9 / 9 |
| documentos con fallo (iguales en ambos) | 4 | 0 |

Sin ground truth no se puede decir si las 380 celdas cambiadas mejoran: solo que el efecto es acotado, no toca dudosas ni
rescates ni aritmética, y no añade ni pierde tablas. Tiempo A/C: 325 s / 286 s y 1944 s / 1146 s (C corre segundo y reutiliza
cachés; no comparable). Fallo previo e igual en A y C (1 página, «cannot reshape array of size 0»): no lo causa `auto`.

## Veredicto por pieza

| afirmación | veredicto |
|---|---|
| `auto` gana en escaneo (0.540 -> 0.678) | verificado (0.593 -> 0.691 en tablas nuevas; propio +0.042/+0.080) |
| blancas y bancos limpios intactos | verificado (0.000 exacto en 120 tablas; xl forzado sí perdería −0.04/−0.07) |
| PubTabNet −0.007 / TabRecSet −0.029 «no significativos» | verificado en dirección (−0.005 ns), con subgrupo oscuro significativo |
| «nacido digital: 0 % disparos» | parcial: 0 % con cabecera/cebra común; 91 % si TODO el fondo está sombreado (sin daño, sí costo) |
| carga perezosa, caída a SLANet sin modelo | verificado (sin aviso); con modelo corrupto: refutado (tablas perdidas) |
| reales: pocos disparos, rescates intactos | verificado (13/132 y 4/334, rescates y dudosas sin cambio) |
