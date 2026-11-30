# Orientacion: verificacion de orient2 y giros falsos de 90/270 (orient3), 20-oct-2026

Medido: 4 de 7 piezas. No medido: (a) GT 688, apaisadas/densas 400 y el resto de Omni (110 de 191 paginas) con la regla nueva (scripts listos; la maquina dejo el proceso casi sin CPU: 323 casos de Omni en ~4 h); (b) conteo en el corpus real (`real_o3.py` (no publicado), no corrido) y mirar sus paginas cambiadas;
(c) H3 (p minima del clasificador) no probada.

**Decision (21-oct):** orient2 queda VERIFICADA (banco nuevo 453 -> 494/544, 45 a favor y 4 en contra,
p = 8e-10; las 4 son una pagina CJK). H1 (`LEGERE_GIRO_CONTRA0=1`) y H4 (`LEGERE_GIRO_PISO_ESCASAS=0.65`) quedan **opt-in**:
H1 no tiene ganancia medida (la compuerta de masa ya deja derecha la matriz) y cuesta ~1.3 s con carga por pagina girada;
H4 cambia 4 perdidas de una sola pagina por 3 ganancias y su umbral salio de esa pagina. El caso CJK es del idioma
automatico por pagina (punto 17 del plan de orientación). Con los defectos sin cambio, (a) ya no bloquea. H2 (180) refutada, opt-in (`=2`).

## Parte A. Verificacion independiente de orient2 (banco nuevo, semillas 41000+, `banco_o3.py` (no publicado))

Otro generador y otras fuentes (times, georgia, verdana, tahoma, consolas, cambria...). 136 paginas x 4 giros = 544 casos: 96 recortes de 1-3 renglones
del GT 172, de XFUND (es/fr/de) y de Omni (64 pegados en una pagina A4 en blanco, 32 recorte solo), 10 firmas, 10 sellos con anillo de texto,
10 tablas de solo cifras, 10 paginas casi en blanco. Verdad = giro aplicado.

| configuracion | aciertos /544 |
|---|---|
| sin escasas (`LEGERE_GIRO_ESCASAS=0`) | 453 |
| orient2 (por defecto en el cambio) | 494 |

McNemar base vs orient2: 45 a favor, 4 en contra, p = 8e-10. Por giro con orient2: 0 grados 135/136, 90 120/136, 180 121/136, 270 118/136.
Por tipo (base -> orient2): recortes pegados 222 -> 252 de 256, cifras 39 -> 39 de 40, firmas 30 -> 32 de 40, sellos 31 -> 34 de 40, blanco 19 -> 25 de 40
(paginas sin texto: la verdad no es legible), recorte solo 112 -> 112 de 128 (sin pagina, el clasificador no es informativo y la cobertura no es escasa).
Quedan 50 casos sin acertar (blanco 15, recorte solo 16, firmas 8, sellos 6, cifras 1, pegados 4).

**Hallazgo: orient2 pierde 1 pagina (4 casos).** Una pagina de Omni cuyo texto derecho es chino (cabecera en caja) y que debajo tiene lineas inglesas
tenues por transparencia: orient2 la gira 180 en los cuatro giros. Con un reconocedor solo latino, las lineas latinas tenues leen «mejor» al reves.
Es una limitacion de idioma (1 de 128 recortes pegados), no del diseno de la regla. Las paginas que cambian en este banco se conocen por construccion (verdad
conocida); en el corpus real no se pudo contar todavia (pendiente).

## H4 (delta del responsable): piso de confianza por caracter en `decidir_escasa`

La hipotesis ganadora debe tener confianza media por caracter (evidencia / caracteres leidos) >= piso; sin piso no se gira y sigue el flujo normal.
Barrido sobre el cache de lecturas por hipotesis (`cache_h4.py`, `barrido_h4.py` (no publicados); solo casos de paginas escasas):

| piso | banco de 240 (acierto, ganancias vs base, perdidas vs base) | banco nuevo, 370 casos escasos (acierto, ganancias, perdidas) |
|---|---|---|
| sin piso (orient2) | 240, 52, 0 | 352, 45, 4 |
| 0.55 | 240, 52, 0 | 349, 42, 4 |
| **0.65** | 240, 52, 0 | **353, 42, 0** |
| 0.75 | 240, 52, 0 | 350, 39, 0 |

Prediccion parcialmente cierta: la pagina china tiene confianza por caracter entre 0.55 y 0.65 (0.55 no basta), con 0.65 no gira y las 4 perdidas desaparecen;
cuesta 3 de las 45 ganancias del banco nuevo (quedan en el flujo normal, sin dano) y 0 de las 52 del banco de 240. Neto +1 acierto sobre orient2 en el banco nuevo.
Aviso: el piso se eligio mirando una sola pagina perdedora; 3 ganancias perdidas con 0.65 y 6 con 0.75 muestran el costo. Adoptado por defecto `0.65`
(`LEGERE_GIRO_PISO_ESCASAS`, 0 lo apaga) junto con H1. Prueba: `test_piso_de_confianza_rechaza_lectura_basura_que_gana_por_cociente`.

## Parte B. Giros falsos de 90/270

**E0, premisa corregida.** En el versión final actual NINGUNA pagina de Omni a 0 grados gira (191 paginas: 5 con candidato lateral/180, todas quedan en 0).
La pagina de matrices del informe forlinea (ED 0.60) gira (aqui 90, el opuesto del candidato 270) solo SIN la compuerta de masa (`LEGERE_GIRO_MASA=0`): la
compuerta (20-oct) es posterior a esa medicion y ya la arregla. Los 5 fallos de Omni de orient2 (2 paginas, 5 casos) son todos «no gira
y debia», no giros falsos.

Con `LEGERE_GIRO_MASA=0` hay giros falsos de 90/270 en Omni a 0 grados; H1 vetaria los tres con margen enorme:

| pagina (por tipo) | probs (0/90/180/270) | candidato | masa cand/actual | conf directa / girada | decision sin masa | evidencia cand vs 0 | H1 |
|---|---|---|---|---|---|---|---|
| libro algebra lineal (matrices) | .57 .04 .03 .37 | 270 | 211 / 5174 | 0.62 / 0.82 | 90 (falso) | 1.9 vs 379 (solo digitos) | veta |
| libro (portada con caja) | .54 .04 .16 .26 | 270 | 146 / 5829 | 0.39 / 0.66 | 90 (falso) | 0 vs 413 | veta |
| articulo cientifico | .64 .02 .03 .30 | 270 | 6977 / 33778 | 0.97 / 0.34 | 270 (falso) | 572 vs 2195 | veta |

Los falsos candidatos tienen p(candidato) 0.30-0.37 (H3 los separaria de los laterales verdaderos, p >= 0.5 en lo visto; no medido a escala, sin implementar).

**H1 implementada** (`giro.supera_a_derecha`, `lecturas_hipotesis`, `evidencia_de`): tras aceptar un giro 90/270 se leen las 40 lineas mas anchas (ratio >= 2) del giro
elegido y de 0 grados; el giro se mantiene solo si la evidencia (suma confianza x largo) >= 1.3x la de 0 (1.6x si lo leido girado son solo digitos).
`LEGERE_GIRO_CONTRA0=0` la apaga.

**H2 (180) refutada con el banco nuevo:** extendida al 180 pierde 4 casos (3 sellos y 1 firma girados 180: texto circular y cifras se leen al reves con evidencia
casi igual, razon 1.1-1.2x) y no gana ninguno: 494 -> 490 (McNemar 4 contra 0, p = 0.125). Queda como opt-in (`LEGERE_GIRO_CONTRA0=2`).

| banco | casos | orient2 | H1 (lateral) | H1+H2 | sin masa, orient2 | sin masa, H1 |
|---|---|---|---|---|---|---|
| nuevo (parte A) | 544 | 494 | 494 (0 cambios) | 490 | - | - |
| Omni (81 de 191 paginas) | 323 | 323 | 323 | 323 | 321 | 323 |
| GT 688 / apaisadas y densas 400 | - | no corrido | no corrido | no corrido | - | - |

Omni sin masa: H1 repara los 2 giros falsos de la muestra (el tercero de la tabla no cayo en las 81 paginas). Criterio del brief: Omni sin giros falsos cumplido en lo
medido; GT 688/688, escasas 240/240, banco por giro 24/24 y apaisadas/densas NO re-medidos (pendiente). Banco nuevo sin perdidas con H1.

Costo: H1 solo corre cuando un giro lateral YA se acepto (paginas realmente giradas, o falsos candidatos que pasan la verificacion): 2 detecciones (800 px) + hasta 80
lecturas, ~1.3 s con carga, solo en esas paginas; en paginas derechas el costo es 0 (ninguna de las 191 de Omni a 0 grados la ejecuta). Estimado <= 1.001x en un lote
de paginas derechas; la cifra limpia la toma el responsable.

## Pruebas
`tests/test_giro_contra0.py` (5: una matriz sintetica que hoy gira 90 y con H1 no; pagina girada de verdad se acepta; margen 1.6x con digitos; 180 por defecto sin comparar
y con `=2` si; interruptor). `tests/test_giro_verificado.py` fija `LEGERE_GIRO_CONTRA0=0` (stubs con estado por orden de llamada). Suite rapida `-m "not slow"`: 2422 passed, 17 skipped.

## Reproducir
```
python -I -X utf8 benchmark/verificacion/orient-oct20/eval_o3.py RAIZ <nuevo|omni|gt|apai|apaigt|densas> out.jsonl   # DIR_XFUND, LEGERE_MODELOS, LEGERE_REPO_DATOS   # no publicado
python -I benchmark/verificacion/orient-oct20/resumen_o3.py out.jsonl o2 o3 o3b o2sm o3sm   # no publicado
python -I -X utf8 benchmark/verificacion/orient-oct20/caso_o3.py RAIZ 0,90 imagen...    # ruta, masa, evidencia contra 0   # no publicado
python -I -X utf8 benchmark/verificacion/orient-oct20/real_o3.py RAIZ out.jsonl DIR_PNG  # corpus real (LEGERE_CORPUS_REAL), solo conteos   # no publicado
```
