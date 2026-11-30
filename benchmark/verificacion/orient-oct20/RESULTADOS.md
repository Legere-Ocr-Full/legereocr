# Verificacion independiente de mejora-orient, 20-oct-2026

Piezas: apaisadas, paginas escasas, costo, pruebas `tests/test_giro*`. Veredicto: CONFIRMADA (con una salvedad de alcance, abajo).

Metodo: copia aislada del código, `decidir_orientacion` evaluada en el mismo proceso con `LEGERE_GIRO_MASA=1` y `=0` sobre cada pagina girada 0/90/180/270 (verdad = giro aplicado). Semillas 40000+; perfil `equilibrado`. Scripts: `bancos_v.py`, `eval_v.py`, `resumen_v.py` (no publicados).

## 1. Apaisadas escaneadas en vertical (riesgo principal)

| Banco | paginas | casos | acierto compuerta=1 | compuerta=0 | cambian |
|---|---|---|---|---|---|
| Sinteticas apaisadas (tablas anchas con reglas, numericas, sin bordes, formularios, prosa) | 40 | 160 | 160/160 | 160/160 | 0 |
| Paginas del GT pegadas en lienzo apaisado (30) | 30 | 120 | 120/120 | 120/120 | 0 |
| Densas adversarias (16-24 columnas, fuente 16-22 px, con y sin reglas, rejillas monoespaciadas) | 30 | 120 | 113/120 | 113/120 | 0 |

Diferencia pareada por pagina (on - off): 0.0000, IC95 [0, 0], 0 mejoran / 0 empeoran. Los 7 fallos de las densas son todos giro 180 (preexistentes, iguales con la compuerta apagada; no tocan este cambio).
Margen de la compuerta: en los giros 90/270 correctos el cociente masa candidata / masa actual tuvo minimo 227 (bancos sinteticos; 261 en GT apaisado, 860 en densas) frente al umbral 0.3. En la orientacion lateral equivocada las tablas apaisadas no producen cajas alargadas (el cociente es de miles), asi que no se encontro forma de que la compuerta bloquee un giro necesario.

Reales (solo lectura, solo conteos): 26 PDFs; 3 contienen paginas apaisadas por tamano (77 paginas). Se evaluaron esas 77 mas 86 paginas de otras (163): la decision con la compuerta puesta o quitada es la misma en 163/163; 3 con candidato lateral, 1 giro aceptado (270, cociente 41, se conserva con la compuerta), 0 cambios que inspeccionar a mano.

## 2. Rescate en paginas escasas

Banco sintetico derecho de 60 paginas (portada con logo grande y una linea, solo pie con numero, firma, sello circular, titulo enorme, tabla chica) x 4 giros = 240 casos: acierto 188/240 con y sin compuerta; 0 casos cambian. Ninguna pagina derecha se gira por el rescate. La unica pagina derecha girada (tabla chica de solo cifras, candidato 90 con m_c/m_0 = 195) se gira igual con la compuerta apagada, o sea es una falla preexistente del verificador, no del cambio. Los fallos restantes son paginas de una linea sin evidencia (pie, tabla chica girada), identicos on/off.

## 3. Costo

La deteccion extra a 800 px ocurre en cada pagina con candidato lateral que tenga cajas alargadas: 1 de 163 paginas reales (0.6 %); en bancos apaisados sinteticos, 1 por cada caso con candidato lateral (80/160). Tiempo por pagina (orden fijo on->off, con otros procesos en la máquina, solo indicativo): 544 vs 447 ms en el banco apaisado (50 % con candidato), 45 vs 39 ms en reales. No es un estudio de velocidad.

## 4. Pruebas

`pytest -q tests/test_giro*` en la copia de trabajo: 8 passed, 3 skipped.

## Salvedad

Los bancos no lograron producir un caso donde la compuerta o el rescate cambie la decision (0 cambios en 523 casos); la evidencia es de ausencia de dano, no de beneficio nuevo (el beneficio ya medido por el autor viene de paginas con matrices/figuras de OmniDocBench). Por construccion, una pagina con texto mayoritariamente lateral y un bloque derecho grande (cociente < 0.3) quedaria sin girar; no se encontro en reales ni sinteticas.
