# Verificación de giro: ¿se puede pagar menos? (21-oct-2026)

Alcance: E0, H1, H2, H3 (H2 adoptada en versión acotada). Tiempos «con carga» (máquina cargada), solo relativos e intercalados.

## E0: la verificación casi siempre confirma
Banco (giro aplicado en 4 sentidos salvo casos13): `e0.py` (no publicado) + `resumen_e0.py` (no publicado). «Verifica» = candidato != 0 y fuera de la regla de escasas.

| banco | filas | verifica | confirma (bien/falso) | rechaza (giro real perdido / giro 0 correcto) |
|---|---|---|---|---|
| apai | 160 | 123 | 120 (120/0) | 3 (0/3) |
| apaigt | 120 | 91 | 90 (90/0) | 1 (0/1) |
| densas | 120 | 109 | 83 (83/0) | 26 (2/24) |
| escasas | 240 | 0 | 0 | 0 (todas por la regla de escasas) |
| nuevo (orient3, sin XFUND) | 400 | 127 | 77 (73/4) | 50 (34/16) |
| GT 172 | 688 | 525 | 516 (516/0) | 9 (0/9) |
| Omni | 764 | 577 | 567 (567/0) | 10 (5/5) |
| casos13 (giro 0) | 17 | 6 | 0 | 6 (0/6) |

En páginas DERECHAS (giro 0, lo normal en producción): 64 verificaciones, 64 rechazos, 0 confirmaciones falsas; 49 son candidato 180. Las confirmaciones son casi todas giros reales.
Probabilidad del candidato (percentiles 0/10/50/90/100): confirma bien 0.16/0.73/0.92/0.93/0.94; rechaza giro 0: 0.16/0.22/0.36/0.68/0.89; rechaza con giro real: 0.18/0.25/0.37/0.92/0.93. NO separable.

## H1: compuerta por confianza o margen (refutada)
`h1.py` (no publicado). Cualquier piso pierde confirmaciones buenas: p<0.3 pierde 8 (diseño) y 8 (prueba) giros reales para evitar 9 y 31 rechazos; p<0.5 pierde 24 y 23. Margen igual (margen<0.3: 20 y 19). Criterio «0 giros perdidos» no se cumple con ningún umbral. Refutada.

## H3: aceptar sin verificar con p alta (refutada)
`h3.py` (no publicado). Con p>=0.9 se ahorran los 1.3 s de las rotadas, pero 8 páginas de «densas» (diseño) y 1 de «nuevo» pasan de bien a mal (el clasificador se equivoca con p>0.9 y la verificación lo corrige). La verificación sí aporta. Quitarla: refutado.

## H2: el clasificador de línea como filtro previo (adoptada, solo descarta)
`h2_voto.py`, `resumen_h2.py`, `h2_mixto.py` (no publicados; 491 páginas con candidato 180: GT, Omni, apai, densas, apaigt, casos13). Voto = media de p(180) de las 6 líneas más anchas con `textline_ori` (~30 ms contra ~390 a 560 ms de leer en ambos sentidos).
- Voto como decisión única: pierde 13 de 117 (diseño) y 50 de 374 (prueba) giros reales a 0.5. Refutado.
- Voto solo para descartar (media <= L): L=0.02, 0 giros perdidos y 0 falsos en ambos grupos; pero el vecino más cercano (rotada con 0.026, derechas hasta 0.016) deja un margen de 1.3x. Se fija **L=0.01** (margen 2.6x): descarta 20 de las 35 páginas derechas con candidato 180 (57 %) sin leer.
- Aceptar con el voto (H>=0.9): 2 falsos en diseño. No se adopta.

Medición pareada con el código final (`pareado_voto.py` (no publicado), intercalado voto/sin voto, 2 iteraciones, 491 páginas, con carga):

| grupo | n | decisiones distintas | mediana ms con / sin voto | diferencia media (IC95 bootstrap) |
|---|---|---|---|---|
| derechas (giro 0) | 35 | 0 | 287 / 448 | -76 ms (-136; -13), -18 % |
| rotadas 180 | 456 | 0 | 727 / 679 | +43 ms (+31; +56), +6 % |

0 de 491 decisiones cambian (McNemar sin discordantes) en GT, Omni y los bancos de orientación; como la orientación decidida es idéntica, el OCR de GT 172 y casos13 es idéntico por construcción (no se re-corrieron). Las páginas rotadas pagan +43 ms (los 6 votos que no descartan); las derechas con candidato falso ganan 76 ms. En producción dominan las derechas (5 % de páginas GT con candidato), así que el saldo es positivo pero pequeño (~4 ms por página en el GT 172: 9 páginas x 76 ms).

## Veredicto

**Decisión del equipo (21-oct): OPT-IN (`LEGERE_GIRO_VOTO=1`), no por defecto.** La ganancia global es ~4 ms/pág en GT
(≈ 0.3 %), cada página girada paga +43 ms (+6 %, IC95 [31, 56]) y el margen es corto: la girada más baja da p(180) 0.026
frente al umbral 0.01 y las derechas llegan a 0.016. El único modo de fallo es descartar un giro real, que deja la
página de cabeza (el peor error posible para esa página). Con tan poca ganancia, no paga ese riesgo. Lo que sigue
valiendo: E0 (la verificación confirma 516/525 en GT y rechaza 64/64 en derechas; la probabilidad del clasificador no
separa los grupos) y que ningún piso de confianza da 0 pérdidas.

Por defecto, con interruptor `LEGERE_GIRO_VOTO=0` (documentado en `docs/CONFIGURACION.md`): descarte previo de 180 (`_voto_derecha`). H1 y H3 refutadas; el voto como decisión, refutado. Mejora pequeña; si el equipo la considera no pagada, apagar es una línea.

## Reproducir
```
python -I -X utf8 benchmark/verificacion/giroverif-oct21/e0.py RAIZ banco out.jsonl   # E0 (bancos: gt omni apai apaigt densas escasas nuevo casos13)   # no publicado
python -I -X utf8 benchmark/verificacion/giroverif-oct21/resumen_e0.py DIR; h1.py DIR; h3.py DIR   # no publicado
python -I -X utf8 benchmark/verificacion/giroverif-oct21/h2_voto.py RAIZ banco out.jsonl; resumen_h2.py DIR; h2_mixto.py DIR   # no publicado
python -I -X utf8 benchmark/verificacion/giroverif-oct21/pareado_voto.py RAIZ banco out.jsonl   # no publicado
```
(Variables: `LEGERE_MODELOS`; en un copia de trabajo, los datos se toman del repo principal vía `git rev-parse --git-common-dir`.)
