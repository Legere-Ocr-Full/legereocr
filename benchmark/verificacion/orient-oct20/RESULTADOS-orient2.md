# Orientacion de paginas escasas (orient2), 20-oct-2026

Piezas: E0, H0/H1/H2/H3 consolidadas en una regla, techo/oraculo, bancos vigilados, costo, pruebas. Veredicto: ADOPTAR POR DEFECTO (`LEGERE_GIRO_ESCASAS=0` la apaga).

## E0. Descomposicion de los 52 fallos (banco de 60 paginas escasas x 4 giros, 240 casos)

Los 52 son 51 «no roto y debia» y 1 «roto sin deber» (tabchica 0 -> 90). Ninguno es «angulo equivocado».

| tipo de pagina | fallos | giros reales | rama que decidio |
|---|---|---|---|
| pie (solo numero) | 20 | 90 (10), 270 (10) | v180: probs casi uniformes (0.26/0.25/0.25/0.24), 1 caja; vertical no es «alargada», sin evidencia, no gira |
| tabchica (tabla chica) | 31 | 90/180/270 | lateral 90/270 (23), v180 (4), segura (4): el clasificador acierta poco (p max 0.4-0.9, a menudo al angulo equivocado) y la masa/lineas de 12 celdas cortas no alcanzan |
| sello | 1 | 180 | «segura»: p(0)=0.92 con 2 cajas, el clasificador se equivoca con seguridad |

La prediccion del responsable («la mayoria son p(0) >= 0.80 y no se verifica») queda REFUTADA: solo 5 de 52 (4 tabchica, 1 sello) caen en «derecha segura». La raiz es otra: en paginas escasas el clasificador de pagina no informa (pie: casi uniforme) y la verificacion clasica exige lineas alargadas (ratio >= 2) en la orientacion candidata; con una linea vertical o celdas cortas no hay evidencia y por defecto NO se gira. H0 («verificar siempre») no habria arreglado casi nada.

## Techo / oraculo

Leyendo la pagina en las 4 orientaciones (deteccion + reconocedor sobre cada una) y eligiendo la de mayor suma de confianza x longitud de texto (lineas con ratio >= 1): 240/240, margen mejor/segundo >= 1.8 (mediana 6.8). Con confianza media en vez de la suma: 236/240; solo lineas ratio >= 1.5/2: 209/240 (las celdas cortas de la tabla chica son la evidencia). Todo es decidible con lo que ya existe.
El clasificador de pagina de Paddle (PP-LCNet_x1_0_doc_ori) es el MISMO modelo que ya usa Legere (`ruta_doc_ori`): sus probabilidades son las del E0, no hay un techo de Paddle distinto que medir.

## Regla implementada (`legereocr/motores/giro.py`, api.py intacto)

1. Compuerta barata (8 ms/pagina de 1654x2339): `cobertura_tinta` = fraccion de celdas de 16 px (a 512 px) con tinta, invariante al giro; pagina escasa si 0.0004 < cobertura <= 0.10. (Escasas del banco <= 0.085; GT minimo 0.117.)
2. Solo en escasas: `decidir_escasa` lee la pagina en las 4 hipotesis (H1, H2: sin forma de cajas ni tinta de sellos; solo lectura) y puntua Σ confianza x longitud de cada linea (incluye las cortas, ratio >= 1). Gana la mayor si tiene evidencia >= 6 y supera a la segunda por 1.3x.
3. H3: si lo leido en la ganadora son solo digitos (6/9, 0/8 se leen de cabeza), margen 1.6x; sin margen, se abstiene y sigue la decision clasica.
4. Sin evidencia o sin margen: decision clasica (`candidato_giro` + verificaciones), sin cambios.
`textline_ori` como segundo voto de 0/180 NO hizo falta (el cache lo guarda: 240/240 sin el); queda como idea si aparece un banco real con falsos 180.

## Resultados (compuerta ESCASAS=1 vs 0, misma corrida)

| banco | casos | sin | con | mejoran | empeoran | entran a la regla |
|---|---|---|---|---|---|---|
| escasas (60 pag x 4) | 240 | 188 | **240** | 52 | 0 | 240 |
| GT 172 x 4 | 688 | 688 | 688 | 0 | 0 | 0 |
| OmniDocBench local 191 x 4 | 764 | 759 | 759 | 0 | 0 | 2 (misma decision) |
| apaisadas sinteticas | 160 | 160 | 160 | 0 | 0 | 0 |
| GT pegado en lienzo apaisado | 120 | 120 | 120 | 0 | 0 | 0 |
| densas adversarias | 120 | 113 | 113 | 0 | 0 | 0 |

Significancia: 52 discordantes a favor y 0 en contra; McNemar exacto p = 2 x 0.5^52 ≈ 4e-16 (bootstrap pareado: diferencia +0.217, IC95 [0.17, 0.27]). Cero regresiones en GT 688/688, Omni 759/764, 400 casos de apaisadas/densas (los 163 reales de la verificacion previa tienen cobertura de pagina de texto, fuera de la compuerta). Caveat: el banco de escasas es sintetico y es el mismo con que se diseno la regla; los umbrales (1.3x, 6.0, 0.10) no se ajustaron mas alla del primer valor razonable, y el margen minimo medido (1.8x) esta por encima de 1.3x.

## Costo (con carga; el responsable debe repetir con la máquina quieta)

- 150 paginas reales (PDF de pliegos, semilla 2026): 0 entran a la regla; decision identica; costo = la cobertura (8 ms ≈ 0.6 % de un pagina de ~1.3 s).
- Las 4443 paginas del corpus de prueba: 10 escasas (0.2 %). En el banco, una pagina escasa pasa de 226 a 794 ms (+570 ms) en la orientacion.
- Total esperado ≈ 1.007x (≤ 1.02x). Costo solo en escasas, como se pedia.

## Pruebas

`tests/test_giro_escasas.py` (5; fallan sin el cambio: `giro` no tiene `cobertura_tinta`/`decidir_escasa`). Suite rapida `-m "not slow"` verde.

## Reproducir

```
python -I -X utf8 benchmark/verificacion/orient-oct20/cache_o2.py RAIZ cache.pkl   # lecturas por hipotesis   # no publicado
python -I -X utf8 benchmark/verificacion/orient-oct20/e0_o2.py cache.pkl            # E0   # no publicado
python -I -X utf8 benchmark/verificacion/orient-oct20/eval_o2.py RAIZ <escasas|apai|apaigt|densas|gt|omni|pdfs> out.jsonl [lista.json]   # no publicado
```
(`LEGERE_MODELOS`, y `LEGERE_REPO_DATOS` si se corre desde una copia de trabajo sin los datos).
