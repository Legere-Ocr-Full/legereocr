# Juez OCR barato para el desenfoque (23-oct-2026)

**Alcance: H0, H1, H2, H3, H4 parcial y paneles. Sin medir: n=130 completo (solo 15 imagenes por tiempo),
SmartDoc+CORD reales (no medidos), integracion por defecto (no procede).** Todos los tiempos son CON CARGA (máquina compartida
con otros procesos) y por eso solo valen en relativo.

Modo nuevo, opt-in: `LEGERE_DESENFOQUE=juez` (`pre/juez_ocr.py`, `pre/deconvolucion.py::_deconvolver_juez`). Ademas,
`desenfoque.deconvolucionar` rellena la FFT a tamanos 5-suaves: misma salida (diferencia maxima 11 niveles solo en el borde) y
~2.2x mas rapida (6 s -> 3 s); esto beneficia a TODOS los modos de deconvolucion.

## Banco

Fresco: 36 paginas sinteticas NUEVAS (generador de `construir_corpus`, semilla 88123; las 43 GT estaban gastadas), `fr_000..035`;
AJUSTE = 12 paginas (60 imagenes), PRUEBA = 24 paginas (96 imagenes sin `lim`), vista UNA vez. Por pagina: sacudida + 3 de
{g, disco, mov, comb, var}. n=130 de siempre: regenerado determinista; solo 15 imagenes alcanzaron a correr.

## H0: donde se va el tiempo del juez de hoy (por imagen, con carga)

3-14 s, 3-23 candidatos. TV (`resolver`) 65-70 %, reconocimiento 25 % (2-4 llamadas), deteccion 1 %, `estimar_psf` 0.17 s.
Veredicto: el costo es la TV por candidato, no el OCR.

## H1: motor barato (detecta una vez, K=8 tramos, L0 en lote, un solo `reconocer`)

Sobre AJUSTE (n=11, pool): el motor barato coincide con el juez completo en 82-91 % de los casos; CER 0.0895 (`suma`),
0.0455 con `bajos`/`its6`, contra 0.0406 del juez completo y 0.2398 crudo. Costo: preparacion 1.5-2.5 s + 0.1-0.25 s por
candidato (contra ~0.6 s por candidato antes). Se sostiene, con n pequeno.

## H2: donde parar (n=25 AJUSTE)

| iteraciones | CER |
|---|---|
| crudo | 0.385 |
| 6 fijas | 0.0959 |
| **8 fijas** | **0.0624** |
| 12 fijas | 0.0874 |
| elegido por el juez | 0.0861 |
| juez entre {6,8} | 0.0611 |
| oraculo | 0.0515 |

Parar por OCR NO se sostiene: el juez elige 12 demasiado seguido (la confianza sube con la sobre-nitidez). Se fijo 8
(`ITS_FINAL_JUEZ`); 8 gana a 6 en 16 imagenes y pierde en 6. L0 8 its cuesta 5.7 s contra 4.7 s de 6.

## H3: sacudida y trayectorias

Busqueda de trayectoria curva (largo, angulo, curvatura) por el juez: CER 0.0974 (L0 fijo) -> 0.0438 con el juez en 17
imagenes AJUSTE sac/mov/comb; techo con PSF verdadera 0.0262. Cuesta ~3.5x L0 (20 s contra 5.8 s); una version podada
(K=6, 2.1x) perdia en algunas paginas y se descarto. **Estimador ciego de nucleo (Pan 2014) REFUTADO**: NCC con la verdad
0.65-0.9 pero CER 0.3-0.9 al usarlo como PSF; se deja apagado (`ANISOTROPIA_BLIND=-1`). La ganancia viene de candidatos de
linea/trayectoria y del nucleo de L0 refinado.

## Prueba fresca (PRUEBA, 96 imagenes, CER micro, IC95 pareado bootstrap 2000, semilla 42)

| metodo | comb | disco | g | mov | sac | var | global | vs crudo |
|---|---|---|---|---|---|---|---|---|
| crudo | .147 | .090 | .175 | .607 | .373 | .166 | .2696 | |
| L0 (6 its) | .183 | .119 | .049 | .036 | .209 | .144 | .1313 | -.138 [-.204,-.072] |
| L0 8 its | .168 | .066 | .034 | .044 | .152 | .146 | .1060 | -.164 [-.226,-.100] |
| **juez** | .114 | .090 | .067 | .092 | **.078** | .166 | **.0987** | -.171 [-.231,-.115] |
| techo (PSF verdadera) | .058 | .029 | .042 | .026 | .014 | .154 | .0498 | -.220 |

Pareado del juez: contra L0 -0.0327 [-0.077, +0.006] (no significativo; gana 32, pierde 36); contra L0 8 its -0.0074
[-0.045, +0.025] (empate). **Sacudida: significativo** (0.0775 contra 0.2086 de L0 [-0.255,-0.031] y 0.1517 de L0 8 its
[-0.147,-0.012]). En mov (0.092 contra 0.036, [+.002,+.163]) y g (0.067 contra 0.049) el juez PIERDE: deja la pagina cruda
(`sin_mejora` o compuerta cerrada) donde L0 sí ayudaba. En var, igual que crudo.

**Nunca empeora:** contra crudo gana 39, empata 57 y pierde 0 de 96; ninguna pagina pasa de CER <0.2 a >=0.5, ni empeora mas
de 0.05. L0 empeora 10 imagenes (>0.05) y rompe 1; L0 8 its empeora 4 y rompe 1.

Tiempo (A/B intercalado, con carga): juez 15.2 s contra L0 5.2 s (2.9x) y L0 8 its 6.4 s (2.4x). **No cumple el 1.10x**;
modo opt-in. Prueba n=130 (solo 15 imagenes, parcial): juez 0.2173 contra crudo 0.2824 (IC95 [-.131,-.0006]), L0 0.3000 (rompe
`comb`: 0.571), L0 8 its 0.274; no concluyente.

## Que no pierda

- GT limpia/media (86) + blancas con ruido (56): n=142, **0 cambiadas**, 0 caracteres extra, 1.2 s por imagen (solo gate + juez).
- Paginas limpias frescas (`lim`, 36): 0 cambiadas, 0.95 s por imagen.
- SmartDoc + CORD reales: NO medidos (sin tiempo); queda pendiente.

## Paneles (fuera del repo, mirados; recortes x1.5, columnas crudo | L0 | juez | techo | limpia)

- `fr_001__sac`: juez 0.038 contra L0 0.036 y techo 0.024; tabla legible, sin letras nuevas.
- `fr_002__sac`: juez 0.004; en los titulos en negrita L0 y juez dejan un leve rayado (ringing), no letras inventadas.
- `fr_004__sac`: crudo 0.790, L0 0.700 (letras dobles), juez 0.149, techo 0.011: la PSF mal elegida deja letras dobles y el
  juez la corrige.
- `fr_005__sac`: juez 0.038 contra L0 0.031; equivalentes a la vista.
- `fr_004__g`: juez 0.022 (mejor que techo 0.044); `fr_005__g`: sin cambio (0.004), pagina ya legible.
- Las 3 que mas empeoran contra L0 (`fr_026__mov`, `fr_023__g`, `fr_010__g`): el juez devolvio la pagina CRUDA (CER igual
  a crudo); la falta es de contenido no recuperado, no inventado. L0 si la arreglaba (0.052, 0.058, 0.015).
- Panel validado: crudo borroso y columnas nitidas alineadas con techo/limpia (sin corrimiento).
- Halos que el OCR lea como otra letra: no se vieron en el juez; rayado leve en negritas (fr_002), sin efecto en CER.
- Renglones inventados (CER >=0.5 por renglon): no contados por renglon; proxy por pagina: 0 paginas rotas con el juez, 1
  con L0 y 1 con L0 8 its.

## Veredictos

| idea | resultado |
|---|---|
| Motor barato compartido (H1) | se sostiene (82-91 % de coincidencia con el juez completo; ~3x mas barato) |
| Parar por OCR (H2) | refutado; 8 iteraciones fijas |
| Trayectoria curva por juez (H3) | se sostiene en sacudida (significativo), costo 2.4-2.9x |
| Estimador ciego de nucleo | refutado a nivel OCR |
| juez por defecto | NO: pierde en mov/g contra L0 y cuesta 2.4x |

## Reproduccion (desde la raiz del repo)

```
python -I -X utf8 benchmark/restauracion/juezocr/banco_fresco.py ...
python -I -X utf8 benchmark/restauracion/juezocr/correr.py --banco BANCO --salida S.jsonl --metodos "crudo;l0;l0i8;juez;techo" --conjunto prueba --guardar DIR
python -I -X utf8 benchmark/restauracion/juezocr/pareado.py S.jsonl --contra "l0;l0i8;crudo"
python -I -X utf8 benchmark/restauracion/juezocr/paneles.py --banco B --jsonl S.jsonl --guardar DIR --salida OUT --peores 3
```
