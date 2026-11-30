# Casillas: cerrar la brecha honesta (20-oct-2026)

**Alcance: verdad real, oráculo, cuadrícula, texto vecino, plantillas, cierre «fuerte», inclinación, columna tachón, V2. Sin medir: un corpus real CON casillas (ver «Verdad real»). Celdas y subrayado quedan fuera por diseno.**

## Banco ajeno nuevo (`benchmark/casillas/ajeno.py`, semillas 60000+)

256 paginas (208 con casillas, 48 de texto), 8284 casillas, 8124 puntuadas (se omiten las paginas que la orientacion
gira). Familias: formulario, lista, pegada, inline, tabla, celdas, texto. Condiciones: limpia, media, fuerte,
inclinada. Formas: cuadro, circulo, corchetes, parentesis, subrayado, celda. Marcas: X (trazo/glifo), visto, relleno,
garabato, circulo alrededor, tachon, punto, raya. IoU >= 0.4. «NUCLEO» = sin celdas ni subrayado (6872).

Validez del arnes: sobre el banco v2 de la verificación (1725 casillas) el codigo original da det 0.722 / estado 0.671,
igual que sus 0.73 / 0.68.

## Descomposicion del error (codigo original, NUCLEO)

| causa | ajeno | v2 |
|---|---|---|
| detectada y bien | 38% | 67% |
| sin candidato | 37% (corchetes/parentesis 24%, cuadro 8.4%, circulo 4.7%) | 16% |
| filtro «parte de palabra» | 17% | 5.4% |
| estado equivocado | 3.4% | 5% (marcas de glifo a «dudosa») |
| la red dice «no» | 4.6% | 4.3% |
| solapada | - | 1.7% |

Falsos positivos base: 1.91 por pagina con casillas, 0.02 por pagina de texto.

## Techo por componente

No se midio un oraculo con cajas de la verdad. Indicio indirecto: con la red nueva el estado acierta casi tanto como
detecta (estado_ok - det = -0.01 en el banco completo), asi que el cuello es la **deteccion** (candidatos y filtro),
no la clasificacion. Faltan candidatos en «fuerte» (30-90% sin candidato), inclinado (17%) y cajas pequenas.

## Ideas y numeros (NUCLEO ajeno, det / estado; v2 det)

| idea | resultado | veredicto |
|---|---|---|
| `_LO_REL` 0.25 / 0 (cajas mas chicas) | sube det, FP se disparan (letras «o») | refutada |
| `_CONF_PALABRA` 0.0 con red vieja | det 0.410 a 0.506; FP texto 0.02 a 0.09 | parcial |
| `_UMBRAL_TINTA` global 0.12-0.14 | v2 0.722 a 0.755; ajeno 17.5 FP/pag texto | refutada |
| borde fino solo en bordes (`_UMBRAL_BAJO` 0.12), red vieja | v2 0.789; ajeno sin ganancia | parcial |
| red reentrenada con generador ajeno + semillas viejas | det 0.648 / 0.635 (con bug de pares) | base de la v2 |
| propuesta de pares «[ ]» «( )» | det 0.785 / 0.761 pero FP texto 1.70 | util, falsos en real |
| red3 + corchetes + bajo + CP 0.0 | det 0.797 / 0.783, v2 0.832 / 0.827; **en 94 paginas reales 493 casillas (frente a 99)**, galeria: casi todas falsas (bordes de hoja, titulos subrayados, lineas de tabla) | refutada como default |
| regla de «brazos» (los extremos de la barra se abren hacia el hueco) + `_SOLO_ESTRUCTURAL` | reales 88 casillas (42 nuevas, 53 perdidas por la red), vacias 2; ajeno det 0.618 / 0.607; v2 0.825 / 0.820; FP texto ajeno 0.03 | **adoptada como opt-in** |

Resultado final (opt-in `LEGERE_CASILLAS_V2=1`) frente a la base, banco ajeno completo, bootstrap pareado por casilla:

- deteccion 0.350 a 0.523, delta +0.173 IC95 [+0.165, +0.182]
- estado correcto 0.321 a 0.513, delta +0.192 [+0.184, +0.202]
- FP por pagina con casillas 1.91 a 0.64, delta -1.27 [-1.65, -0.96]
- FP por pagina de texto 0.016 a 0.031, delta +0.016 [-0.031, +0.062] (no significativo)
- NUCLEO: det 0.410 a 0.618, estado 0.376 a 0.607
- banco v2 de la verificación (nunca visto en entrenamiento): det 0.722 a 0.825, estado 0.671 a 0.820
- banco propio (`medir.py --paginas 40`): casi todas las columnas siguen en 0.93-1.00, pero una columna cae de 0.98-1.00 a 0.82-0.90 (la segunda a la ultima de la tabla: columna de la clase de marca mas dificil) y los FP suben (p. ej. 300 dpi limpio 36 a 42, medio 20 a 50). Perdida real en el banco propio: otra razon para que sea opt-in.

Brecha cerrada solo en parte: la regla de brazos descarta los corchetes dibujados rectos (el sintetico los dibuja asi
en parte), por eso el NUCLEO baja de 0.80 (sin regla) a 0.62; el 0.80 no es publicable porque en paginas reales
inunda de falsos.


## Verdad real (etiquetada a mano)

Se revisaron con Read los recortes de todas las detecciones de base, V2 con brazos (v2b), V2 sin brazos (v2s) y una
config liberal (lib) en 159 paginas reales (94 + 65, semillas 61000 y 62000; etiquetas en
un JSON fuera del repo). Solo se conservan conteos:

- Casillas reales halladas: **2** en 159 paginas (una circular vacia y una circular marcada). Este corpus (contratacion publica)
  casi no trae formularios con casillas; los demas candidatos eran letras, logos, vinetas negras, iconos y ruido de fondo.
  Los candidatos solo-lib del segundo lote (unos 220) no se revisaron (los 347 del primero eran todos falsos).
- Detecciones totales (ciertas entre parentesis): base 167 (2), v2b 147 (2), v2s 256 (2), lib 827 (2).
- Precision real: base 1.2%, v2b 1.4%, v2s 0.8%. Recall real 2/2 en las tres, pero con n=2 no distingue nada.
  Estado: v2 acierta las dos (vacia, marcada); la base deja la marcada en «dudosa».

Lectura: la precision real es la cifra que importa, y es mala en las tres (sobre todo por vinetas negras, logos y letras);
V2 con brazos baja un 12% las falsas frente a la base, y sin brazos las sube 53%. Con 2 positivos reales NO hay base para
poner V2 por defecto, ni para descartarlo por recall. Hace falta un corpus real con formularios de casillas.

## Oraculo (cajas de la verdad con la red nueva, banco ajeno)

NUCLEO: deteccion 1.000 (por construccion), estado correcto **0.819** (todo el banco 0.700 por celdas y subrayado).
Con V2 real: 0.618 / 0.607. Es decir: el candidato perfecto sube el estado de 0.607 a 0.819 (+0.21); el resto (0.18)
es la red misma en casos duros (tachon/garabato/circulo alrededor, «fuerte»).

## Ideas probadas (sobre V2 con brazos; NUCLEO ajeno; IC95 pareado de la deteccion, FP/pag con casillas)

| idea | deteccion | delta IC95 | FP/pag con casillas | veredicto |
|---|---|---|---|---|
| referencia V2 | 0.523 | - | 0.64 | - |
| cuadricula de alineacion (`_ALINEADAS`, P_RESCATE 0.85) | 0.536 | +0.012 [+0.010,+0.015] | 1.00 | refutada |
| idem con P_RESCATE 0.6 | 0.534 | +0.011 [+0.009,+0.013] | 0.73 | ganancia chica, FP +0.09 |
| texto OCR vecino Si/No (`_TEXTO_VECINO`) | 0.525 | +0.001 [+0.001,+0.002] | 0.65 (texto 0.03 a 0.17) | refutada |
| plantillas multiescala umbral 0.55 (`_PLANTILLAS`) | 0.542 | +0.019 [+0.016,+0.022] | 33.1 | refutada (FP) |
| plantillas umbral 0.8 | 0.524 | +0.000 | 0.64 | sin efecto |
| cierre morfologico 3 («fuerte», `_CIERRE`) | 0.511 | -0.012 [-0.015,-0.009] | 0.64 | refutada |
| cierre morfologico 5 | 0.505 | -0.018 [-0.021,-0.015] | 0.65 | refutada |
| inclinacion +-1.5 grados (`_INCLINACIONES`) | 0.525 | +0.002 [+0.001,+0.003] | 0.65 | sin efecto practico |
| red con tachon x3 (red4) | 0.524 | +0.001 [-0.001,+0.002] | 0.88 | refutada |

Todas quedan en el codigo apagadas por defecto (globales de `casillas.py`, con prueba); el comportamiento por defecto es
identico al anterior (verificado: deteccion 0.350 y estado 0.321 sin cambio, delta +0.000).

## Columna «tachon» del banco propio (0.98-1.00 a 0.82-0.90 con V2)

Explicada: la red nueva se entreno tambien con el «garabato» del generador ajeno, etiquetado «relleno»; un tachon muy
denso del banco propio se parece a ese garabato y pasa a «relleno» (en 46 tachones, 4 leidos como relleno/dudosa).
Reentrenar sobrerepresentando «tachon» x3 sube el recall de validacion de 0.83 a 0.89 pero no cambia el banco ajeno
(+0.001) y sube los falsos (0.64 a 0.88 por pagina), asi que no se adopta. En cambio, en el banco ajeno V2 lee 111 de 197
tachones como «tachada» y la base 0: la perdida del banco propio es el precio de acertar el tachon ajeno. Es otra razon
para dejar V2 como opcion y no como default.

## Veredicto

NO se cambia el default. Se entrega como opt-in `LEGERE_CASILLAS_V2=1` (se lee al importar; red en
`recursos/casillas_mlp_v2.npz`). Antes de volverlo default faltan: verificacion independiente con paginas reales
etiquetadas (los conteos reales solo dicen cuantas aparecen, no cuantas son ciertas), y las ideas pendientes.
Costo: la red es del mismo tamano; los candidatos de corchetes y el borde fino anaden una pasada de componentes
(tiempo relativo no medido bajo carga, no publicable).

## Reproduccion

```
python benchmark/casillas/ajeno.py gen / grabar / dividir / evaluar --pkl <pags> --salida r.json [--set X=v]
python benchmark/casillas/ajeno.py comparar base.json nuevo.json
python benchmark/casillas/externos.py        # banco v2 de la verificación a mi formato
python benchmark/casillas/entrenar_v2.py     # reentrena la red (semillas 70000+/80000+)
python benchmark/casillas/real_conteos.py grabar|contar --pkl <cache fuera del repo> --ref ref.json
LEGERE_CASILLAS_V2=1 python benchmark/casillas/medir.py --paginas 40
```
