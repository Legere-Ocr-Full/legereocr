# Fotos, tercera vuelta: cola de tickets que empeoran, verticales basura, renglon desbordado (23-oct-2026)

Decisión (23-oct): la doble lectura queda OPT-IN (`LEGERE_FOTO_DOBLE=1`): +37 % de tiempo en tickets, umbrales elegidos sobre los mismos 55 y en los 394 que ya eran foto no gana (n.s.). Por defecto quedan el fondo de color (segunda vuelta), H2 y H3.

Alcance: H1 doble lectura, H2 verticales, H3 fuente; H4 (sombra de wr_3718) NO resuelta. Sin resolver: Tax/Total bajo la sombra en wr_3718, tiempos con la máquina quieta (los de abajo son CON CARGA).

## Reproducir
`benchmark/fotos/medir_variantes_env.py --variante techo=LEGERE_FOTO_FONDO_COLOR=0,LEGERE_FOTO_DOBLE=0 --variante nuevo=` + `puntuar_variantes.py --base techo`; UVDoc: `medir.py --particion todo` (usa `LEGERE_MODELOS`); paneles: `paneles_foto.py` (techo = paquete previo con FONDO_COLOR=0).

## H1: causa de la cola (diagnostico con imagenes corregidas y cajas)
- wr_4381: la imagen corregida NO esta recortada (precios completos). La perdida viene de la deteccion: filas muy juntas, la columna de precios sale como UNA caja alta que se lee como vertical («5.»). Y el techo SIN foto tampoco lee esos precios (solo 3.79 y 70.34): no es un empeoramiento de UVDoc sino ruido de la lectura.
- wr_2018 (mano, 450x337 px, pagina 0.48 del cuadro): UVDoc estira la pagina a todo el cuadro (x2.2, otra proporcion), la letra sale borrosa y el detector parte las palabras («Ch i cken T ikka»). Causa: AMPLIACION + remuestreo, no recorte.
- Oraculo (mejor de las dos lecturas por ticket, con verdad), 55 tickets que cambian de bandera: CER 0.1748 (sin foto 0.2225, UVDoc 0.1915). Con 3 lecturas (+ UVDoc a la densidad original) 0.169.
- Guardas probadas (CER sobre los 55, delta vs sin foto): UVDoc solo -0.031 [-0.066,+0.001]; UVDoc a tamano del cuadrilatero (`LEGERE_FOTO_UVDOC_ESCALA=1`) -0.0386 [-0.072,-0.008], 28 mejor / 9 peor pero el cuadrilatero falla en tickets estrechos (wr_63ca +0.33; opt-in); a la raiz de la ocupacion (`=2`) -0.028 n.s.; aplanado de sombras tras UVDoc (SOMBRAS=1: -0.023; morfologico: -0.014) PEOR que UVDoc solo: refutado.
- **Adoptada: doble lectura** (`LEGERE_FOTO_DOBLE=0` la apaga): si la foto desabombada sale con confianza por caracter < 0.97 se lee tambien SIN correccion de foto y gana la de mayor (confianza por caracter x (1 + importes `12.34` por linea)), solo si conserva >= 80 % del texto (UVDoc 00039 perdia 0.59 -> 0.86 sin esta guarda). Umbral y puntaje elegidos sobre los 55: riesgo de ajuste, por eso se midio fuera.

| Banco | n | techo | nuevo | delta (IC95) | mej/peor |
|---|---|---|---|---|---|
| Tickets con UVDoc (CORD+WildReceipt) | 448 | 0.2165 | 0.2088 | -0.0078 [-0.0142,-0.0020] | 63/38 |
| de ellos: cambian de bandera | 54 | | | -0.0427 [-0.0735,-0.0171] | 22/5 |
| de ellos: ya eran foto en techo | 394 | | | -0.0030 [-0.0091,+0.0022] n.s. | 41/33 |
| SmartDoc | 30 | 0.1477 | 0.1476 | 0.0000 [-0.0032,+0.0024] | 2/7 |
| UVDoc benchmark | 50 | 0.1089 | 0.1073 | -0.0016 [-0.0057,+0.0011] | 3/1 |
| GT 172 (6 fotos) | 172 | | | identico | 0/0 |
XFUND, 13 casos y Omni: la bandera de foto no cambia, la doble lectura no corre: identicos.
Tiempo (CON CARGA, intercalado): mediana 1.22 -> 1.67 s/pag, p90 2.73 -> 3.45 s en los 448 tickets (la segunda lectura corre en ~40 % de las fotos con UVDoc). Cifra publicable: la toma el lider quieto.

## H2: verticales basura (CORREGIDO)
`_vertical_legible` exige ademas >= 3 caracteres distintos y un token alfanumerico de >= 4. «mmmmmmm» (columna de E de wr_4381) ya no se escribe. Disparos (solo conteos): GT 172 = 6 verticales, 0 escritos antes y despues; muestra de 52 paginas del corpus real = 11 verticales, 9 escritos antes, 6 ahora.

## H3: renglon del membrete de sd_11 (CORREGIDO)
Causa exacta: la caja del renglon mide 70 px de alto porque el detector mezclo el logo detras; el tamano por altura obligaba a un texto mas ancho que el renglon incluso con Tz 85 %. `_ops_texto` acota ahora la fuente al ancho de la linea con el Tz minimo. Panel: el renglon cabe en la pagina. El numero de sd_18 sale horizontal junto al pie, ya no encima.

## H4: wr_3718 (NO resuelta)
Con foto el camino salta el aplanado de sombra duro (`not era_foto`); tras UVDoc `hay_borde_duro` da falso. «Tax» y «Total» quedan bajo la mano y el panel los pierde (el techo los daba como recorte). La doble lectura no ayuda (UVDoc gana: CER 0.208 contra 0.592 sin foto). Un aplanado gateado por mancha oscura no separa: 0.024 de area en wr_3718 frente a >0.3 en tickets de fondo oscuro. Pendiente.
