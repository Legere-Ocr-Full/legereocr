# Inventario de LegereOCR (generado del código)

> GENERADO por `scripts/inventario.py`: no se edita a mano. Para regenerarlo: `python scripts/inventario.py`; `--comprobar` dice si está al día (`tests/test_inventario.py` lo exige).

Versión del paquete: `0.3.3`. Resumen: 308 variables `LEGERE_*`, 23 comandos de la CLI (247 opciones en total), 55 nombres públicos en `legereocr` y `legereocr.salidas` (más 26 miembros de `Legere`), 9 rutas HTTP, 3 herramientas MCP y 13 extras.

## 1. Variables de entorno `LEGERE_*`

Todas las cadenas `"LEGERE_…"` que aparecen en el código de `legereocr/` (fuera de docstrings), con el defecto de la llamada que la lee (`†` = no hay literal en la llamada y se toma de `docs/CONFIGURACION.md`; `—` = sin valor: la variable apaga, activa o se ignora si falta) y una línea sacada del comentario o docstring más cercano (`(doc)` = no hay explicación en el código y se toma de `docs/CONFIGURACION.md`). Referencia de uso y ejemplos: [CONFIGURACION.md](CONFIGURACION.md).

| Variable | Defecto | Módulo | Explicación |
|---|---|---|---|
| `LEGERE_AJUSTE_TINTA` | `True` | `salidas.geometria_palabras` | `LEGERE_AJUSTE_TINTA=0` apaga el ajuste a la tinta (las cajas salen como las dio el CTC). |
| `LEGERE_AJUSTE_VERTICAL` | `encendido` † | `motores.recorte` | Kill-switches: `LEGERE_PARTIR_REGLAS=0` y `LEGERE_AJUSTE_VERTICAL=0`. El tercero es opt-in (`LEGERE_PARTIR_HUECOS=1`): la verificación independiente… |
| `LEGERE_APLANAR_BORDE` | `True` | `pre.recetas` | apagable: =0 deja el estimador de siempre |
| `LEGERE_APLANAR_ROBUSTO` | `False` | `pre.diagnostico`, `pre.recetas` | Opt-in con `LEGERE_APLANAR_ROBUSTO=1`: en la PRUEBA nueva de CORD quedó neutro (−0.0001 ns), así que el defecto sigue siendo el estimador antiguo. |
| `LEGERE_ARENA` | `0 (apagado en todos los…` † | `motores.sesiones`, `perfiles` | `SessionOptions` de las sesiones auxiliares (UVDoc, modelos verificados, fórmulas, gráficos): sin arena de CPU ni patrón de memoria salvo `LEGERE_ARENA=1`. Con las… |
| `LEGERE_ARENA_DET` | `vacío (apagado)` † | `motores.sesiones` | (doc) OPT-IN («H2»): arena también en el detector; en los arenas del det y del rec, `arena_extend_strategy=kSameAsRequested`, y `memory.enable_memory_arena_shrinkage=cpu:0`… |
| `LEGERE_ARENA_REC` | `1 (0 en minimo)` † | `perfiles` | Aparte, `arena_rec` (`LEGERE_ARENA_REC`, ON salvo en `minimo`) da arena SOLO al reconocedor: la velocidad del arena es del rec y su RAM del det (oct-20). `spinning`… |
| `LEGERE_BASURA_FIGURA` | `_DEFECTO` | `salidas.basura_figuras` | `LEGERE_BASURA_FIGURA=0` lo apaga, `1` lo enciende; sin variable manda `_DEFECTO`. En Markdown no hay recorte: omitir la línea pierde el rótulo que el OCR leyó a medias… |
| `LEGERE_BASURA_FIGURA_MD` | `_DEFECTO_MD` | `salidas.basura_figuras` | En Markdown no hay recorte: omitir la línea pierde el rótulo que el OCR leyó a medias (verificación del 27-oct: «£432», «1 895.9» en infografías y gráficos), así que… |
| `LEGERE_BATCH` | `según perfil` † | `perfiles` | Overrides por variables de entorno (mandan sobre la tabla y sobre el tope, para depurar): `LEGERE_WORKERS`, `LEGERE_INTRA`, `LEGERE_BATCH`, `LEGERE_DET_LADO`… |
| `LEGERE_BEAM` | `off; sube a dudosas solo…` † | `api` | Modo efectivo del beam: `LEGERE_BEAM` manda sobre `perfil.beam`. |
| `LEGERE_BEAM_CACHE_HW` | `True` | `motores.decodificacion` | `LEGERE_BEAM_CACHE_HW=0` lo deja como estaba. |
| `LEGERE_BEAM_DIGITOS` | `True` | `motores.decodificacion` | (doc) `0` apaga la protección de dígitos tras el beam (`motores/decodificacion.py`). |
| `LEGERE_BLANCO` | `True` | `blanco` | `LEGERE_BLANCO=0` lo apaga (la ablación vuelve a la ruta completa). |
| `LEGERE_BLAS_HILOS` | `1` † | `legereocr`, `servicio.cola` | `LEGERE_BLAS_HILOS` cambia el valor (defecto 1). |
| `LEGERE_CACHE_REC_MB` | `MB_DEFECTO` | `motores.cache_rec` | La caché del proceso; se crea con `LEGERE_CACHE_REC_MB` la primera vez que se pide. |
| `LEGERE_CAPA_SIN_UNICODE` | `apagado` † | `ingesta.pdf` | =1 conserva la capa nativa aunque sus fuentes no tengan Unicode |
| `LEGERE_CAPA_VIEJA` | `False` | `salidas.capa_vieja` | `LEGERE_CAPA_VIEJA=1` conserva la capa vieja (comportamiento anterior). |
| `LEGERE_CASILLAS` | `False` | `api` | casillas con estado (vacía/marcada/tachada) en diagnostico['casillas']; LEGERE_CASILLAS=1 también |
| `LEGERE_CASILLAS_FP` | `apagado` † | `casillas` | Filtros de falsos por contexto (opt-in, LEGERE_CASILLAS_FP=1; ver benchmark/casillas/RESULTADOS-casillasfp-oct20.md)… |
| `LEGERE_CASILLAS_ROTULO` | `False` | `salidas.maqueta` | `LEGERE_CASILLAS_ROTULO=1` (opt-in) exige a cada casilla del Word un rótulo en su renglón y un tamaño del orden de la letra. |
| `LEGERE_CASILLAS_V2` | `False` | `casillas` | (doc) Con `LEGERE_CASILLAS`: red de casillas reentrenada (generador ajeno), pares «[ ]» y «( )», borde fino. Se lee al importar. Detección 0.41 a 0.62 en banco ajeno y 0.72 a… |
| `LEGERE_CJK_CLAHE_CT` | `CJK_CLAHE_CT_MAX` | `pre.recetas` | `LEGERE_CJK_CLAHE_CT`: en escritura CJK (`idioma=` zh/ja/zh-tw) el CLAHE de `bajo_contraste` solo corre con contraste de tinta MENOR que este valor. Defecto… |
| `LEGERE_CJK_CONTRAPRUEBA` | `True` | `api` | `LEGERE_CJK_CONTRAPRUEBA=0` apaga la lectura sin mediana de las páginas CJK «ruidosas». |
| `LEGERE_CJK_RUIDO_FONDO` | `UMBRAL_RUIDO_FONDO_CJK_FUERTE` | `pre.diagnostico` | `LEGERE_CJK_RUIDO_FONDO`: ruido de fondo (ver `_ruido_fondo`) desde el que una página CJK es «ruidosa» aunque `ruido` no pase de `UMBRAL_RUIDOSA`. Defecto… |
| `LEGERE_CODIGOS` | `apagado` † | `codigos` | Interruptor: `LEGERE_CODIGOS` manda sobre el parámetro (0 apaga, otro valor no vacío enciende). |
| `LEGERE_CODIGOS_FONDO` | `True` | `codigos` | Se desactiva con `LEGERE_CODIGOS_FONDO=0`. |
| `LEGERE_CODIGOS_MAX` | `64` | `codigos` | (doc) Máximo de códigos por página. |
| `LEGERE_CODIGOS_MAX_TEXTO` | `2048` | `codigos` | (doc) Máximo de caracteres del contenido de un código (el resto se descarta y se marca `truncado`). |
| `LEGERE_COLOR_LEGIBLE` | `1` | `pre.diagnostico` | `LEGERE_COLOR_LEGIBLE`: `0` apagado; `1` una página de bajo contraste en gris cuyo color SÍ separa la tinta (papel e tinta casi isoluminantes) no recibe niveles, CLAHE… |
| `LEGERE_COMPARAR_CABECERA` | `0.0` | `comparar` | >0: la cabecera es esa fracción de la página, de cualquier largo |
| `LEGERE_COMPARAR_CONF` | `CONF_ALTA` | `comparar` | Interruptores: `LEGERE_COMPARAR_CONF`, `LEGERE_COMPARAR_RATIO` y `LEGERE_COMPARAR_MAX_TOKENS`; `LEGERE_COMPARAR_TINTA` (razón de tinta), `LEGERE_COMPARAR_IMAGENES`… |
| `LEGERE_COMPARAR_IMAGENES` | `MARGEN_IMAGEN` | `comparar` | Interruptores: `LEGERE_COMPARAR_CONF`, `LEGERE_COMPARAR_RATIO` y `LEGERE_COMPARAR_MAX_TOKENS`; `LEGERE_COMPARAR_TINTA` (razón de tinta), `LEGERE_COMPARAR_IMAGENES`… |
| `LEGERE_COMPARAR_IMAGENES_MAX` | `MAX_PALABRAS_IMAGEN` | `comparar` | Interruptores: `LEGERE_COMPARAR_CONF`, `LEGERE_COMPARAR_RATIO` y `LEGERE_COMPARAR_MAX_TOKENS`; `LEGERE_COMPARAR_TINTA` (razón de tinta), `LEGERE_COMPARAR_IMAGENES`… |
| `LEGERE_COMPARAR_MAX_TOKENS` | `MAX_TOKENS` | `comparar` | Interruptores: `LEGERE_COMPARAR_CONF`, `LEGERE_COMPARAR_RATIO` y `LEGERE_COMPARAR_MAX_TOKENS`; `LEGERE_COMPARAR_TINTA` (razón de tinta), `LEGERE_COMPARAR_IMAGENES`… |
| `LEGERE_COMPARAR_RATIO` | `RATIO_RUIDO` | `comparar` | Interruptores: `LEGERE_COMPARAR_CONF`, `LEGERE_COMPARAR_RATIO` y `LEGERE_COMPARAR_MAX_TOKENS`; `LEGERE_COMPARAR_TINTA` (razón de tinta), `LEGERE_COMPARAR_IMAGENES`… |
| `LEGERE_COMPARAR_REGISTRO` | `1.0` | `comparar` | Escaneo de la página llevado al marco de la capa nativa (afín global por ECC); el escaneo tal cual si el registro no converge o sale absurdo, o si… |
| `LEGERE_COMPARAR_TINTA` | `TINTA_RAZON` | `comparar` | Interruptores: `LEGERE_COMPARAR_CONF`, `LEGERE_COMPARAR_RATIO` y `LEGERE_COMPARAR_MAX_TOKENS`; `LEGERE_COMPARAR_TINTA` (razón de tinta), `LEGERE_COMPARAR_IMAGENES`… |
| `LEGERE_COMPUERTA_PAPEL` | `True` | `recibo_auto` | `LEGERE_COMPUERTA_PAPEL=0` devuelve la compuerta a correr la detección también en hojas Carta/A4. |
| `LEGERE_CV2_HILOS_SOLO` | `0` | `api` | (doc) OPT-IN: hilos de OpenCV mientras hay UNA sola página en vuelo (p. ej. `8`); con varias páginas se usa `Perfil.cv2_hilos`. Medido (cv2gris, con carga)… |
| `LEGERE_DECONV_LINEAS_MAX` | `DECONV_LINEAS_MAX` | `api` | (doc) No se intenta si la primera pasada leyó más líneas que esto (la deconvolución relee la página); `0` quita el tope |
| `LEGERE_DECONV_MAX_PIXELES` | `MAX_PIXELES` | `pre.deconvolucion` | (doc) Tope de píxeles de la imagen a deconvolver (memoria ≈ 100 B/px); una más grande se devuelve sin tocar (`deconv_omitida=tamano`) |
| `LEGERE_DECONV_TIEMPO_S` | `TIEMPO_MAX_S` | `pre.deconvolucion` | (doc) Plazo del juez de PSF: pasado, no refina y se queda con el mejor candidato visto (pasado 1.5×, no deconvuelve) |
| `LEGERE_DESCARGA` | `True` | `motores.descarga`, `servicio.trabajador` | ¿Se bajan solos los modelos que faltan? Sí, salvo `LEGERE_DESCARGA=0` (servidores sin internet). |
| `LEGERE_DESENFOQUE` | `0` | `pre.desenfoque`, `pre.juez_ocr` | Deshacer el desenfoque (foco o movimiento) del texto: PRIMER paso del preprocesado, opt-in `LEGERE_DESENFOQUE=1`. |
| `LEGERE_DET_DPI` | `150` † | `perfiles` | Overrides por variables de entorno (mandan sobre la tabla y sobre el tope, para depurar): `LEGERE_WORKERS`, `LEGERE_INTRA`, `LEGERE_BATCH`, `LEGERE_DET_LADO`… |
| `LEGERE_DET_LADO` | `según perfil` † | `perfiles` | Overrides por variables de entorno (mandan sobre la tabla y sobre el tope, para depurar): `LEGERE_WORKERS`, `LEGERE_INTRA`, `LEGERE_BATCH`, `LEGERE_DET_LADO`… |
| `LEGERE_DET_MEMO` | `1` | `motores.deteccion` | `LEGERE_DET_MEMO=0` apaga la memoria exacta del det (ablación de benchmark). |
| `LEGERE_DET_MODELO` | `det_v6_tiny` † | `api`, `perfiles` | (doc) Cambia el detector sin tocar código. Valor inválido: se ignora con aviso. |
| `LEGERE_DISPOSITIVO` | `auto` † | `perfiles` | (doc) Hardware de cómputo, ortogonal a `LEGERE_MOTOR`. `auto` usa GPU solo si hay un proveedor de ORT de GPU instalado (extra `[gpu]`); si no, CPU. Una GPU pedida pero… |
| `LEGERE_ESCALAR` | `1 en maximo (por regiones…` † | `perfiles` | Variable de entorno → campo BOOLEANO del Perfil (criterio común de `_entorno.booleano`). `LEGERE_ARENA` ACTIVA o DESACTIVA el arena de ORT (`enable_cpu_mem_arena`) sin… |
| `LEGERE_ESCALAR_BANDA` | `int(getattr(perfil, 'escalar_banda'…` | `api` | `(alto, solape)` en px de las franjas del detector de la escalada (`LEGERE_ESCALAR_BANDA` / `LEGERE_ESCALAR_BANDA_SOLAPE`); alto 0 = sin franjas (región entera). |
| `LEGERE_ESCALAR_BANDA_SOLAPE` | `192` | `api` | `(alto, solape)` en px de las franjas del detector de la escalada (`LEGERE_ESCALAR_BANDA` / `LEGERE_ESCALAR_BANDA_SOLAPE`); alto 0 = sin franjas (región entera). |
| `LEGERE_ESCALAR_COMPUERTA` | `solape en maximo…` † | `api` | `LEGERE_ESCALAR_COMPUERTA` / `LEGERE_ESCALAR_SOLAPE` mandan sobre el perfil; un valor inválido se ignora con aviso. |
| `LEGERE_ESCALAR_ELECCION` | `texto` † | `api` | `LEGERE_ESCALAR_ELECCION` manda sobre `perfil.escalar_eleccion`; un valor inválido se ignora con aviso. |
| `LEGERE_ESCALAR_LADO` | `0` | `api` | Lado de detección de la escalada fijado por `LEGERE_ESCALAR_LADO` (px; 0 = el de siempre: 1600 y lo que pida el DPI). |
| `LEGERE_ESCALAR_MODO` | `regiones en maximo; pagina…` † | `api` | `LEGERE_ESCALAR_MODO` manda sobre `perfil.escalar_modo`; un valor inválido se ignora con aviso. |
| `LEGERE_ESCALAR_SOLAPE` | `0.3` † | `api` | `solape`: escala si hay líneas flojas Y la fracción de líneas cuya caja pisa a otra es >= `LEGERE_ESCALAR_SOLAPE` (0.3). Medido… |
| `LEGERE_ESCALAR_UMBRAL` | `0.07` † | `api` | `LEGERE_ESCALAR` manda sobre `perfil.escalar` (ya aplicado por `perfiles`); `LEGERE_ESCALAR_UMBRAL` (0-1) sobre `perfil.escalar_umbral`. Nunca aplica a un perfil que ya… |
| `LEGERE_ESPACIOS` | `encendido (1)` † | `motores.espacios` | `LEGERE_ESPACIOS`: sin variable o `1` = umbral por defecto; `0`/`off` = apagado; un número > 0 = umbral propio. |
| `LEGERE_ESPACIO_SALIDAS` | `original` † | `salidas.geometria_palabras` | `LEGERE_ESPACIO_SALIDAS` lo fija si el llamador no lo pide. |
| `LEGERE_FACTOR_HUECO` | `FACTOR_HUECO` | `motores.recorte` | (doc) Hueco sin tinta (en altos del recorte) que parte una caja con `LEGERE_PARTIR_HUECOS=1`; solo para experimentos de umbral. |
| `LEGERE_FACTOR_UNION` | `FACTOR_UNION` | `motores.recorte` | (doc) Con `LEGERE_PARTIR_HUECOS=1`, las piezas separadas por menos de estos altos vuelven a ser una linea; con `1.0` los huecos mayores quedan como lineas propias (mejora… |
| `LEGERE_FIGURAS_UMBRAL` | `0.3` † | `api` | Umbral de confianza de las figuras del transcrito: `LEGERE_FIGURAS_UMBRAL`. |
| `LEGERE_FIGURA_ENTERA` | `apagado` † | `salidas.figuras_doc` | `LEGERE_FIGURA_ENTERA`: `0` la apaga, `1` la enciende; sin variable manda `_ENTERA_DEFECTO`. |
| `LEGERE_FIGURA_ENTERA_ANCLA` | `True` | `salidas.maqueta` | `LEGERE_FIGURA_ENTERA_ANCLA=0` deja la figura entera en el flujo (decima vuelta: por defecto va anclada a la pagina). |
| `LEGERE_FIGURA_ENTERA_BORDE` | `encendido` † | `salidas.figuras_doc` | `LEGERE_FIGURA_ENTERA_BORDE=0` apaga el recorte del texto firme alejado de lo gráfico. |
| `LEGERE_FIGURA_ENTERA_CORTES` | `encendido` † | `salidas.figuras_doc` | `LEGERE_FIGURA_ENTERA_CORTES=0` apaga el barrido final de renglones cortados por el borde de la figura entera. |
| `LEGERE_FIGURA_ENTERA_CRUCE` | `recortar` † | `salidas.figuras_doc` | `LEGERE_FIGURA_ENTERA_CRUCE`: `recortar` (defecto) quita de la figura entera el borde que corta un renglón firme; `abandonar` suelta la figura (sale como con… |
| `LEGERE_FIGURA_ENTERA_FIRMAS` | `fuerte` † | `salidas.figuras_doc` | `LEGERE_FIGURA_ENTERA_FIRMAS`: `fuerte` (defecto) suelta la figura entera que se traga una firma o un sello con prueba firme (tinta de color, trazo suelto o región… |
| `LEGERE_FIGURA_ENTERA_FLUJO` | `True` | `salidas.word` | `LEGERE_FIGURA_ENTERA_FLUJO=0` devuelve la figura entera a la posición absoluta en la página (vueltas 4-13). |
| `LEGERE_FIGURA_ENTERA_MEMBRETE` | `False` | `salidas.figuras_doc` | `LEGERE_FIGURA_ENTERA_MEMBRETE=1` enciende la salida del texto firme junto al logo (membrete) del recorte. Apagada por defecto: medida a 1 altura de palabra saca… |
| `LEGERE_FIGURA_ENTERA_PARRAFOS` | `encendido` † | `salidas.figuras_doc` | `LEGERE_FIGURA_ENTERA_PARRAFOS=0` apaga el recorte de párrafos del borde de la figura entera. |
| `LEGERE_FIGURA_ENTERA_PIES` | `encendido` † | `salidas.figuras_doc` | `LEGERE_FIGURA_ENTERA_PIES=0` apaga la salida del pie de figura del recorte. |
| `LEGERE_FIGURA_ENTERA_REGLAS` | `encendido` † | `salidas.figuras_doc` | `LEGERE_FIGURA_ENTERA_REGLAS=0` apaga la compuerta de rejilla de reglas (tabla de formulario con celdas vacias). |
| `LEGERE_FIGURA_ENTERA_REJILLA` | `encendido` † | `salidas.figuras_doc` | `LEGERE_FIGURA_ENTERA_REJILLA=0` apaga la compuerta de rejilla (tabla) de la figura entera. |
| `LEGERE_FIGURA_ENTERA_RODEO` | `True` | `salidas.word` | `LEGERE_FIGURA_ENTERA_RODEO=0` devuelve la figura entera a «detras del texto, sin ajuste» (vuelta 11). |
| `LEGERE_FIGURA_ENTERA_TABLA` | `encendido` † | `salidas.figuras_doc` | `LEGERE_FIGURA_ENTERA_TABLA=0` apaga la compuerta de tabla de la figura entera (texto tabular, region `table`). |
| `LEGERE_FIGURA_ENTERA_TEXTO` | `encendido` † | `salidas.figuras_doc` | `LEGERE_FIGURA_ENTERA_TEXTO=0` apaga la compuerta de tinta-de-texto de la figura entera. |
| `LEGERE_FIRMAS_VISUALES` | `False` | `firmado` | Opt-in (`Legere(firmas_visuales=True)` o `LEGERE_FIRMAS_VISUALES=1`): cuesta el análisis de figuras por página (ver `docs/DISENO.md`). Un fallo nunca tumba la página. |
| `LEGERE_FNET_BUCLE` | `(vacío)` † | `formulas.formulanet` | "1": usar el grafo original con el Loop (sin lotes dinámicos) |
| `LEGERE_FOLIACION` | `True` | `foliacion` | `LEGERE_FOLIACION=0` lo apaga. |
| `LEGERE_FOLIO_PALABRAS` | `vacío` † | `foliacion` | `palabras` explícitas, o las de `PALABRAS_FOLIO` más `LEGERE_FOLIO_PALABRAS` (coma). |
| `LEGERE_FONDO_OSCURO` | `False` | `salidas.tablas_doc` | Opt-in: `LEGERE_FONDO_OSCURO=1` lo enciende (la verificación no halló ningún verdadero positivo y sí daño en la única página donde actuó). |
| `LEGERE_FORMAS` | `True` | `motores.formas` | `LEGERE_FORMAS_LETRAS=0` apaga solo esta ampliación. * **«$» entre dos letras** es una «S» (decisión marginal del reconocedor entre los dos glifos). |
| `LEGERE_FORMAS_LETRAS` | `True` | `motores.formas` | `LEGERE_FORMAS_LETRAS=0` apaga solo esta ampliación. * **«$» entre dos letras** es una «S» (decisión marginal del reconocedor entre los dos glifos). |
| `LEGERE_FORMULAS` | `apagado` † | `api` | Interruptor de fórmulas: `LEGERE_FORMULAS` manda sobre el parámetro (como `_tablas_activas`). |
| `LEGERE_FORMULAS_LAYOUT` | `auto` † | `formulas` | (doc) Layout que localiza las fórmulas en bloque. `auto`: PP-DocLayout-S de compuerta (barato; sin ninguna `formula` >= 0.1 no hace más) y, si hay, PP-DocLayoutV3… |
| `LEGERE_FORMULAS_MODELO` | `pix2text` † | `formulas` | `pix2text` (defecto) o `formulanet_s\|m\|l`: el argumento manda sobre `LEGERE_FORMULAS_MODELO`. |
| `LEGERE_FOTO` | `encendido` † | `pre.foto` | - `LEGERE_FOTO=0` apaga la detección (y con ella todo lo de este módulo). - `LEGERE_FOTO_PERSPECTIVA=1` ACTIVA la homografía clásica por cuadrilátero (opt-in: medida… |
| `LEGERE_FOTOMETRIA_RESCATE` | `False` | `api` | `LEGERE_FOTOMETRIA_RESCATE=1` enciende el rescate fotométrico (`pre.rescate`); sin variable queda apagado. |
| `LEGERE_FOTO_CURVATURA` | `encendido` † | `pre.foto` | - `LEGERE_FOTO_CURVATURA=0` apaga el desabombado con UVDoc. - `LEGERE_FOTO_SOMBRAS=1` ACTIVA la normalización de iluminación (opt-in: sin efecto sobre UVDoc en… |
| `LEGERE_FOTO_DOBLE` | `apagado` † | `api` | `LEGERE_FOTO_DOBLE`: `1` en todas las fotos; `color` solo cuando la página entró al camino de foto por el fondo de color (evidencia débil, `diag["foto_solo_color"]`)… |
| `LEGERE_FOTO_FONDO_COLOR` | `apagado` † | `pre.foto` | OPT-IN: apagada por defecto (`inf`: un anillo oscuro sigue siendo «marco de escáner»); `LEGERE_FOTO_FONDO_COLOR=1` usa `SAT_FONDO_OSCURO` y un número > 1 es el umbral.… |
| `LEGERE_FOTO_FONDO_LISO` | `False` | `pre.foto` | `LEGERE_FOTO_FONDO_LISO=1` enciende la segmentación por distancia al fondo liso; por omisión, GrabCut. Opt-in: en fotos reales casi no actúa (la puerta del anillo liso… |
| `LEGERE_FOTO_GUARDA` | `apagado` † | `api` | Guarda por renglón de la foto corregida: `LEGERE_FOTO_GUARDA` `0` apagada, `1` encendida (ver `_lineas_dudosas_foto`). Solo corre dentro de la segunda lectura… |
| `LEGERE_FOTO_IMAGEN_BLANCO` | `True` | `salidas.pdf_transcrito` | `LEGERE_FOTO_IMAGEN_BLANCO=local` estima ademas el papel local por dilatacion (ΔE 1.9: no mejora). |
| `LEGERE_FOTO_IMAGEN_BLOQUES` | `True` | `salidas.pdf_transcrito` | (doc) Con `LEGERE_FOTO_IMAGEN_CONF` activo: los renglones contiguos que se dejan como recorte de la imagen forman UN bloque (sin franjas entre tiras); `0` deja cada renglón… |
| `LEGERE_FOTO_IMAGEN_CONF` | `apagado` † | `salidas.pdf_transcrito` | (doc) PDF transcrito de una FOTO: el renglon con confianza < umbral (o una raya de simbolos `====` con confianza < 0.97) se deja como recorte de la imagen corregida, en su… |
| `LEGERE_FOTO_IMAGEN_VECINAS` | `apagado` † | `salidas.pdf_transcrito` | `LEGERE_FOTO_IMAGEN_VECINAS=semilla:tope` (p. ej. `0.88:0.93`; sin fijar o `0`: apagado): la letra a mano viene en bloques; un renglon con confianza < `tope` pegado a… |
| `LEGERE_FOTO_ISLITAS` | `True` | `salidas.pdf_transcrito` | (doc) Con las reglas de imagen de fotos: un trozo corto (<= 3 caracteres o < 1.5 alturas de ancho) dentro de un renglon tecleado no va solo a imagen; o va todo el renglon… |
| `LEGERE_FOTO_PAD` | `False` | `pre.foto` | OPT-IN (`LEGERE_FOTO_PAD=1`): pierde en SmartDoc (colorpad +0.0234 [+0.0029, +0.0490]) y gana poco en tickets. |
| `LEGERE_FOTO_PERSPECTIVA` | `False` | `pre.foto` | Orden: UVDoc (perspectiva + curvatura); la homografía clásica solo con `LEGERE_FOTO_PERSPECTIVA=1` y sin modelo; luego iluminación (solo si hubo corrección geométrica y… |
| `LEGERE_FOTO_RELECTURA` | `False` | `api`, `salidas.pdf_transcrito` | 9b. Relectura de las fotos (opt-in `LEGERE_FOTO_RELECTURA`): estabilidad de cada renglón dudoso ante variantes baratas del recorte; el escritor del PDF transcrito deja… |
| `LEGERE_FOTO_SOMBRAS` | `apagado` † | `pre.foto` | Orden: UVDoc (perspectiva + curvatura); la homografía clásica solo con `LEGERE_FOTO_PERSPECTIVA=1` y sin modelo; luego iluminación (solo si hubo corrección geométrica y… |
| `LEGERE_FOTO_UVDOC_ESCALA` | `apagado` † | `pre.foto` | (doc) Tras UVDoc, devuelve la página a la densidad de píxeles de la foto: `1` al tamaño del cuadrilátero detectado, `2` a la raíz de la ocupación. Opt-in: el cuadrilátero… |
| `LEGERE_FOTO_VALIDAR` | `encendido` † | `pre.foto` | (doc) `0` apaga la validación del cuadrilátero de foto: se descarta (`foto=False`, `foto_descartada`) si el color exacto del anillo domina también el interior (fondo de color… |
| `LEGERE_FOTO_VALIDAR2` | `_VALIDAR2_DEFECTO != '0'` | `pre.foto` | `LEGERE_FOTO_VALIDAR2=0` las apaga. |
| `LEGERE_FOTO_VINETA` | `encendido` † | `pre.foto` | ¿La «página» segmentada es el claro de un viñeteo y no una hoja sobre un fondo? Apagable con `LEGERE_FOTO_VINETA=0`. `LEGERE_FOTO_VINETA_PERFIL=0` quita la segunda… |
| `LEGERE_FOTO_VINETA_PERFIL` | `encendido` † | `pre.foto` | `LEGERE_FOTO_VINETA_PERFIL=0` quita la segunda señal (perfil radial) y deja solo la compuerta de forma/borde. |
| `LEGERE_FUENTES` | `False` | `salidas.fuentes_id` | `LEGERE_FUENTES=1` enciende la identificacion (opt-in: no paso la compuerta); sin paquete instalado no actua. |
| `LEGERE_FUENTES_DIR` | `<LEGERE_MODELOS o…` † | `motores.descarga` | Carpeta del paquete de fuentes: `LEGERE_FUENTES_DIR` o `<modelos>/fuentes`. |
| `LEGERE_FUENTES_PDFA` | `(vacío)` † | `salidas.pdfa_fuentes` | Las carpetas de búsqueda se amplían con la variable `LEGERE_FUENTES_PDFA` (rutas separadas por `os.pathsep`). |
| `LEGERE_GAMMA_OSCURECE` | `False` | `pre.recetas` | Kill-switch `LEGERE_GAMMA_OSCURECE=1`: devuelve la gamma que oscurece. |
| `LEGERE_GIRO_CONTRA0` | `apagado (opt-in)` † | `motores.giro` | `LEGERE_GIRO_CONTRA0`: `1` compara los giros laterales (90/270) con la página sin girar; `2` también el 180. |
| `LEGERE_GIRO_ESCASAS` | `True` | `motores.giro` | (doc) `0` apaga la orientación por lectura en 4 hipótesis de las páginas escasas (cobertura de tinta <= 0.10: portada con una línea, pie con número, sello, firma, tabla… |
| `LEGERE_GIRO_MASA` | `True` | `motores.giro` | (doc) `0` apaga la compuerta de masa de texto del giro lateral de página (no girar 90/270 si la orientación actual tiene mucho más texto en línea; rescate de páginas… |
| `LEGERE_GIRO_PISO_ESCASAS` | `0.0` | `motores.giro` | Confianza media por carácter mínima de la hipótesis ganadora (`LEGERE_GIRO_PISO_ESCASAS`; sin fijar o 0, apagada). |
| `LEGERE_GIRO_VERIFICADO` | `True` | `motores.giro` | `LEGERE_GIRO_VERIFICADO=0` lo apaga (se confía en el clasificador). |
| `LEGERE_GIRO_VOTO` | `False` | `motores.giro` | `LEGERE_GIRO_VOTO=1` enciende el descarte previo por voto del clasificador de línea (solo giros de 180). |
| `LEGERE_GRAFICOS` | `apagado` † | `api` | `LEGERE_GRAFICOS` manda sobre el parámetro (`0` apaga, `hibrido` el híbrido, cualquier otro valor F2). |
| `LEGERE_GRAFICOS_ANCLAJE` | `0.5` † | `api` | Puerta de anclaje del modo híbrido (`LEGERE_GRAFICOS_ANCLAJE`): `0` la apaga (devuelve `None`); un número en (0, 1] cambia la fracción mínima de etiquetas ancladas… |
| `LEGERE_GRAFICOS_SEGUNDOS` | `120` † | `api` | Tope de tiempo por gráfico del modelo: `LEGERE_GRAFICOS_SEGUNDOS` (default 120 s). |
| `LEGERE_GRAFO` | `sin fijar (activo)` † | `motores.grafo` | (doc) `0` desactiva la cirugía del grafo ONNX (`motores/grafo.py`): sin ella el ONNX verificado se carga tal cual. Activa, pliega los bloques afines `a*x+b` y sesgos de… |
| `LEGERE_GRAFO_CT` | `sin fijar (activo)` † | `motores.grafo` | (doc) `0` deja sin reescribir los `ConvTranspose` k=2 s=2 de la cabeza del detector (con la cirugía activa se convierten en `Conv` 1x1 + `DepthToSpace`, exacto salvo… |
| `LEGERE_GRAFO_V3` | `sin fijar (activo)` † | `motores.grafo` | (doc) `0` deja PP-DocLayoutV3 con su bloque original de «caja de la máscara» (con la cirugía activa se reduce a un `ReduceMax` sobre los logits y se quita la salida de… |
| `LEGERE_HEIC` | `True` | `ingesta.imagenes` | HEIC es un extra opcional: requiere `pillow-heif` y `LEGERE_HEIC` distinta de 0. |
| `LEGERE_IDIOMA_AUTO` | `True` | `idioma_auto` | `LEGERE_IDIOMA_AUTO=0` lo apaga; `=1` lo fuerza. |
| `LEGERE_INDICES_CELDAS` | `False` | `salidas.tablas_doc` | opt-in: sobre OCR dudoso da falsos (docs/CONFIGURACION.md) |
| `LEGERE_INT8` | `sin fijar (FP32)` † | `perfiles` | Política vigente: INT8 SOLO con `LEGERE_INT8=1` explícito (opt-in). La auto-activación por VNNI+artefacto quedó RETIRADA: medida en la máquina de pruebas (Ryzen 9… |
| `LEGERE_INTRA` | `según perfil` † | `perfiles` | Overrides por variables de entorno (mandan sobre la tabla y sobre el tope, para depurar): `LEGERE_WORKERS`, `LEGERE_INTRA`, `LEGERE_BATCH`, `LEGERE_DET_LADO`… |
| `LEGERE_INVERTIDO` | `apagado` † | `motores.recorte` | `LEGERE_INVERTIDO`: sin fijar o `0` = apagado (defecto); `1` invierte los renglones de fondo oscuro antes del reconocedor; `2` lee las dos polaridades de los dudosos y… |
| `LEGERE_JPEG` | `True` | `pre.jpeg` | Por DEFECTO ENCENDIDO (verificación independiente del 28-oct, `VERIFICACION-jpeg-oct28.md`); `LEGERE_JPEG=0` lo apaga. |
| `LEGERE_JPEG_MODO` | `borde` | `pre.jpeg` | (doc) Con el desbloqueo JPEG activo: tipo de desbloqueo. `borde` suaviza solo las discontinuidades de las fronteras 8x8 (no el interior: respeta la letra fina); `g:S` es el… |
| `LEGERE_JPEG_PRE` | `True` | `pre.jpeg` | Experimental (`LEGERE_JPEG_PRE=0`): en la página bloqueada se salta la corrección de recetas. |
| `LEGERE_JPEG_REC2` | `apagado` † | `pre.jpeg` | Lectura escalonada (`LEGERE_JPEG_REC2`): `None` = apagada; `(margen, tau)`: el medium relee los renglones con confianza < `tau` y reemplaza si su confianza + `margen`… |
| `LEGERE_JPEG_UMBRAL` | `3.0` † | `pre.jpeg` | (doc) Con el desbloqueo JPEG activo: blocosidad sobre la que se desbloquea. Bajarlo (1.85) mejora j12/j16 pero empeora `c225` del banco de 132 (blocosidad 2.5-2.9, ya limpio). |
| `LEGERE_LM` | `sin LM` † | `api`, `perfiles` | Un LM pedido explícitamente (`lm_ruta=` o `LEGERE_LM`) debe existir. |
| `LEGERE_LOTE_ANEXO` | `anexo,anexos,apendice,apend…` † | `segmentacion` | Interruptores: `LEGERE_LOTE_UMBRAL`, `LEGERE_LOTE_DPI` y `LEGERE_LOTE_SENALES_OFF` (grupos separados por coma, para ablaciones), `LEGERE_LOTE_ANEXO`… |
| `LEGERE_LOTE_APERTURAS` | `asunto,senor,senores,senora…` † | `segmentacion` | Interruptores: `LEGERE_LOTE_UMBRAL`, `LEGERE_LOTE_DPI` y `LEGERE_LOTE_SENALES_OFF` (grupos separados por coma, para ablaciones), `LEGERE_LOTE_ANEXO`… |
| `LEGERE_LOTE_DPI` | `DPI_RASGOS` | `segmentacion` | Interruptores: `LEGERE_LOTE_UMBRAL`, `LEGERE_LOTE_DPI` y `LEGERE_LOTE_SENALES_OFF` (grupos separados por coma, para ablaciones), `LEGERE_LOTE_ANEXO`… |
| `LEGERE_LOTE_PROPIO` | `True` | `motores.reconocimiento` | `LEGERE_LOTE_PROPIO=0` restaura el lienzo único por lote, ordenado por ratio, con el ancho del más ancho. |
| `LEGERE_LOTE_SENALES_OFF` | `vacío` † | `segmentacion` | Interruptores: `LEGERE_LOTE_UMBRAL`, `LEGERE_LOTE_DPI` y `LEGERE_LOTE_SENALES_OFF` (grupos separados por coma, para ablaciones), `LEGERE_LOTE_ANEXO`… |
| `LEGERE_LOTE_UMBRAL` | `0.5` † | `segmentacion` | Interruptores: `LEGERE_LOTE_UMBRAL`, `LEGERE_LOTE_DPI` y `LEGERE_LOTE_SENALES_OFF` (grupos separados por coma, para ablaciones), `LEGERE_LOTE_ANEXO`… |
| `LEGERE_MAX_BYTES` | `536870912 (512 MiB)` † | `limites` | `MAX_BYTES` `LEGERE_MAX_BYTES` 536_870_912 tamaño máximo del archivo de entrada en disco (512 MiB): un único helper barato antes de entregar el archivo a cualquier… |
| `LEGERE_MAX_CHARS_PAGINA` | `200000` † | `limites` | `MAX_CHARS_PAGINA` `LEGERE_MAX_CHARS_PAGINA` 200_000 caracteres de la capa de texto de UNA página PDF (`count_chars` de pdfium, ANTES de extraer): 1 M de caracteres en… |
| `LEGERE_MAX_CONTENIDO_PAGINA` | `33554432 (32 MiB)` † | `limites` | `MAX_CONTENIDO_PAGINA` `LEGERE_MAX_CONTENIDO_PAGINA` 32 MiB TRABAJO del contenido de UNA página PDF: bytes DESCOMPRIMIDOS de sus flujos, cada invocación de formulario… |
| `LEGERE_MAX_ESTRUCTURA` | `67108864 (64 MiB)` † | `limites` | `MAX_ESTRUCTURA` `LEGERE_MAX_ESTRUCTURA` 64 MiB Σ inflado de /ObjStm y /XRef de un PDF, medido ANTES de abrirlo (`ingesta.estructura`). Máximo real medido: 1.22 MB en… |
| `LEGERE_MAX_LADO_IMG` | `3200` † | `ingesta.imagenes`, `limites` | `escala_de_carga` decide el factor de reducción y el DPI de trabajo entero, y `reescalar` lo aplica con `INTER_AREA`; el tope se configura con `LEGERE_MAX_LADO_IMG` (0… |
| `LEGERE_MAX_PAGINAS` | `5000` † | `limites` | `MAX_PAGINAS` `LEGERE_MAX_PAGINAS` 5000 PDF/TIFF que declara millones de páginas o frames: tope del número de páginas iteradas. `MAX_PIXELES_PAGINA`… |
| `LEGERE_MAX_PIXELS` | `150000000` † | `legereocr`, `limites` | Defensa en profundidad: `OPENCV_IO_MAX_IMAGE_PIXELS` = `LEGERE_MAX_PIXELS`. |
| `LEGERE_MAX_PIXELS_DOC` | `0 (apagado)` † | `limites` | `MAX_PIXELES_DOC` `LEGERE_MAX_PIXELS_DOC` 0 (apagado) Σ px de TODAS las páginas del documento según las cabeceras (frames de TIFF; en PDF, el render de cada página… |
| `LEGERE_MAX_PIXELS_PAGINA` | `300000000` † | `limites` | `MAX_PIXELES_PAGINA` `LEGERE_MAX_PIXELS_PAGINA` 300_000_000 suma de px DECLARADOS de los objetos imagen de UNA página PDF. pdfium decodifica y cachea cada imagen al… |
| `LEGERE_MAX_RAZON_CONTENIDO` | `100` † | `limites` | `MAX_RAZON_CONTENIDO` `LEGERE_MAX_RAZON_CONTENIDO` 100 trabajo ACUMULADO del documento / bytes del archivo (piso: el tope de una página). Miles de páginas que comparten… |
| `LEGERE_MAX_SEGUNDOS` | `0 (apagado)` † | `limites`, `servicio.trabajador` | `MAX_SEGUNDOS` `LEGERE_MAX_SEGUNDOS` 0 (apagado) presupuesto de reloj por documento: vencido, no se procesan más páginas y el resultado sale PARCIAL con… |
| `LEGERE_MCP_IDIOMA` | `es` † | `servicio.mcp_stdio` | (doc) `en` lista las herramientas MCP (`tools/list`) en inglés y traduce las claves del resultado de `locate`; los nombres en inglés se aceptan en `tools/call` siempre. Ver… |
| `LEGERE_MCP_RAICES` | `obligatoria` † | `servicio.config` | Raíces permitidas del servidor MCP (argumentos o `LEGERE_MCP_RAICES`), ya resueltas. |
| `LEGERE_MD_REGIONES` | `True` | `api`, `cli` | Solo si el detector de tablas ya es V3 (o `LEGERE_MD_REGIONES=1`): la pasada de la red es la misma que ya corrió (caché compartido por página), así que no cuesta… |
| `LEGERE_MODELOS` | `busca ./modelos, luego…` † | `motores.descarga`, `perfiles`, `traduccion.modelos` | Carpetas donde se busca el modelo, en orden: $LEGERE_MODELOS, ./modelos, junto al paquete, caché del usuario. |
| `LEGERE_MONO_PASO` | `False` | `salidas.maqueta` | `LEGERE_MONO_PASO=1` enciende la detección de la monoespaciada por el paso de carácter sobre la imagen (opt-in). |
| `LEGERE_MOTOR` | `auto` † | `perfiles` | Overrides por variables de entorno (mandan sobre la tabla y sobre el tope, para depurar): `LEGERE_WORKERS`, `LEGERE_INTRA`, `LEGERE_BATCH`, `LEGERE_DET_LADO`… |
| `LEGERE_NATIVO_DESGUIONAR` | `True` | `api` | (doc) `0` deja las líneas de la capa nativa tal cual salen de pdfium; por defecto la palabra partida por guion de fin de renglón vuelve entera, como en las páginas OCR… |
| `LEGERE_NEGRITA_CELDAS` | `grosor de trazo frente al…` † | `salidas.tablas_doc` | (doc) Cómo se decide la negrita de las celdas de tabla del Word (`salidas/tablas_doc.py`). Por omisión, el GROSOR ABSOLUTO del trazo (`tallo / tamaño` de letra) de cada celda… |
| `LEGERE_NIVEL2` | `encendido` † | `api` | Interruptor del escalafón nivel 2: `LEGERE_NIVEL2` manda sobre el perfil. |
| `LEGERE_NIVEL2_LINEAS_MAX` | `NIVEL2_LINEAS_MAX` | `api` | (doc) Tope de TRABAJO del nivel 2: si la primera pasada leyó más líneas, el reintento se omite (`nivel2_omitido_por_trabajo`). Determinista: no depende de la carga del equipo… |
| `LEGERE_NIVEL2_TIEMPO_MAX_S` | `120` † | `api` | ¿La primera pasada agotó el presupuesto del nivel 2? `LEGERE_NIVEL2_TIEMPO_MAX_S` manda sobre `NIVEL2_TIEMPO_MAX_S`; 0 o negativo quita el plazo (resultado… |
| `LEGERE_NIVELES_CT_MAX` | `NIVELES_CT_MAX` | `pre.recetas` | `LEGERE_NIVELES_CT_MAX`: contraste de tinta (papel menos tinta, niveles de gris) desde el que los niveles por zona NO actúan. Con tinta ya legible (lavada de ~40… |
| `LEGERE_NIVELES_ZONA` | `2` | `pre.recetas` | `LEGERE_NIVELES_ZONA`: `2` (defecto) niveles por zona en lugar de CLAHE y gamma (tras el aplanado de fondo, que sigue igual); `3` también en lugar del aplanado; `1`… |
| `LEGERE_OCR_REGIONES` | `True` | `ingesta.pdf` | (doc) Página PDF con capa de texto e imágenes grandes (componentes de al menos 10 % de la página): tres salidas en vez de la binaria. Nativa pura (sin tinta de imagen sin… |
| `LEGERE_OCR_REGIONES_DESDE_OCR` | `False` | `ingesta.pdf` | (doc) Con `LEGERE_OCR_REGIONES` activo, deja que una página que la regla binaria mandaba a OCR completo pase a nativa + regiones. Apagado por defecto: en la verificación… |
| `LEGERE_ORDEN` | `auto` † | `post.orden_red` | `modo_orden(perfil)` resuelve `LEGERE_ORDEN` (`auto`/`red`/`heuristica`). La red siempre (`red`) sigue siendo opt-in: en el corpus GT de formularios parte los… |
| `LEGERE_ORDEN_CANAL` | `vacío` † | `post.orden_red` | Segunda señal del preselector: una calle vertical vacía entre dos bloques de líneas (columnas que la agrupación por centros no ve: anchos irregulares, revistas, fotos… |
| `LEGERE_ORDEN_LOMO` | `vacío` † | `post.orden` | Doble página (revista abierta, libro escaneado a dos páginas): un lomo central sin ninguna línea de texto que lo cruce. Cada mitad se lee entera antes de la otra; sin… |
| `LEGERE_ORDEN_REGIONES` | `False` | `api` | (doc) Opt-in. Cuando la pasada de PP-DocLayoutV3 ya corrió (`regiones=True`, `tablas=True`, fórmulas, gráficos: no cuesta inferencia), reordena `pagina.lineas` con sus… |
| `LEGERE_ORI_RESCATE` | `True` | `api` | (doc) `0` apaga el rescate de líneas de lectura directa floja (conf < 0.6) que textline_ori no propuso: se prueban volteadas y se aceptan solo con confianza >= 0.85 y margen… |
| `LEGERE_OV_CACHE` | `sin fijar (activa)` † | `motores.openvino_motor` | Caché de compilados en disco, FIRMADA** (`LEGERE_OV_CACHE=0` la apaga): compilar cuesta ~0.35 s por modelo en cada arranque. El blob exportado lo deserializa el plugin… |
| `LEGERE_OV_LIBERAR` | `sin fijar` † | `motores.openvino_motor` | `modo[:modelo,modelo]`: devuelve las activaciones con `release_memory()` |
| `LEGERE_OV_LOTE_POT2` | `sin fijar` † | `motores.openvino_motor` | redondea el lote (dim 0) a potencia de 2 con relleno de ceros (menos formas) |
| `LEGERE_OV_POOL` | `sin fijar` † | `motores.openvino_motor` | K peticiones compartidas por modelo en vez de una por hilo |
| `LEGERE_OV_PROPS` | `sin fijar` † | `motores.openvino_motor` | propiedades extra de compilación: `CLAVE=valor,CLAVE=valor` |
| `LEGERE_OV_SOLO_ORT` | `sin fijar (siempre…` † | `motores.sesiones` | (doc) Marcas ADICIONALES a las fijas: modelos cuyo nombre contenga la marca se quedan en ONNX Runtime aunque haya OpenVINO. PP-DocLayoutV3 ya va siempre en ORT (en OpenVINO… |
| `LEGERE_OV_STREAMS` | `sin fijar` † | `motores.openvino_motor` | medición: NUM_STREAMS explícito |
| `LEGERE_PAGINA_HILOS` | `intra_op del perfil` † | `api` | (doc) Con `LEGERE_MOTOR=pagina`, hilos de cada página cuando hay varias en vuelo (una página sola usa todos los trabajadores del motor). |
| `LEGERE_PAGINA_PRE` | `False` | `api` | `LEGERE_PAGINA_PRE=1` (con `LEGERE_MOTOR=pagina`): el preprocesado también va al motor nativo (escalón 2). |
| `LEGERE_PAPEL_CROMA` | `False` | `salidas.figuras_doc` | OPT-IN `LEGERE_PAPEL_CROMA=1` (color y luz del papel, y apertura contra brillos de la mesa; sin ella el papel se separa de la mesa solo por brillo). |
| `LEGERE_PAPEL_FUERA` | `False` | `api`, `pre.foto`, `salidas.pdf_transcrito` | OPT-IN: `LEGERE_PAPEL_FUERA=1`. |
| `LEGERE_PAPEL_MASCARA` | `True` | `api`, `pre.foto`, `salidas.pdf_transcrito` | (doc) Con `LEGERE_PAPEL_FUERA=1`, el papel sale de la correccion de foto (cuadrilatero pasado por la malla de UVDoc, en `diagnostico["foto_papel"]`); `0` vuelve al casco por… |
| `LEGERE_PARTIR_HUECOS` | `False` | `motores.recorte` | El tercero es opt-in (`LEGERE_PARTIR_HUECOS=1`): la verificación independiente (`benchmark/justificado/RESULTADOS.md`) midió que mejora XFUND y el texto justificado… |
| `LEGERE_PARTIR_REGLAS` | `encendido` † | `motores.recorte` | Kill-switches: `LEGERE_PARTIR_REGLAS=0` y `LEGERE_AJUSTE_VERTICAL=0`. El tercero es opt-in (`LEGERE_PARTIR_HUECOS=1`): la verificación independiente… |
| `LEGERE_PDF_INDICE` | `True` | `salidas.indice_pdf` | Activo por defecto; `LEGERE_PDF_INDICE=0` (o `indice=False`) lo apaga. |
| `LEGERE_PDF_INDICE_LAYOUT` | `False` | `salidas.indice_pdf` | Apagado por defecto (cuesta una pasada de la red de layout por página); `LEGERE_PDF_INDICE_LAYOUT=1` o `indice_layout=True` lo enciende. |
| `LEGERE_PDF_UNIFORME` | `True` | `salidas.pdf_transcrito` | `LEGERE_PDF_UNIFORME=0` apaga la regularidad tipográfica (anclas, negrita por grupo, banda de Tz, holguras). |
| `LEGERE_PLIEGUES` | `apagado` † | `api` | `LEGERE_PLIEGUES`: `1`/`columnas` rectifica columnas, `uvdoc` despliega con UVDoc; otro valor: apagado. |
| `LEGERE_PRE` | `True` | `api` | Interruptor del preprocesado condicional: `LEGERE_PRE=0` lo apaga. |
| `LEGERE_PRECARGA` | `False` | `api` | `LEGERE_PRECARGA=1` la pide; sin fijar, apagada. |
| `LEGERE_PROFILING` | `apagado` † | `motores.sesiones` | (doc) Si no está vacía, activa el profiling de ORT y usa su valor como prefijo del JSON de traza. Solo diagnóstico de rendimiento. |
| `LEGERE_PROPIO_DET` | `False` | `motores.deteccion` | `LEGERE_MOTOR=propio` + `LEGERE_PROPIO_DET=1` y el det es el v6 tiny (el único que el motor Tesela trae). |
| `LEGERE_PROPIO_RELLENO` | `lote` | `motores.reconocimiento` | (doc) Con `LEGERE_MOTOR=propio`, ancho del lienzo de cada línea del reconocedor. `lote` reproduce el relleno de ONNX Runtime (salida idéntica a ORT, CER 0.04733); `exacto`… |
| `LEGERE_PROPIO_TRABAJADORES` | `min(8, workers x intra_op)` † | `motores.sesiones` | Hilos del motor Tesela: `LEGERE_PROPIO_TRABAJADORES` o `min(8, workers x intra_op)` del perfil. |
| `LEGERE_RECIBO_AUTO` | `False` | `recibo_auto` | `LEGERE_RECIBO_AUTO=1` lo enciende; apagado por defecto (la ruta directa de abajo, en cambio, va encendida). `LEGERE_RECIBO_REC` cambia el reconocedor de apoyo. |
| `LEGERE_RECIBO_CONFIRMAR` | `True` | `recibo_auto` | `LEGERE_RECIBO_CONFIRMAR=0` apaga la confirmación por contenido de la ruta directa. |
| `LEGERE_RECIBO_DIRECTO` | `True` | `recibo_auto` | La ruta directa va ENCENDIDA por defecto; `LEGERE_RECIBO_DIRECTO=0` la apaga. Verificada de forma independiente (`benchmark/recibos/RESULTADOS-recibos3-oct23.md`… |
| `LEGERE_RECIBO_PRE` | `False` | `recibo_auto` | `LEGERE_RECIBO_PRE=1` restaura el camino anterior. |
| `LEGERE_RECIBO_REC` | `rec_v6_small` † | `recibo_auto` | `LEGERE_RECIBO_REC` cambia el reconocedor de apoyo. |
| `LEGERE_REC_CONC` | `2` † | `perfiles` | Variable de entorno → campo entero del Perfil que pisa (valor >= 1). |
| `LEGERE_REC_MODELO` | `rec_latin` † | `api`, `perfiles` | Idioma automático por página (CJK): solo si no se pidió idioma ni reconocedor; el hijo se crea al primer disparo. |
| `LEGERE_REC_PX_LOTE` | `3200` † | `motores.reconocimiento` | `LEGERE_REC_PX_LOTE` (entero >= 0; 0 = sin tope) o `min(PX_LOTE_MAX, PX_POR_HILO × hilos de la sesión)`. |
| `LEGERE_REESCALAR` | `encendido` † | `pre.reescalado` | Kill-switch: `LEGERE_REESCALAR=0`. Topes: lado largo `LEGERE_MAX_LADO_IMG` (o `ESCALA_MAX`) y `limites.max_pixeles()`; si el tope impide llegar al umbral, se amplía lo… |
| `LEGERE_REESCALA_DIAG` | `apagado` † | `pre.reescalado` | Re-diagnóstico (opt-in, `LEGERE_REESCALA_DIAG`): el diagnóstico se mide sobre la imagen diminuta, donde los glifos inflan `ruido` (mediana 3x3 sobre la página ya… |
| `LEGERE_REESCALA_MAX` | `4` † | `pre.reescalado` | `LEGERE_REESCALA_MAX` lo baja o sube (opt-in). Bajarlo a ×2 se probó y se REVIRTIÓ (oct-2026): la ganancia de olmOCR `long_tiny_text` a 150 dpi era del subconjunto… |
| `LEGERE_REGLA_CONTINUA` | `True` | `motores.recorte` | Una fila entintada >= 80 % solo es regla si su tinta es CONTINUA (`LEGERE_REGLA_CONTINUA=0` restaura el criterio anterior: toda fila con >= 80 % cuenta). Texto en… |
| `LEGERE_RELACIONES` | `encendido` † | `api` | Interruptor de la capa relacional: `LEGERE_RELACIONES` manda sobre el parámetro. |
| `LEGERE_REOCR` | `encendido` † | `api` | Interruptor del re-OCR selectivo: `LEGERE_REOCR` manda sobre el perfil. |
| `LEGERE_RESCATE_FILTRO` | `True` | `api` | (doc) `0` apaga el filtro del rescate: no relee volteadas las líneas largas (ratio >= 8) con probabilidad 180 de textline_ori < 0.25 (`benchmark/RESULTADOS-RELECTURA.md`). |
| `LEGERE_RESCATE_LINEAS_MAX` | `RESCATE_LINEAS_MAX` | `api` | (doc) Igual para el rescate fotométrico (lee hasta 5 recetas más). |
| `LEGERE_RESCATE_SONDEO` | `True` | `api` | El rescate fotométrico lee solo las recetas que el sondeo (detección reducida) prefiere; `LEGERE_RESCATE_SONDEO=0` lee las 5. |
| `LEGERE_REUNIR_HUECOS` | `True` | `motores.recorte` | Con el partido activo, las piezas se re-unen tras el reconocedor (`LEGERE_REUNIR_HUECOS=0` las deja sueltas). |
| `LEGERE_ROTULOS_FIRMA` | `vacío` † | `firmado` | Rótulos genéricos + `LEGERE_ROTULOS_FIRMA` + `extra` + los del dominio (`ROTULOS_FIRMA`). |
| `LEGERE_SELLOS` | `False` | `api`, `sellos` | sellos (texto en arco o recto) en diagnostico['sellos']; LEGERE_SELLOS=1 también |
| `LEGERE_SELLOS_TENUE` | `True` | `sellos` | Con `tenue` (por defecto; `LEGERE_SELLOS_TENUE=0` la apaga) una tercera pasada busca tinta desvaída de croma bajo: halla más sellos pálidos sin falsos significativos en… |
| `LEGERE_SEPARADORES` | `True` | `salidas.separadores` | `LEGERE_SEPARADORES=0` lo apaga. |
| `LEGERE_SERVICIO_APAGADO` | `30` | `servicio.config` | (doc) Segundos de gracia para los trabajos en curso al apagar; luego se matan. |
| `LEGERE_SERVICIO_COLA` | `32` | `servicio.config` | (doc) Trabajos en espera además de los que están en curso; llena, 429 con `Retry-After`. |
| `LEGERE_SERVICIO_CONEXIONES` | `64` | `servicio.config` | (doc) Conexiones simultáneas; más, 503. |
| `LEGERE_SERVICIO_GRACIA_CANCELAR` | `5` | `servicio.config` | (doc) Segundos que se espera a que un trabajo cancelado en curso (`DELETE` o cliente síncrono que se desconecta) pare solo tras el aviso al trabajador, que así no se recarga… |
| `LEGERE_SERVICIO_HOST` | `127.0.0.1` † | `servicio.config` | (doc) Dirección de escucha; fuera de loopback exige token. |
| `LEGERE_SERVICIO_HOSTS` | `vacío` † | `servicio.config` | (doc) Valores extra admitidos en la cabecera `Host`, separados por coma (`*` = cualquiera); el resto recibe 421 (contra DNS rebinding). |
| `LEGERE_SERVICIO_LOG` | `WARNING` | `servicio.trabajador` | (doc) Nivel de log de los trabajadores (nunca registran contenido). |
| `LEGERE_SERVICIO_MAX_CUERPO_MB` | `64` | `servicio.config` | (doc) Tope del cuerpo de la petición (413) y del archivo que copia el MCP. |
| `LEGERE_SERVICIO_MAX_DISCO_MB` | `4096` | `servicio.config` | (doc) Tope de la carpeta temporal: se desalojan los resultados más viejos y, si no alcanza, 507. |
| `LEGERE_SERVICIO_MAX_GUARDADOS` | `10000` | `servicio.config` | (doc) Trabajos terminados (con resultado, fallidos o cancelados) guardados a la vez; al pasarse se expulsan los más viejos, nunca uno en cola o en curso. |
| `LEGERE_SERVICIO_MAX_GUARDADOS_CLIENTE` | `2000` | `servicio.config` | (doc) Lo mismo por cliente (IPv4 o /64): una ráfaga de un cliente expulsa primero lo suyo. |
| `LEGERE_SERVICIO_MAX_LOTE` | `32` | `servicio.config` | (doc) Documentos por lote (nunca más que la capacidad de la cola). |
| `LEGERE_SERVICIO_PLAZO` | `300` | `servicio.config` | (doc) Segundos de ejecución por trabajo; vencido, se mata el proceso (504) y arranca otro. Antes de eso el trabajador corta con `LEGERE_MAX_SEGUNDOS` al 80 % del plazo (si el… |
| `LEGERE_SERVICIO_PLAZO_CABECERAS` | `10` | `servicio.config` | (doc) Segundos para recibir las cabeceras completas; vencido, se cierra la conexión (contra slowloris); `0` = sin plazo. |
| `LEGERE_SERVICIO_PLAZO_SUBIDA` | `60` | `servicio.config` | (doc) Segundos para recibir el cuerpo completo (cliente lento: 408). |
| `LEGERE_SERVICIO_PUERTO` | `8765` | `servicio.config` | Configuración del servicio (`LEGERE_SERVICIO_PUERTO` y demás, `LEGERE_MCP_RAICES`). |
| `LEGERE_SERVICIO_RECICLAR_MB` | `3072` | `servicio.config` | (doc) Memoria privada tras un trabajo que dispara el reciclado; `0` = nunca. |
| `LEGERE_SERVICIO_RECICLAR_TRABAJOS` | `200` | `servicio.config` | (doc) Trabajos tras los que el proceso se recicla; `0` = nunca. |
| `LEGERE_SERVICIO_RETENCION` | `900` | `servicio.config` | (doc) Segundos que se guarda un resultado terminado. |
| `LEGERE_SERVICIO_SINC_PAGINAS` | `5` | `servicio.config` | (doc) Páginas máximas del modo síncrono (`/v1/sincrono/...`); más, 413. |
| `LEGERE_SERVICIO_TASA` | `300` | `servicio.config` | (doc) Peticiones por minuto y cliente (IP del socket); `0` = sin límite. |
| `LEGERE_SERVICIO_TMP` | `temporal del sistema` † | `servicio.config` | (doc) Carpeta base de `legere-servicio-*` (una por proceso, se borra al apagar; las de procesos muertos se borran al arrancar). |
| `LEGERE_SERVICIO_TOKEN` | `sin token` † | `servicio.config` | (doc) Token de acceso (`Authorization: Bearer ...`, 16 caracteres o más, comparación en tiempo constante). `/salud` no lo pide. |
| `LEGERE_SERVICIO_TOKEN_ARCHIVO` | `sin archivo` † | `servicio.config` | (doc) Archivo con el token (secreto de contenedor); manda sobre `LEGERE_SERVICIO_TOKEN`. |
| `LEGERE_SERVICIO_TOPE_MB` | `8192` | `servicio.config` | (doc) Tope DURO de memoria por trabajador (job object en Windows; en Linux rige el del contenedor). Pasarlo da 507 y reciclado; `0` = sin tope. |
| `LEGERE_SERVICIO_TRABAJADORES` | `1` | `servicio.config` | (doc) Procesos trabajadores, cada uno con sus modelos cargados. Con N > 1 los `workers` del perfil se reparten entre ellos (salvo `LEGERE_WORKERS` explícito). |
| `LEGERE_SKEW_PLIEGUE` | `False` | `pre.geometria` | Opt-in: se enciende con `LEGERE_SKEW_PLIEGUE=1` (apagado por defecto: 0 de 40 imágenes frescas cambian); sin rayas así devuelve el MISMO array. |
| `LEGERE_SOMBRA_DURA` | `1` | `pre.recetas` | `LEGERE_SOMBRA_DURA`: `1` (defecto) aplana con el mapa morfológico solo con borde duro de sombra profundo sobre texto (`pre/sombra_dura.py`, compuerta v2); `0` lo… |
| `LEGERE_SPINNING` | `0` † | `perfiles` | `LEGERE_SPINNING=1` lo activa (pool global de ORT compartido por todas las sesiones). `maximo` usa 3 workers x 8 hilos (con det_server: 2.53 vs 2.83 s/pág y 3.4 vs 7.3… |
| `LEGERE_SUELTOS_ALINEAR` | `False` | `salidas.pdf_transcrito` | (doc) PDF transcrito (opt-in; no pasó la verificación: perdió un renglón en GT 172 y agrandó el 8.7 % de las cantidades del sintético): un trozo corto (1-3 caracteres) cuyo… |
| `LEGERE_SVG_CAPAS` | `False` | `salidas._vectorial` | (doc) apagado |
| `LEGERE_SVG_MAX_BYTES` | `MAX_BYTES_PAGINA_DEFECTO` | `salidas._vectorial`, `salidas.pdf_vectorial`, `salidas.svg` | Tope de la página siguiente: el de `LEGERE_SVG_MAX_BYTES` sin pasar de lo que le queda al documento. |
| `LEGERE_SVG_MAX_BYTES_DOC` | `MAX_BYTES_DOC_DEFECTO` | `salidas._vectorial` | Bytes de salida vectorial de UN documento (`LEGERE_SVG_MAX_BYTES_DOC`; 0 = sin tope). |
| `LEGERE_SVG_MAX_CONTORNOS` | `MAX_CONTORNOS_DEFECTO` | `salidas._calco` | Topes con `LEGERE_SVG_MAX_CONTORNOS`, `LEGERE_SVG_MAX_CURVAS` y `LEGERE_SVG_MAX_SEGUNDOS`. |
| `LEGERE_SVG_MAX_CURVAS` | `MAX_CURVAS_DEFECTO` | `salidas._calco` | Topes con `LEGERE_SVG_MAX_CONTORNOS`, `LEGERE_SVG_MAX_CURVAS` y `LEGERE_SVG_MAX_SEGUNDOS`. |
| `LEGERE_SVG_MAX_SEGUNDOS` | `MAX_SEGUNDOS_DEFECTO` | `salidas._calco` | Topes con `LEGERE_SVG_MAX_CONTORNOS`, `LEGERE_SVG_MAX_CURVAS` y `LEGERE_SVG_MAX_SEGUNDOS`. |
| `LEGERE_SVG_NEUTRO` | `0 / 1 / número` † | `salidas._vectorial` | `LEGERE_SVG_NEUTRO`: sin fijar o `1` = umbrales medidos (por defecto); `0` = apagado; un número > 0 = otro `UMBRAL`. `None` = apagado explícito. |
| `LEGERE_TABLAS` | `apagado` † | `api` | Interruptor del nivel 3 (tablas): `LEGERE_TABLAS` manda sobre el parámetro. |
| `LEGERE_TABLAS_AJUSTE` | `True` | `tablas.consenso` | `LEGERE_TABLAS_AJUSTE=0` apaga el desempate por ajuste al OCR (vuelve a comparar calidades internas). |
| `LEGERE_TABLAS_BANDAS` | `14` † | `tablas.bandas` | `LEGERE_TABLAS_BANDAS`: `0` apaga; un entero = renglones por banda (defecto `BANDA_FILAS`); el umbral para partir es `LEGERE_TABLAS_BANDAS_MIN` (defecto `FILAS_MIN`).… |
| `LEGERE_TABLAS_BANDAS_ARBITRO` | `False` | `tablas.consenso` | `LEGERE_TABLAS_BANDAS_ARBITRO=1` (opt-in): si las bandas reemplazaron a la lectura entera y la rejilla de líneas coincide con las dimensiones de la ENTERA (no con las… |
| `LEGERE_TABLAS_BANDAS_DENSIDAD` | `DENSIDAD_MIN` | `tablas.bandas` | `LEGERE_TABLAS_BANDAS_DENSIDAD`: la lectura por bandas solo se acepta si conserva al menos esta fracción de celdas por fila de la lectura entera (partir pierde columnas… |
| `LEGERE_TABLAS_BANDAS_GANANCIA` | `GANANCIA_MIN` | `tablas.bandas` | `LEGERE_TABLAS_BANDAS_GANANCIA`: filas que las bandas deben AÑADIR a la lectura entera para aceptarse (defecto `GANANCIA_MIN` = 5; `0` = sin exigencia). Las bandas solo… |
| `LEGERE_TABLAS_BANDAS_MIN` | `FILAS_MIN` | `tablas.bandas` | `LEGERE_TABLAS_BANDAS`: `0` apaga; un entero = renglones por banda (defecto `BANDA_FILAS`); el umbral para partir es `LEGERE_TABLAS_BANDAS_MIN` (defecto `FILAS_MIN`).… |
| `LEGERE_TABLAS_BANDAS_PREVIA` | `True` | `tablas.bandas` | `LEGERE_TABLAS_BANDAS_PREVIA=0` apaga la compuerta previa de `cortes` (solo para medir su equivalencia). |
| `LEGERE_TABLAS_BANDAS_RAZON` | `RAZON_FILAS` | `tablas.bandas` | Compuerta: se parte solo si SLANet leyó menos de `razon` x renglones de texto (`LEGERE_TABLAS_BANDAS_RAZON`, defecto 1.0 = le faltan filas por leer). |
| `LEGERE_TABLAS_CAMPOS` | `False` | `salidas.tablas_doc` | `LEGERE_TABLAS_CAMPOS=1` conserva esas hojas. |
| `LEGERE_TABLAS_CONSENSO` | `1 (encendido)` † | `tablas.consenso` | `LEGERE_TABLAS_CONSENSO`: `0` lo apaga; sin valor (o `1`) está siempre encendido (defecto, el consenso fue la señal en documentos escaneados reales); `auto` (opt-in) lo… |
| `LEGERE_TABLAS_CONSENSO_MIN` | `0 (sin compuerta; opt-in)` † | `tablas.consenso` | `LEGERE_TABLAS_CONSENSO_MIN`: celdas físicas mínimas de la rejilla de líneas para que cuente como segunda opinión de una tabla que SLANet también vio (0 o sin valor =… |
| `LEGERE_TABLAS_ESTRUCTURA` | `auto en equilibrado y…` † | `tablas` | `LEGERE_TABLAS_ESTRUCTURA` manda; si no, el del perfil: `auto` en `equilibrado` y `maximo`, `slanet` en `minimo` y sin perfil. `tableformer` = TableFormer sobre ONNX… |
| `LEGERE_TABLAS_GIRO` | `True` | `tablas.lateral` | Kill-switch: `LEGERE_TABLAS_GIRO=0`. |
| `LEGERE_TABLAS_GRAFICOS` | `True` | `salidas.tablas_doc` | `LEGERE_TABLAS_GRAFICOS=0` lo apaga. |
| `LEGERE_TABLAS_HERMANAS` | `False` | `tablas` | `LEGERE_TABLAS_HERMANAS=1` (opt-in): rescata también la candidata débil que repite la huella de una tabla aceptada (mismo ancho y franja), aunque su rejilla no pase el… |
| `LEGERE_TABLAS_LAYOUT` | `v3 en equilibrado y…` † | `tablas` | Detector de región de tablas: `LEGERE_TABLAS_LAYOUT` manda; luego `layout` (lo pide quien llama); si no, el del perfil (`s` sin perfil). |
| `LEGERE_TABLAS_PARTIR_FILAS` | `True` | `tablas.filas` | `LEGERE_TABLAS_PARTIR_FILAS=0` lo apaga. |
| `LEGERE_TABLAS_RECORTE` | `True` | `tablas.consenso` | (doc) En una discrepancia entre SLANet y la rejilla de líneas reales, esta pierde si deja fuera de su caja una parte grande (>= 25 %) del texto de la región de SLANet y… |
| `LEGERE_TABLAS_REGLAS_FINAS` | `0 (apagado; opt-in)` † | `salidas.estructura_tabla` | `LEGERE_TABLAS_REGLAS_FINAS` (opt-in): 0 apagado; 1 suma a la tinta las reglas grises finas que el umbral global pierde; 2 y 3, variantes con filtros (ver `_tinta_fina`… |
| `LEGERE_TABLAS_TF_ESCANEO` | `perezoso` † | `tablas.seleccion` | (doc) Solo con `tf_auto`, para escaneos y fotos. `perezoso`: TableFormer primero (ahí cuesta menos que SLANeXt) y el defecto solo si TableFormer ajusta mal; `defecto`… |
| `LEGERE_TABLAS_TF_MARGEN` | `MARGEN` | `tablas.seleccion` | (doc) Solo con `tf_auto`. TableFormer gana a la rejilla del defecto si su ajuste a las palabras es al menos el del defecto más este margen (negativo = más favorable a… |
| `LEGERE_TABLAS_TF_REGLAS` | `MAX_REGLAS` | `tablas.seleccion` | (doc) Solo con `LEGERE_TABLAS_ESTRUCTURA=tf_auto`. Una tabla DIGITAL con a lo sumo estas reglas horizontales (estilo FinTabNet, sin rejilla) prueba TableFormer; con más, solo… |
| `LEGERE_TABLAS_TRES_REGLAS` | `True` | `salidas.estructura_tabla` | (doc) Tabla de tres reglas horizontales (arriba, bajo el encabezado, abajo) y sin reglas entre renglones ni columnas: el cuerpo salía como UNA celda ancha con todo el texto.… |
| `LEGERE_TABLAS_XL` | `wired` | `tablas` | SLANeXt wired/wireless según `LEGERE_TABLAS_XL` (`wired` \| `wireless` \| `cls`). |
| `LEGERE_TABLAS_XL_CELDAS` | `geometria` | `tablas` | Rejilla de SLANeXt con una caja por celda, según `LEGERE_TABLAS_XL_CELDAS`. |
| `LEGERE_TEXTO_OCULTO` | `apagado` † | `ingesta.pdf` | Kill-switch: LEGERE_TEXTO_OCULTO=1 conserva el texto invisible o diminuto. |
| `LEGERE_TF_INT8` | `0` † | `tablas.tableformer` | Partes en INT8 dinamico (opt-in `LEGERE_TF_INT8=paso`). Solo el paso del decodificador: en el encoder y en las cajas el INT8 degrada la secuencia y las cajas (medido en… |
| `LEGERE_TF_MAX_SEGUNDOS` | `MAX_SEGUNDOS_DEFECTO` | `tablas.tableformer` | Entrada hostil: tope de pasos por tamano de imagen y tope de tiempo por tabla (`LEGERE_TF_MAX_SEGUNDOS`); si se agota, se entrega la secuencia parcial truncada a una… |
| `LEGERE_TF_MODELOS` | `la de modelos` † | `tablas` | (doc) Carpeta de los ONNX de TableFormer (`tableformer_fast_{encoder,paso,bbox}.onnx` y `tableformer_fast.json`) si no están junto a los demás modelos. |
| `LEGERE_TIPOGRAFIA` | `True` | `salidas.tipografia` | `LEGERE_TIPOGRAFIA=0` apaga la tipografia estimada (estimadores anteriores; todo en Arial/Helvetica). |
| `LEGERE_TOPE_MISMA_FILA` | `False` | `salidas.pdf_transcrito` | (doc) PDF transcrito (opt-in): al acotar la letra de una línea por el interlineado, un trozo corto (≤ 3 caracteres) de su MISMA fila (el «1» de cantidad) no cuenta como… |
| `LEGERE_TRADUCCION_MAX_SEG` | `60` † | `traduccion.traductor` | (doc) Segundos de reloj por segmento en `traducir` (se comprueba dentro de la decodificación); vencido, el segmento queda con su texto original y el motivo `tiempo` en el… |
| `LEGERE_UNION_EXTRA` | `marcas,cabfuera,cabcol,colm…` † | `post.union_paginas` | ¿Está activa la variante `nombre` de la etapa 3? `LEGERE_UNION_EXTRA` (lista separada por comas; `ninguno` las apaga). |
| `LEGERE_UNION_MEJORAS` | `True` | `post.union_paginas` | `LEGERE_UNION_MEJORAS=0` las apaga. |
| `LEGERE_UNION_VETOS` | `digitos` † | `post.union_paginas` | ¿Está activo el veto `nombre`? `LEGERE_UNION_VETOS` (lista separada por comas; `ninguno` los apaga todos) manda sobre el valor por defecto, y `LEGERE_UNION_MEJORAS=0`… |
| `LEGERE_UVDOC` | `modelos/uvdoc.onnx` † | `pre.foto` | Orden: `LEGERE_UVDOC`, `modelos_dir` y las carpetas del resto de modelos ($LEGERE_MODELOS, ./modelos, junto al paquete). Sin estas últimas, una instalación con pip y… |
| `LEGERE_VERIFICAR_MODELOS` | `1` † | `motores.sesiones` | (doc) Verifica el sha256 de cada modelo al cargarlo. `0` lo desactiva (solo para conversiones propias legítimas). Una errata deja la verificación activa. |
| `LEGERE_VISTAS` | `apagado` † | `motores.vistas` | Receta activa según `LEGERE_VISTAS` (vacía = apagado). |
| `LEGERE_VISTAS_DELTA` | `DELTA_DEFECTO` | `motores.vistas` | Opt-in (apagado por defecto; ver el informe): `LEGERE_VISTAS` (`0`/vacío apaga; `1` = receta por defecto; o nombres separados por comas), `LEGERE_VISTAS_UMBRAL`… |
| `LEGERE_VISTAS_UMBRAL` | `UMBRAL_DEFECTO` | `motores.vistas` | Opt-in (apagado por defecto; ver el informe): `LEGERE_VISTAS` (`0`/vacío apaga; `1` = receta por defecto; o nombres separados por comas), `LEGERE_VISTAS_UMBRAL`… |
| `LEGERE_VISTA_DIGITAL` | `True` | `pre.digital` | `LEGERE_VISTA_DIGITAL=0` apaga la vista original de las páginas nacidas digitales (kill-switch). |
| `LEGERE_VISTA_FOTO` | `True` | `pre.vista` | `LEGERE_VISTA_FOTO=0` devuelve la imagen corregida del OCR tal cual (kill-switch). |
| `LEGERE_VISTA_MIXTA` | `True` | `pre.digital` | `LEGERE_VISTA_MIXTA=0` apaga el recuadro de vista corregida sobre escaneos oscuros pegados en una página digital. |
| `LEGERE_VISTA_RELLENOS` | `0` | `pre.rellenos` | `LEGERE_VISTA_RELLENOS`: `0` apaga los rellenos planos del original en la vista; por omisión APAGADA (opt-in: `1`). |
| `LEGERE_VISTA_SEGURA` | `0` | `pre.recetas` | `LEGERE_VISTA_SEGURA`: `0` apaga la guarda de color de la vista (`mejorar`, PDF presentable); por omisión APAGADA (opt-in: `1`). |
| `LEGERE_VISTA_SUAVE` | `0` | `pre.recetas` | `LEGERE_VISTA_SUAVE`: `0` apaga la vista suave (queda la guarda por píxel de `vista_color_segura`); por omisión APAGADA (opt-in: `1`). |
| `LEGERE_VLM` | `apagado` † | `consenso.vlm` | URL efectiva: el parámetro si es texto, si no `LEGERE_VLM`. `None`/`False`/`""`/`"0"` = apagado. |
| `LEGERE_VLM_MAX` | `8` † | `consenso.vlm` | Presupuesto de recortes por página: parámetro, si no `LEGERE_VLM_MAX`, si no `MAX_RECORTES`. |
| `LEGERE_WORKERS` | `según perfil` † | `perfiles`, `servicio.trabajador` | Overrides por variables de entorno (mandan sobre la tabla y sobre el tope, para depurar): `LEGERE_WORKERS`, `LEGERE_INTRA`, `LEGERE_BATCH`, `LEGERE_DET_LADO`… |

Sin explicación en el código (solo la tiene `docs/CONFIGURACION.md`): 77. Sin ninguna explicación: 0.

Variables sin comentario ni docstring que las explique en el código (a documentar ahí):

- `LEGERE_ARENA_DET`
- `LEGERE_BEAM_DIGITOS`
- `LEGERE_CASILLAS_V2`
- `LEGERE_CODIGOS_MAX`
- `LEGERE_CODIGOS_MAX_TEXTO`
- `LEGERE_CV2_HILOS_SOLO`
- `LEGERE_DECONV_LINEAS_MAX`
- `LEGERE_DECONV_MAX_PIXELES`
- `LEGERE_DECONV_TIEMPO_S`
- `LEGERE_DET_MODELO`
- `LEGERE_DISPOSITIVO`
- `LEGERE_FACTOR_HUECO`
- `LEGERE_FACTOR_UNION`
- `LEGERE_FORMULAS_LAYOUT`
- `LEGERE_FOTO_IMAGEN_BLOQUES`
- `LEGERE_FOTO_IMAGEN_CONF`
- `LEGERE_FOTO_ISLITAS`
- `LEGERE_FOTO_UVDOC_ESCALA`
- `LEGERE_FOTO_VALIDAR`
- `LEGERE_GIRO_ESCASAS`
- `LEGERE_GIRO_MASA`
- `LEGERE_GRAFO`
- `LEGERE_GRAFO_CT`
- `LEGERE_GRAFO_V3`
- `LEGERE_JPEG_MODO`
- `LEGERE_JPEG_UMBRAL`
- `LEGERE_MCP_IDIOMA`
- `LEGERE_NATIVO_DESGUIONAR`
- `LEGERE_NEGRITA_CELDAS`
- `LEGERE_NIVEL2_LINEAS_MAX`
- `LEGERE_OCR_REGIONES`
- `LEGERE_OCR_REGIONES_DESDE_OCR`
- `LEGERE_ORDEN_REGIONES`
- `LEGERE_ORI_RESCATE`
- `LEGERE_OV_SOLO_ORT`
- `LEGERE_PAGINA_HILOS`
- `LEGERE_PAPEL_MASCARA`
- `LEGERE_PROFILING`
- `LEGERE_PROPIO_RELLENO`
- `LEGERE_RESCATE_FILTRO`
- `LEGERE_RESCATE_LINEAS_MAX`
- `LEGERE_SERVICIO_APAGADO`
- `LEGERE_SERVICIO_COLA`
- `LEGERE_SERVICIO_CONEXIONES`
- `LEGERE_SERVICIO_GRACIA_CANCELAR`
- `LEGERE_SERVICIO_HOST`
- `LEGERE_SERVICIO_HOSTS`
- `LEGERE_SERVICIO_LOG`
- `LEGERE_SERVICIO_MAX_CUERPO_MB`
- `LEGERE_SERVICIO_MAX_DISCO_MB`
- `LEGERE_SERVICIO_MAX_GUARDADOS`
- `LEGERE_SERVICIO_MAX_GUARDADOS_CLIENTE`
- `LEGERE_SERVICIO_MAX_LOTE`
- `LEGERE_SERVICIO_PLAZO`
- `LEGERE_SERVICIO_PLAZO_CABECERAS`
- `LEGERE_SERVICIO_PLAZO_SUBIDA`
- `LEGERE_SERVICIO_RECICLAR_MB`
- `LEGERE_SERVICIO_RECICLAR_TRABAJOS`
- `LEGERE_SERVICIO_RETENCION`
- `LEGERE_SERVICIO_SINC_PAGINAS`
- `LEGERE_SERVICIO_TASA`
- `LEGERE_SERVICIO_TMP`
- `LEGERE_SERVICIO_TOKEN`
- `LEGERE_SERVICIO_TOKEN_ARCHIVO`
- `LEGERE_SERVICIO_TOPE_MB`
- `LEGERE_SERVICIO_TRABAJADORES`
- `LEGERE_SUELTOS_ALINEAR`
- `LEGERE_SVG_CAPAS`
- `LEGERE_TABLAS_RECORTE`
- `LEGERE_TABLAS_TF_ESCANEO`
- `LEGERE_TABLAS_TF_MARGEN`
- `LEGERE_TABLAS_TF_REGLAS`
- `LEGERE_TABLAS_TRES_REGLAS`
- `LEGERE_TF_MODELOS`
- `LEGERE_TOPE_MISMA_FILA`
- `LEGERE_TRADUCCION_MAX_SEG`
- `LEGERE_VERIFICAR_MODELOS`

## 2. Comandos de la CLI (`legere`)

Recorrido del argparse de `legereocr.cli.construir_parser`. Cada subcomando tiene nombre inglés y alias español; cada opción larga lleva sus dos nombres separados por `/`.

| Comando | Alias | Opciones | Resumen |
|---|---|---|---|
| `alto` | — | 8 | export the document as ALTO v4 (XML) |
| `anonymize` | `anonimizar` | 24 | burn personal data into a PDF/image (pixels, not a rectangle on top) and verify residues |
| `batch` | `lote` | 9 | OCR several files at once (one JSON per file) |
| `compare` | `comparar` | 10 | compare two versions of a document and say what changed |
| `docx` | `word` | 10 | rebuild the document as an editable Word .docx (native tables) |
| `enhance` | `mejorar` | 4 | enhance the image WITHOUT OCR (deskew, contrast, background, noise) |
| `hocr` | — | 8 | export the document as hOCR 1.2 (XHTML) |
| `info` | — | 1 | detected hardware and the resolved auto profile |
| `layout` | — | 7 | print the text preserving the spatial layout |
| `locate` | `ubicar` | 14 | where a value is in the document (or that it is not): audits what an LLM said |
| `markdown` | — | 11 | print the document as semantic Markdown |
| `ocr` | — | 19 | run the pipeline and write the canonical JSON |
| `pdf` | — | 16 | generate the searchable PDF (faithful or presentable) |
| `reinsert` | `reinsertar` | 7 | put the translations back and write md / json / docx / transcribed pdf with the layout |
| `segments` | `segmentos` | 8 | list the translatable segments (JSON) to translate with whatever you like |
| `split` | `cortes` | 10 | propose where to split a scanned batch into its documents (writes nothing) |
| `structure` | `estructura` | 11 | write the semantic JSON (blocks + fields) |
| `svg` | — | 20 | vector output: SVG (or vector PDF) with the letters traced, not pasted |
| `tables` | `tablas` | 11 | extract the tables as records (Markdown, CSV or JSON) |
| `text` | `texto` | 7 | print the plain text of the document |
| `translate` | `traducir` | 14 | translate the document es<->en locally (extra 'traducir') and write md / json / docx / pdf with the layout |
| `verify` | `verificar` | 7 | verify an integrity manifest against the files on disk |
| `xlsx` | `excel` | 11 | export the tables to a faithful .xlsx workbook |

### `legere alto`

Exports the OCR result as ALTO v4 (archival XML with TextBlock/TextLine/String and measures in pixels of the corrected image). Without -o the XML goes to stdout.

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `--pages/--paginas` | `SELECTION` |  | 1-based pages: "3", "1-5", "1-5,8" or "4-" (to the end) |
| `-o/--output/--salida` | `OUTPUT.xml` |  | output file (default: stdout) |

### `legere anonymize`

Rebuilds the document as a NEW PDF: the zones are burned into the pixels, their text leaves the invisible layer and the JSON, and nothing from the original is copied (metadata, annotations, attachments, forms, JavaScript, thumbnails, revisions). Then it verifies the output (extracted text, structure, pixels and re-OCR). Exit code 1 if residues remain (and the output is not published). Values are…

| Argumento | Ayuda |
|---|---|
| `ruta` | source PDF or image |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `-o/--output/--salida` | `OUTPUT.pdf` |  | anonymized PDF |
| `--value/--valor` | `VALUE` |  | value to hide (repeatable; it stays in the shell history: prefer --values) |
| `--values/--valores` | `FILE` |  | values to hide: JSON (list or extraction) or text, one per line; '-' = stdin |
| `--anchors/--anclajes` | `FILE.json` |  | JSON output of 'legere locate' |
| `--box/--caja` | `PAGE,x0,y0,x1,y1` |  | explicit zone in px of the corrected image (page from 1; repeatable) |
| `--detector` | `NAME` |  | opt-in detector (repeatable): correo, telefono, identificacion, iban, tarjeta, 'all' ('todos') or one from the domain |
| `--document/--documento` | `DOC.json` |  | JSON of 'legere ocr --json' of the same source: avoids repeating the OCR (faithful mode only) |
| `--mode/--modo` | `{fiel,presentable}` | `fiel` | faithful (fiel): original geometry re-rasterized; presentable: corrected image |
| `--mrc` |  | `False` | MRC-lite (presentable only) |
| `--pdfa` |  | `False` | mark as PDF/A-2B |
| `--dpi` | `DPI` |  | DPI of the re-render in faithful mode (default: the OCR one) |
| `--fill/--relleno` | `{negro,blanco}` | `negro` | color of the burned zones |
| `--json` | `OUTPUT.json` |  | anonymized document as JSON |
| `--json-keys/--json-claves` | `{es,en}` | `es` | language of the JSON keys (default: es; en = English keys, opt-in) |
| `--text/--texto` | `OUTPUT.txt` |  | anonymized text (for an LLM) |
| `--report/--informe` | `REPORT.json` |  | anonymization report (no values) |
| `--no-reocr/--sin-reocr` |  | `False` | no re-OCR of the output during verification (faster) |
| `--keep-failed/--conservar-fallida` |  | `False` | publish the output even if verification finds residues (exit code 1 anyway) |

### `legere batch`

Processes several PDFs or images spreading THEIR PAGES over the worker pool (many single-page images use the whole pool, unlike launching 'legere ocr' one by one). Writes <name>.json per file in --output; a file with an error does not stop the others (exit code 1 at the end).

| Argumento | Ayuda |
|---|---|
| `rutas` | PDFs or images to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `-s/--output/--salida` | `FOLDER` |  | folder for the JSON files (created if missing) |
| `--json-keys/--json-claves` | `{es,en}` | `es` | language of the JSON keys (default: es; en = English keys, opt-in) |
| `--tables/--tablas` |  | `False` | also extract the tables (level 3; requires layout_s + tabla_slanet) |

### `legere compare`

Compares A (base) with B (new): added, removed or modified text, figures, tables, moved paragraphs and pages. Accepts PDFs, images or the canonical JSON of `legere ocr`.

| Argumento | Ayuda |
|---|---|
| `a` | base version |
| `b` | new version |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `--json` | `OUTPUT.json` |  | write the differences as JSON ('-' = stdout) |
| `--json-keys/--json-claves` | `{es,en}` | `es` | language of the JSON keys (default: es; en = English keys, opt-in) |
| `--html` | `OUTPUT.html` |  | write the HTML report |
| `--tables/--tablas` |  | `False` | also compare the tables cell by cell (uses the table models) |

### `legere docx`

Turns the scan back into something like its original Word: running text as paragraphs and boxes/tables as NATIVE Word TABLES (cells rebuilt from the real lines), with figures as images. Needs python-docx (pip install python-docx, extra word) and, for tables/figures, the layout models.

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `-o/--output/--salida` | `OUTPUT.docx` |  | .docx file (default: next to the original) |
| `--manifest/--manifiesto` | `PATH` |  | write the integrity manifest (sha256 of the original and of the output, models, profile, date); without PATH: <output>.manifiesto.json. Checked with… |
| `--manifest-paths/--manifiesto-rutas` |  | `False` | include absolute paths in the manifest (by default only file names) |
| `--manifest-key/--manifiesto-clave` | `FILE` |  | sign the manifest with HMAC-SHA256 using the key in this file (it is not printed) |

### `legere enhance`

Applies to every page the fine deskew and the recipes its diagnosis asks for (noise, shadow, contrast, brightness, blur). It uses no OCR models and does not rotate 90/180/270. A clean page comes out intact. Without -o: <original>_mejorada.<ext> (a PDF input produces an image PDF).

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to enhance |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--pages/--paginas` | `SELECTION` |  | 1-based pages: "3", "1-5", "1-5,8" or "4-" (to the end) |
| `-o/--output/--salida` | `OUTPUT` |  | .pdf or image (.png/.tif/...); several pages to an image are numbered name-001.ext |
| `--password` | `PASSWORD` |  | password of an encrypted PDF |

### `legere hocr`

Exports the OCR result as hOCR 1.2 (XHTML with ocr_page/ocr_line/ocrx_word classes and boxes in pixels of the corrected image). Without -o the hOCR goes to stdout.

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `--pages/--paginas` | `SELECTION` |  | 1-based pages: "3", "1-5", "1-5,8" or "4-" (to the end) |
| `-o/--output/--salida` | `OUTPUT.hocr` |  | output file (default: stdout) |

### `legere info`

Shows the detected hardware (CPU, RAM, instructions) and the 'auto' profile that would be resolved on this machine.

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |

### `legere layout`

Projects the document onto a character grid that keeps the spatial position of the text.

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `--pages/--paginas` | `SELECTION` |  | 1-based pages: "3", "1-5", "1-5,8" or "4-" (to the end) |

### `legere locate`

Anchors values (text, number, date, code) in the document: page, line, box in px of the corrected image and in pt of the PDF, OCR confidence; or 'ausente'. PATH may be a PDF/image (OCR is run) or the JSON of 'legere ocr --json' (no OCR). Outputs JSON unless --summary.

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF, image or canonical JSON of 'legere ocr --json' |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `--pages/--paginas` | `SELECTION` |  | 1-based pages: "3", "1-5", "1-5,8" or "4-" (to the end) |
| `--value/--valor` | `VALUE` |  | value to locate (repeatable) |
| `--extraction/--extraccion` | `FILE.json` |  | extraction JSON key -> value (nesting allowed); '-' = stdin |
| `--kind/--tipo` | `{texto,numero,fecha,codigo}` |  | type of --value (inferred by default); the Spanish names texto/numero/fecha/codigo are also accepted |
| `--threshold/--umbral` | `P` | `0.8` | minimum score to not be 'ausente' (0.80) |
| `--json` | `OUTPUT.json` |  | write the result to this file |
| `--json-keys/--json-claves` | `{es,en}` | `es` | language of the JSON keys (default: es; en = English keys, opt-in) |
| `--summary/--resumen` |  | `False` | brief table instead of the JSON |

### `legere markdown`

Serializes the document with the relational layer: headings as #, flowing paragraphs, lists, fields as **Label:** value and tables (Markdown if the tables module provided structure; monospaced if not).

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `--pages/--paginas` | `SELECTION` |  | 1-based pages: "3", "1-5", "1-5,8" or "4-" (to the end) |
| `--tables/--tablas` |  | `False` | also extract the tables as records (level 3) and emit them as real Markdown tables; requires the layout_s + tabla_slanet models |
| `--formulas` |  | `False` | also read the math formulas (LaTeX, opt-in; ~1 s per formula); requires the model: python -m legereocr.formulas.modelo |
| `--without-margins/--sin-marginales` |  | `False` | leave out headers, footers and page numbers (by the layout network when the page has its regions, else by geometry); for readers who want only the… |
| `--without-figures/--sin-figuras` |  | `False` | leave out the text read inside images, charts and seals (needs the layout network's regions) |

### `legere ocr`

Processes the document and writes the canonical JSON (the full Document with boxes, confidences and diagnostics) to --json or stdout. With --summary it prints a table per page; in that case the JSON is only emitted if --json was given (use '-' to force it to stdout).

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `--pages/--paginas` | `SELECTION` |  | 1-based pages: "3", "1-5", "1-5,8" or "4-" (to the end) |
| `--json` | `OUTPUT.json` |  | JSON output file ('-' = stdout) |
| `--json-keys/--json-claves` | `{es,en}` | `es` | language of the JSON keys (default: es; en = English keys, opt-in) |
| `--summary/--resumen` |  | `False` | per-page table: lines, mean confidence, origin and time |
| `--barcodes/--codigos` |  | `False` | read QR and barcodes (extra [codigos]; without zxing-cpp only QR via cv2) and leave them in diagnostico['codigos'] of each page |
| `--stamps/--sellos` |  | `False` | locate and read stamps (circular, oval, rectangular; arc or straight text) and leave them in diagnostico['sellos'] of each page (they do not enter… |
| `--visual-signatures/--firmas-visuales` |  | `False` | leave in diagnostico['firmas_visuales'] of each page the signature/stamp figures and, for each signature label, whether there is a signature beside… |
| `--checkboxes/--casillas` |  | `False` | detect checkboxes and their state (empty/checked/crossed) and leave them in diagnostico['casillas'] of each page |
| `--tables/--tablas` |  | `False` | also extract the tables as records (level 3) and include them in the JSON ('tablas' key per page); requires the layout_s + tabla_slanet models |
| `--formulas` |  | `False` | also read the math formulas (LaTeX, opt-in; ~1 s per formula); requires the model: python -m legereocr.formulas.modelo |
| `--manifest/--manifiesto` | `PATH` |  | write the integrity manifest (sha256 of the original and of the output, models, profile, date); without PATH: <output>.manifiesto.json. Checked with… |
| `--manifest-paths/--manifiesto-rutas` |  | `False` | include absolute paths in the manifest (by default only file names) |
| `--manifest-key/--manifiesto-clave` | `FILE` |  | sign the manifest with HMAC-SHA256 using the key in this file (it is not printed) |

### `legere pdf`

Generates a PDF with an invisible text layer over the original (if the input is an image, the base PDF is built from it). Without -o the output is <original>_buscable.pdf next to the original (if it exists, _2, _3, ... is added); the original is never overwritten.

| Argumento | Ayuda |
|---|---|
| `ruta` | original PDF or image |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `-o/--output/--salida` | `OUTPUT.pdf` |  | path of the resulting searchable PDF |
| `--presentable` |  | `False` | rebuild every OCR page from the pipeline's corrected image (oriented, deskewed, clean) instead of keeping the original pixels |
| `--mrc` |  | `False` | MRC-lite compression (requires --presentable): sharp 1-bit G4 ink mask + aggressive JPEG background - much smaller scans |
| `--pdfa` |  | `False` | mark the PDF as PDF/A-2B (sRGB OutputIntent + XMP pdfaid; full conformance is validated with veraPDF) |
| `--transcribed/--transcrito` |  | `False` | rebuild the document with ONLY real visible text (no image), like born-digital: bold headings and level-3 table borders if models exist; not… |
| `--layout-index/--indice-layout` |  | `False` | bookmarks index with the PP-DocLayoutV3 network: more headings and better level, at ~1.5 s/page more; without the layout models it warns and behaves… |
| `--decrypt/--descifrar` |  | `False` | from an encrypted PDF (--password), write the output UNencrypted; by default it stays encrypted like the source |
| `--manifest/--manifiesto` | `PATH` |  | write the integrity manifest (sha256 of the original and of the output, models, profile, date); without PATH: <output>.manifiesto.json. Checked with… |
| `--manifest-paths/--manifiesto-rutas` |  | `False` | include absolute paths in the manifest (by default only file names) |
| `--manifest-key/--manifiesto-clave` | `FILE` |  | sign the manifest with HMAC-SHA256 using the key in this file (it is not printed) |

### `legere reinsert`

Reads a JSON {id: text} (or the 'segments' list with the translated text), analyzes PATH again and writes the output according to the extension of -o (.md, .json, .docx, .pdf). In the PDF the font shrinks if the text does not fit. Warns on stderr if a 'do not translate' span changed.

| Argumento | Ayuda |
|---|---|
| `ruta` | original PDF or image |
| `traducciones` | JSON {id: translated text} |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `-o/--output/--salida` | `OUTPUT` |  | output file (.md, .json, .docx or .pdf) |

### `legere segments`

Translation hook (no model): paragraphs, headings, table cells and footers with a stable id, text and box, and the spans that are NOT translated (numbers, amounts, dates, codes, emails, URLs). They are translated outside Legere and 'legere reinsert' builds the outputs.

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `--json` | `OUTPUT.json` |  | JSON output file ('-' or absent = stdout) |
| `--json-keys/--json-claves` | `{es,en}` | `es` | language of the JSON keys (default: es; en = English keys, opt-in) |

### `legere split`

Proposes the cuts of a PDF/TIFF with several documents stuck together, with a score and the signals behind each cut, for HUMAN REVIEW. It never splits or modifies the original.

| Argumento | Ayuda |
|---|---|
| `ruta` | multipage PDF or image with the batch |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `--json` | `OUTPUT.json` |  | write the proposal as JSON ('-' = stdout) |
| `--json-keys/--json-claves` | `{es,en}` | `es` | language of the JSON keys (default: es; en = English keys, opt-in) |
| `--threshold/--umbral` | `P` |  | minimum probability to propose a cut (0-1; default 0.5 or LEGERE_LOTE_UMBRAL) |
| `--domain/--dominio` | `NAME` |  | domain package with batch rules (e.g. es-legal) |

### `legere structure`

Emits the semantic JSON of the relational layer: typed blocks, label/value fields with boxes and confidence, and tables if the tables module provided them. Without --json it goes to stdout.

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `--pages/--paginas` | `SELECTION` |  | 1-based pages: "3", "1-5", "1-5,8" or "4-" (to the end) |
| `--json` | `OUTPUT.json` |  | JSON output file ('-' = stdout) |
| `--json-keys/--json-claves` | `{es,en}` | `es` | language of the JSON keys (default: es; en = English keys, opt-in) |
| `--tables/--tablas` |  | `False` | also extract the tables as records (level 3) under the "tablas" key; requires the layout_s + tabla_slanet models |
| `--formulas` |  | `False` | also read the math formulas (LaTeX, opt-in; ~1 s per formula); requires the model: python -m legereocr.formulas.modelo |

### `legere svg`

Traces the photo or scan into Bezier curves (subpixel, with corners) and writes an SVG per page (or a vector PDF with --pdf). Modes: calco (everything traced), calco_buscable (traced + invisible selectable OCR text) and mixto (visible OCR text + tracing of what is not text). It is one more way to return the result, not a reading step. Without -o the output goes next to the original (.svg, or…

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `-o/--output/--salida` | `OUTPUT` |  | output file (.svg, or .pdf with --pdf) |
| `--mode/--modo` | `{calco,calco_buscable,mixto}` | `calco_buscable` | calco \| calco_buscable (default) \| mixto |
| `--pdf` |  | `False` | write a vector PDF instead of an SVG |
| `--tol` | `TOL` | `0.1` | curve tolerance in image px (default 0.1; larger deforms small letters) |
| `--levels/--niveles` | `{global,rejilla,linea,palabra,mapa_linea}` | `rejilla` | where the paper/ink level comes from (default rejilla) |
| `--fill/--relleno` | `{medido,pura}` | `medido` | medido: colour measured in the photo; pura: normalised ink (black) on white paper |
| `--pre` | `PREP` |  | preparation before tracing: niveles \| rescate:<recipe> (default none) |
| `--calibrate-level/--calibrar-nivel` |  | `False` | recalibrate the 50% edge level after --pre (compensates non-linear curves) |
| `--noise/--ruido` | `{off,auto}` | `off` | auto: drop ink specks OUTSIDE the OCR boxes (cheaper on textured photos; text untouched) |
| `--reduce/--reducir` | `auto\|autoN\|F` | `off` | trace at lower resolution when the letters are big (auto = x-height 12 px; autoN; or a factor 0.1-1) |
| `--precision` | `{1,2}` | `2` | decimals of the SVG coordinates (1 = lighter file) |
| `--manifest/--manifiesto` | `PATH` |  | write the integrity manifest (sha256 of the original and of the output, models, profile, date); without PATH: <output>.manifiesto.json. Checked with… |
| `--manifest-paths/--manifiesto-rutas` |  | `False` | include absolute paths in the manifest (by default only file names) |
| `--manifest-key/--manifiesto-clave` | `FILE` |  | sign the manifest with HMAC-SHA256 using the key in this file (it is not printed) |

### `legere tables`

Detects the tables of the page (PP-DocLayout: V3 or S, by profile), rebuilds their structure (SLANet-plus), cross-checks it by consensus with the drawn lines (or the native geometry of a PDF with a text layer), checks the totals by arithmetic and fills the cells with the text ALREADY recognized by the pipeline - no re-OCR. The title row of a table is printed above it, not as a header. stdout…

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `--md` |  | `md` | Markdown tables (default) |
| `--csv` |  | `md` | CSV (headers + data rows) |
| `--json` |  | `md` | full JSON (region, cells, confidences, records, uncertain) |
| `--json-keys/--json-claves` | `{es,en}` | `es` | language of the JSON keys (default: es; en = English keys, opt-in) |
| `--page/--pagina` | `N` |  | process only page N (1-based) |

### `legere text`

Extracts the document text (OCR or the PDF's native layer) and prints it to stdout in UTF-8, one blank line between pages.

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `--pages/--paginas` | `SELECTION` |  | 1-based pages: "3", "1-5", "1-5,8" or "4-" (to the end) |

### `legere translate`

OCR + segments + local translation with Opus-MT tc-big on ONNX Runtime (no torch) + reinsertion. Numbers, amounts, dates and codes are protected: if a figure does not come out identical, the segment is left untranslated (with a warning). Needs the translation models (docs/TRADUCCION.md).

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to translate |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `-o/--output/--salida` | `OUTPUT` |  | output file (.md, .json, .docx or .pdf) |
| `--target-lang/--a` | `LANG` | `en` | target language: en (default) or es |
| `--source-lang/--de` | `LANG` |  | source language (default: the opposite of the target) |
| `--glossary/--glosario` | `GLOSSARY.json` |  | JSON {source: target} of fixed terms (protected like figures) |
| `--legal-glossary/--glosario-legal` |  | `False` | add the state-procurement glossary of the es-legal domain (en->es only) |
| `--precision` | `{int8,fp32}` | `int8` | translator weights: int8 (default) or fp32 |
| `--beam` | `N` | `4` | beam width (4 by default; 1 = greedy) |
| `--translation-models/--modelos-traduccion` | `DIR` |  | root with traduccion/<pair>/ (default: that of --models) |

### `legere verify`

Recomputes the sha256 of the original, of every output and of the models and compares them with the manifest. Exit code 0 if everything matches, 1 if something is altered or missing.

| Argumento | Ayuda |
|---|---|
| `manifiesto` | .manifiesto.json file |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--base` | `DIR` |  | folder of the outputs (default: that of the manifest) |
| `--source/--origen` | `PATH` |  | path of the original if it is not next to the manifest |
| `--models/--modelos` | `DIR` |  | models folder to re-verify them |
| `--key/--clave` | `FILE` |  | HMAC key to check the signature |
| `--json` |  | `False` | result as JSON |
| `--json-keys/--json-claves` | `{es,en}` | `es` | language of the JSON keys (default: es; en = English keys, opt-in) |

### `legere xlsx`

Detects the tables (PP-DocLayout-S + SLANet-plus, consensus with the drawn lines or the native geometry, arithmetic check), fills them with the text ALREADY recognized by the pipeline (no re-OCR) and writes an .xlsx with one sheet per table (the label/value pairs of a form go to the 'Campos' sheet, not to a table sheet): spans become real merged cells, headers are bold, the table title goes in…

| Argumento | Ayuda |
|---|---|
| `ruta` | PDF or image to process |

| Opción | Valor | Defecto | Ayuda |
|---|---|---|---|
| `--verbose` |  | `False` | enable INFO logging (to stderr) |
| `--profile/--perfil` | `{auto,minimo,equilibrado,maximo}` | `auto` | execution profile (default: auto, by hardware); the Spanish names minimo/equilibrado/maximo are also accepted |
| `--models/--modelos` | `DIR` |  | folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ next to the package) |
| `--vlm` | `URL` |  | consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/codes; also LEGERE_VLM. Opt-in: without a URL there is no network.… |
| `--lang/--idioma` | `ISO` |  | document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: Latin script (the default recognizer). Other languages: the recognizer… |
| `--password` | `PASSWORD` |  | password of an encrypted PDF (without it an encrypted PDF fails with PdfCifradoError) |
| `-o/--output/--salida` | `OUTPUT.xlsx` |  | .xlsx output file (default: next to the original with the .xlsx extension) |
| `--page/--pagina` | `N` |  | process only page N (1-based) |
| `--manifest/--manifiesto` | `PATH` |  | write the integrity manifest (sha256 of the original and of the output, models, profile, date); without PATH: <output>.manifiesto.json. Checked with… |
| `--manifest-paths/--manifiesto-rutas` |  | `False` | include absolute paths in the manifest (by default only file names) |
| `--manifest-key/--manifiesto-clave` | `FILE` |  | sign the manifest with HMAC-SHA256 using the key in this file (it is not printed) |

## 3. API pública

Cada nombre español tiene su par inglés (`legereocr/_ingles.py`); los españoles no se retiran.

### 3.1 `legereocr` (`__all__`)

| Español | Inglés | Tipo |
|---|---|---|
| `Legere` | — (mismo nombre) | clase |
| `ModelosFaltantesError` | `MissingModelsError` | excepción |
| `ResultadoLote` | `BatchResult` | clase |
| `IngestaError` | `IngestError` | excepción |
| `PdfCifradoError` | `EncryptedPdfError` | excepción |
| `SeguridadError` | `SecurityError` | excepción |
| `LegereCerradoError` | `LegereClosedError` | excepción |
| `Documento` | `Document` | clase |
| `Pagina` | `Page` | clase |
| `Linea` | `Line` | clase |
| `Palabra` | `Word` | clase |
| `Transformacion` | `Transform` | clase |
| `Bloque` | `Block` | clase |
| `Campo` | `Field` | clase |
| `__version__` | — (mismo nombre) | constante |
| `to_dict` | — (mismo nombre) | función |

### 3.2 `legereocr.salidas` (`__all__`)

| Español | Inglés | Tipo |
|---|---|---|
| `alto` | — (mismo nombre) | función |
| `documento_a_word` | `document_to_docx` | función |
| `escribir_libro` | `write_workbook` | función |
| `estructura` | `structure` | función |
| `hocr` | — (mismo nombre) | función |
| `layout_texto` | `layout_text` | función |
| `markdown` | — (mismo nombre) | función |
| `pdf_buscable` | `searchable_pdf` | función |
| `pdf_transcrito` | `transcribed_pdf` | función |
| `pdf_vectorial` | `vector_pdf` | función |
| `svg` | — (mismo nombre) | función |
| `reinsertar` | `reinsert` | función |
| `segmentos_traducibles` | `translatable_segments` | función |
| `tablas_a_excel` | `tables_to_excel` | función |
| `verificar_traduccion` | `verify_translation` | función |

### 3.3 Miembros públicos de `Legere`

| Español | Inglés | Tipo |
|---|---|---|
| `analizar` | `analyze` | método |
| `analizar_lote` | `analyze_batch` | método |
| `anonimizar` | `anonymize` | método |
| `cerrar` | `close` | método |
| `comparar` | `compare` | método |
| `dominio` | `domain` | propiedad |
| `excel` | `xlsx` | método |
| `idioma` | `lang` | propiedad |
| `iterar` | `iter_pages` | método |
| `iterar_lote` | `iter_batch` | método |
| `leer_grafico` | `read_chart` | método |
| `manifiesto` | `manifest` | método |
| `mejorar` | `enhance` | método |
| `partir_lote` | `split_batch` | método |
| `pdf_buscable` | `searchable_pdf` | método |
| `pdf_transcrito` | `transcribed_pdf` | método |
| `pdf_vectorial` | `vector_pdf` | método |
| `perfil` | `profile` | propiedad |
| `reinsertar` | `reinsert` | método |
| `segmentos` | `segments` | método |
| `svg` | `vector_svg` | método |
| `texto` | `text` | método |
| `traducir` | `translate` | método |
| `ubicar` | `locate` | método |
| `ubicar_lote` | `locate_batch` | método |
| `word` | `docx` | método |

## 4. Servicio HTTP, MCP, programas y extras

### 4.1 Servicio HTTP (`legere-servicio`)

Cada ruta existe con su nombre español y su nombre inglés, con el mismo manejador.

| Método | Ruta (es) | Ruta (en) | Manejador |
|---|---|---|---|
| GET | `/salud` | `/health` | salud |
| GET | `/metricas` | `/metrics` | metricas |
| POST | `/v1/trabajos` | `/v1/jobs` | crear_trabajo |
| GET | `/v1/trabajos/{id}` | `/v1/jobs/{id}` | estado_trabajo |
| DELETE | `/v1/trabajos/{id}` | `/v1/jobs/{id}` | borrar_trabajo |
| GET | `/v1/trabajos/{id}/resultado` | `/v1/jobs/{id}/result` | resultado_trabajo |
| POST | `/v1/sincrono/{tipo}` | `/v1/sync/{kind}` | sincrono |
| POST | `/v1/lotes` | `/v1/batches` | crear_lote |
| GET | `/v1/lotes/{id}` | `/v1/batches/{id}` | estado_lote |

### 4.2 Servidor MCP (`legere-mcp`)

`*` = argumento obligatorio.

| Herramienta | Nombre en inglés | Argumentos | Descripción |
|---|---|---|---|
| `ocr` | `ocr` | `ruta`*, `paginas` | Texto de un PDF o imagen escaneada (orden de lectura, sin líneas dudosas). |
| `markdown` | `markdown` | `ruta`*, `paginas`, `tablas`, `sin_marginales`, `sin_figuras` | Markdown semántico (títulos, párrafos, listas, campos y, con tablas=true, tablas). |
| `ubicar` | `locate` | `ruta`*, `valor`*, `tipo`, `umbral` | Dónde está un valor en el documento (o que no está): páginas, cajas y confianza. |

### 4.3 Programas instalados

| Programa | Punto de entrada |
|---|---|
| `legere` | `legereocr.cli:main` |
| `legere-mcp` | `legereocr.servicio.mcp_stdio:main` |
| `legere-servicio` | `legereocr.servicio.__main__:main` |
| `legereocr` | `legereocr.cli:_main_paquete` |

### 4.4 Extras de `pyproject.toml`

| Extra | Paquetes | Qué habilita |
|---|---|---|
| `beam` | pyctcdecode | Decodificación beam + hotwords. kenlm NO va aquí: se instala aparte (se compila; en Windows pide las herramientas de C++ de Visual Studio); sin kenlm el beam degrada a hotwords sin LM con aviso. Ningún LM va incluido: cada uno aporta el suyo (`lm_ruta=`). pyctcdecode 0.5.0 (la última) fija numpy<2: con ella pip baja… |
| `benchmark` |  | Métricas del harness de benchmark (CER/WER, alineación de líneas): rapidfuzz ya es dependencia base, el extra se conserva vacío para que `pip install "legereocr[benchmark] @ git+..."` siga funcionando. |
| `codigos` | zxing-cpp, zxing-cpp | QR y códigos de barras (QR, Data Matrix, PDF417, EAN/UPC, Code 128…): `legere ocr --codigos`. Sin él, solo QR por cv2.QRCodeDetector. El contenido leído es texto NO confiable (SEGURIDAD.md). zxing-cpp 3.2 no publica ruedas cp310 (pip caería al sdist y exigiría compilador): en 3.10 se queda en 3.1.x. |
| `dev` | pytest, pip-audit, bandit, build, urllib3, msgpack | pip-audit (CVEs de dependencias) y bandit (análisis estático) los usa scripts/auditar_seguridad.ps1. urllib3 y msgpack los arrastra pip-audit: mínimos sin CVEs. |
| `excel` | openpyxl | Exportación de tablas a Excel (.xlsx con celdas combinadas). Sin openpyxl el resto de la librería funciona; solo `legere excel` / salidas.excel lo exigen. |
| `gpu` | onnxruntime-directml, onnxruntime-gpu | GPU opcional (LEGERE_DISPOSITIVO=auto\|cpu\|cuda\|directml). Estas ruedas REEMPLAZAN al onnxruntime de CPU (mismo módulo `onnxruntime`; no conviven): instalar con pip uninstall onnxruntime && pip install onnxruntime-directml (o onnxruntime-gpu fuera de Windows) Windows: DirectML (cualquier GPU DX12); otros SO: CUDA… |
| `graficos-modelo` | torch, transformers, safetensors | Gráficos: modelo PP-Chart2Table (modo híbrido opt-in, `graficos="hibrido"`). Estas dependencias SOLO se usan para instalar el modelo (`python -m legereocr.graficos.c2t_modelo`: exporta los safetensors oficiales a ONNX, ~12 GB de RAM una vez); leer gráficos solo necesita onnxruntime/onnx/pillow, que ya son del núcleo. |
| `heic` | pillow-heif | Fotos de iPhone (HEIC/HEIF). Sin el paquete, o con LEGERE_HEIC=0, esas imágenes se rechazan con un error claro; el resto de formatos no lo necesita. |
| `rapido` | openvino | Motor OpenVINO (f32) para det/rec/orientación/tablas: ~1.2x más rápido que ONNX Runtime (0.695 frente a 0.844 s/pág, perfil equilibrado) en CPUs x86 modernas con texto idéntico. Instalado, se usa por defecto (LEGERE_MOTOR=auto); LEGERE_MOTOR=openvino lo exige y LEGERE_MOTOR=ort lo apaga. Fuerza f32. +85 MB de wheel. |
| `servicio` | starlette, uvicorn | Servicio HTTP con cola (`legere-servicio` / `python -m legereocr.servicio`): Starlette y uvicorn, ambos BSD-3 (starlette >= 1.3.1 por cinco CVE de 2026). El servidor MCP (`legere-mcp`) no lo necesita: usa solo la biblioteca estándar. Seguridad: SEGURIDAD.md §VECTOR 7. |
| `traducir` | sentencepiece | Traducción local opt-in (`Legere().traducir`, `legere traducir`): Opus-MT en ONNX Runtime + sentencepiece, SIN torch ni transformers. Los ONNX se preparan con scripts/convertir_traduccion.py (extra de desarrollo `traducir-conversion`, nunca de ejecución). Avisos de licencia CC-BY 4.0… |
| `traducir-conversion` | optimum, torch, transformers, sentencepiece | — |
| `word` | python-docx | Reconstrucción a Word (.docx con tablas nativas). Solo `legere word` / salidas.word lo exigen; el resto de la librería funciona sin python-docx. |
