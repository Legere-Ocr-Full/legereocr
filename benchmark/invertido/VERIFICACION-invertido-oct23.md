# Verificacion independiente de la polaridad y la regla continua (23-oct-2026)

Verificación independiente. Objetivo: intentar romper sus tres conclusiones. Sin cambios en `legereocr/`.
Tiempos medidos con la máquina cargada (CPU ~90 %): solo relativos, "con carga".

## Veredictos

| Pieza | Veredicto |
|---|---|
| 1. Regla continua en `ajustar_vertical` (defecto, `LEGERE_REGLA_CONTINUA=0` la apaga) | **Se sostiene con condiciones** |
| 2. Fondo oscuro con letra clara en Word (defecto, `LEGERE_FONDO_OSCURO=0` lo apaga) | **No se sostiene** |
| 3. `LEGERE_INVERTIDO` sigue opt-in | **Se sostiene** (no se re-midio la ganancia; la revision de codigo confirma que apagado no toca nada) |

## Metodo

A/B intercalado en proceso (el orden alterna por pagina), "antes" = variable en 0, "despues" = defecto de la version con el cambio.
Renglones emparejados por IoU de caja >= 0.8; GT del renglon = items cuyo centro cae en la caja. CER de pagina
independiente del orden; bootstrap pareado por pagina, 2000 remuestreos, semilla 42. Bancos CJK y WildReceipt por caracteres.
Identidad: con ambas variables en 0 la salida debe ser identica a la de la version base.

## Bancos publicos (CER de pagina, antes -> despues, diferencia [IC95])

| Banco | Paginas | CER antes -> despues | Dif. [IC95] | Renglones que cambian (con GT) | Inventados / recuperados |
|---|---|---|---|---|---|
| XFUND latino | 250 | 0.06743 -> 0.06736 | -0.00008 [-0.00029, +0.00011] ns | 38 (34): 12 peor, 21 mejor | 2 / 2 |
| XFUND CJK | 100 | 0.09576 -> 0.09575 | ns | 4 | 0 / 0 |
| CORD | 100 | 0.1915 -> 0.1919 | +0.0004 [-0.0017, +0.0033] ns | 4 (0) | 0 / 0 |
| WildReceipt | 150 | 0.1349 -> 0.1348 | -0.0001 [-0.00035, +0.00012] ns | 11 (8): 0 peor, 3 mejor | 0 / 1 |
| SmartDoc | 30 | 0.07209 -> 0.07205 | ns | 2 | 0 / 0 |
| OmniDoc (subconjunto de 64, aproximado) | 64 | 0.31990 -> 0.31975 | -0.00015 [-0.00036, -0.000005] sig, minimo | 19 | 1 / 3 |

FUNSD no esta disponible localmente. En bancos reales la pieza 1 es neutra: lo que cambia es <0.1 % de los renglones.
XFUND: 24 paginas cambian (17 mejor, 7 peor); las peores son pt_val_48, it_val_29 y fr_val_17.

## Generador propio, entrada degradada (40 paginas por categoria, ~320 renglones)

Escaneo malo: desenfoque, bajada y subida de resolucion, JPEG q30-60, contraste reducido, 96-150 dpi, 7.5-10.5 pt.
Con el generador "facil" (limpio) no cambia nada (0 renglones), salvo tachado (0.2342 -> 0.2368, ns).

| Categoria | CER antes -> despues | Dif. [IC95] | Pag. mejor/peor | Renglones (peor/mejor) | Inventados / recuperados |
|---|---|---|---|---|---|
| cuerpo | 0.2135 -> 0.0818 | -0.1316 [-0.205, -0.072] sig | 28/3 | 109 (12/93) | 2 / 8 |
| negrita_borr | 0.1831 -> 0.1022 | -0.0809 [-0.139, -0.032] sig | 21/5 | 86 (18/63) | 0 / 17 |
| banda_clara | 0.1715 -> 0.0813 | -0.0903 sig | 16/1 | 63 (16/41) | 0 / 12 |
| banda_media | 0.2495 -> 0.1964 | -0.0531 sig | 12/3 | 63 (19/35) | 3 / 11 |
| banda_oscura | 0.3202 -> 0.2536 | -0.0666 sig | 16/4 | 70 (26/36) | 2 / 8 |
| banda_96_8pt | 0.5181 -> 0.4393 | -0.0788 [-0.142, -0.015] sig | 23/11 | 146 (69/60) | 12 / 19 |
| reglas_finas | 0.3818 -> 0.3567 | -0.0251 [-0.069, +0.012] ns | 14/9 | 63 (14/42) | 0 / 4 |
| subrayado | 0.2012 -> 0.1893 | -0.0119 sig | 9/2 | 22 (5/15) | 0 / 2 |
| tachado | 1.3352 -> 1.3298 | -0.0054 ns | 9/8 | 48 (27/15) | 8 / 3 |

Total: ~29 inventados frente a ~84 recuperados. La ganancia es real en entrada degradada; el dano se concentra en
banda gris medio a 96 dpi y 8 pt (12 inventados contra 19 recuperados) y en tachado (8 contra 3, perdida neta).

## Donde empeora

- **Tachado**: la raya a media altura es continua, asi que ya no se toma por regla de borde y el recorte deja de recortar.
  Antes, 5 de 6 recortes de texto tachado y borroso se reducian a 7-10 px; ahora quedan en 37-41 px. Efecto doble: unos se
  rescatan (9 -> 40 px) y otros se leen peor ("account-type-species-number" 0.111 -> 0.778; "weight-summary-volume" 0.095 -> 0.952).
- **Bandas oscuras de dos renglones** (caso XFUND fr_val_17): al dejar de recortar, el recorte de 64 px conserva dos
  renglones y se lee basura; antes se leia bien.
- **Banda gris medio a 96 dpi, 8 pt**: el recorte baja de ~20 a ~10 px y el reconocedor responde de forma mixta
  (ejemplo sintetico: 0.18 -> 0.73).
- Texto claro sobre banda azul en corpus real (solo conteos): lectura degradada en pocos renglones; ver abajo.

## Corpus real (solo conteos, 300 paginas al azar, nada de contenido)

82 paginas y 449 de 39 835 renglones cambian (1.1 %). Confianza media 0.96201 -> 0.96207. 31 renglones bajan mas de 0.05 y
45 suben mas de 0.05. Entre los 20 mayores descensos de confianza: casi todos manuscrito, basura, iconos o insignias oscuras.

## Revision a la vista (una linea por panel)

Paneles fieles con el recorte real del pipeline (entrada | antes | despues). Los paneles aproximados se descartaron.

- XFUND peores, pt_val_48 e it_val_29: vistas solo de forma parcial (panel aproximado); empeoran en pocos renglones y no se les atribuye causa.
- XFUND peores, fr_val_17: banda oscura de dos renglones sin recortar; el despues lee basura, el antes bien. Empeora.
- Generador duro, banda 96 dpi / 8 pt: recortes de ~20 a ~10 px; mezcla de rescates y renglones inventados. Empeora el balance fino.
- Generador duro, tachado (`tachado_002`): seis recortes cambian; unos se rescatan y otros pasan de 37 a 9 px o se quedan
  completos y se leen peor. Perdida neta.
- Generador duro, negrita borrosa: el despues recupera letras que antes se cortaban. Mejora.
- Corpus real, mosaico de los 20 mayores descensos: manuscrito, iconos y banderas oscuras. Sin texto legible inventado
  ligado al cambio. Tres recortes salieron en blanco por un desajuste de coordenadas del render; esos paneles son invalidos y
  no se usan como evidencia.
- Word, p. de DocLayNet con fondo cian completo: ver pieza 2.

## Pieza 2: fondo oscuro en Word

- Tablas sinteticas con cabecera oscura (42 paginas) y fila oscura intermedia (42): 0 activaciones en ambas variantes.
  La fila oscura se pierde de la tabla (37 % de los textos de esa fila no aparecen) o sale como imagen o parrafo,
  comportamiento previo al cambio.
- Banco de salidas (74 paginas, 148 docx): 0 activaciones, 0 diferencias.
- 12 paginas de DocLayNet con cabeceras de color: solo cambia una, con fondo cian completo. Antes algunos rellenos cian;
  despues 9 rellenos oscuros o azules, 70 celdas con letra blanca y 63 con contraste < 3 (blanco sobre cian o sobre pagina
  blanca): mosaico irregular sobre una pagina de Word blanca.
- No hay ningun verdadero positivo demostrado y si un dano en la unica pagina donde actuo. No se sostiene como defecto.
  Propuesta: dejarlo opt-in hasta tener un caso con cabecera oscura que llegue de verdad a `_medir_fondos`.

## Identidad con las variables en 0

Contra la version base y contra la base original del autor: JSON 20/20 identicos y `document.xml` de Word 8/8 identicos,
tras filtrar el campo de tiempo no determinista (`ms_*`). Las dos variables en 0 restauran el comportamiento previo.

## Costo y revision de codigo

- `ajustar_vertical` por pagina: ~3-45 ms; la diferencia es +0.2 a +3.7 ms por pagina (<0.2 % del tiempo de pagina).
- Defecto: `_racha_mayor` es un bucle Python por pixel. Recorte patologico (120 x 6000 con filas >= 80 % de tinta): 45 ms
  contra 4 ms antes. Una pagina hostil o negra puede acumular muchos recortes asi. Propuesta equivalente, ~10x mas rapida
  (verificada en 200 filas al azar):
  `f = np.concatenate(([0], fila.view(np.int8), [0])); d = np.diff(f); mayor = (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max()`.
- `ESTADISTICA_POLARIDAD` no se toca con el modo apagado. Con el modo encendido, el `+=` desde hilos no es atomico: puede
  perder cuentas (benigno, pero no es seguro entre hilos).
- Integrar el cambio es seguro para `md_estilos.py` (tres vias; el cambio no lo toca).

## Condiciones para la pieza 1

1. Sustituir `_racha_mayor` por la version numpy.
2. Documentar que en texto tachado y en bandas oscuras de dos renglones el defecto puede empeorar; evaluar excluir el
   caso de rayas que cruzan la zona media del texto (tachado) del criterio de regla continua.
3. Tomarla como mejora para escaneos degradados, no como ganancia sobre bancos limpios (alli es neutra).

## Reproduccion

Scripts en esta carpeta (sin rutas absolutas; variables `LEGERE_MODELOS`, `LEGERE_DESCARGAS`, `LEGERE_OMNI_BASE`, `LEGERE_WSL`):
`verif_preparar.py` (listas de trabajo), `verif_correr.py` (A/B), `verif_puntuar.py` (CER y bootstrap), `verif_generar.py`
(sintetico, `--duro`), `verif_real.py` (conteos del corpus real), `verif_recortes.py` (paneles fieles), `verif_panel.py`
(paneles aproximados, solo orientativos), `verif_word.py` (Word), `verif_identidad.py` (identidad de bytes).
Corridas pesadas siempre bajo `benchmark/con_tope.py --gb 8`; ejecutar con `python -I -X utf8`.
