# La compuerta de tickets sin detección en las hojas (3-nov-2026)

Punto de partida (`RESULTADOS-DET-LLAMADAS.md`): `_recibo_directo` detecta a 800 px en 163 de 172 páginas del banco (0.057 s frente a 0.32 s del det
del cuerpo, 14 % del tiempo del det). Meta: quitarla donde la página claramente no es un ticket, sin cambiar ninguna ruta.

## Qué se midió

`benchmark/recibos/compuerta_filtros_datos.py` envuelve `_recibo_directo` y guarda, por página que llega a la compuerta: forma,
DPI, diagnóstico de `pre`, diccionario de giro, y los rasgos de caja y la decisión a 800/640/576/480 px. Bancos: CORD aj/pr/tr/t2
(400 fotos de tickets), GT 172, XFUND 150, 13 casos, Omni 50, UVDoc 25, SmartDoc 30 y el corpus real completo (33 documentos,
673 páginas, 531 llegan a la compuerta). 1371 páginas; 298 son ticket por geometría (casi todas CORD), 0 en el corpus real.
Solo números: sin nombres ni texto.

## Hipótesis

- **H2 (compuerta a menor lado): refutada.** La decisión cambia en 45 páginas a 640 px, 60 a 576 y 67 a 480 (sobre todo CORD
  limítrofes). Tampoco sirve como cascada (480 como cribado holgado y 800 solo si pasa): con márgenes que no pierden ningún ticket,
  pasan el 36-50 % de las no-ticket (XFUND 63 %); ahorro neto ~1 % y el costo de det no es proporcional a los píxeles (800: 30 ms,
  480: 14 ms; el resize `INTER_AREA` de una página de 10 Mpx cuesta ~12 ms por sí solo).
- **H1 (rasgos casi gratis): parcial; una sola regla rinde.**
  - Rasgos de tinta de una miniatura (extensión horizontal, página vacía): quitan 4.4 % de las no-ticket pero la miniatura cuesta
    ~5 ms en cada página; el neto es negativo. Descartados.
  - Diagnóstico de `pre`, brillo, contraste, ruido, DPI: separan CORD de los documentos solo porque CORD son fotos con fondo
    oscuro; usarlos mandaría un ticket escaneado limpio al camino normal. Descartados por sobreajuste (no son condiciones necesarias).
  - **Forma y tamaño de hoja (gratis, ya en `img.shape`): sirve.** Una imagen vertical de >= 3 Mpx con alto/ancho en
    [1.25, 1.322] (Carta 1.294) o [1.395, 1.43] (A4 1.414) es una hoja. Un ticket térmico mide <= 80 mm y en una hoja su texto no llega
    al 40 % del ancho que exige `es_ticket_geometria`. Las fotos de celular (4:3 = 1.333, 3:2, 16:9) quedan fuera de las bandas.
- **H3 (el giro reutiliza las cajas de la compuerta): ya se cumple** (memoria exacta del estudio de llamadas al det). En 154 páginas con diccionario de giro,
  la detección de la compuerta tardó 9.6 ms de mediana (acierto de memoria; 5-13 ms por el resize y el hash) frente a 88 ms sin
  giro; 7 de 154 fallaron (giro candidato lateral rechazado o página girada: otra imagen). 0.5 % de las páginas: no se alinean.

## La regla y sus márgenes

`recibo_auto.es_hoja_de_papel` + `pasa_filtros_baratos`; interruptor `LEGERE_COMPUERTA_PAPEL=0`.

- Piso de 3 Mpx: el único ticket con forma de A4 de los bancos (CORD, 1280 x 907) tiene 1.2 Mpx (margen 2.6x). Con 6 Mpx también
  se separaba, pero dejaba sin cubrir las hojas a 150-200 dpi (17 páginas de Omni).
- Las únicas fotos positivas de >= 6 Mpx tienen razón 1.333; la banda de Carta termina en 1.322 (margen 0.011) y la de A4 empieza
  en 1.395 (margen 0.06).
- Qué cambia fuera de los bancos: un ticket renderizado o escaneado a un lienzo Carta/A4 con texto de >= 40 % del ancho (un recibo
  electrónico en A4) ya no entra a la ruta directa; sigue el camino normal (`rec_latin`), que es la lectura de siempre. No hay
  ejemplos en los bancos. `LEGERE_COMPUERTA_PAPEL=0` lo devuelve.

## Compuerta de calidad

A/B intercalado en un proceso (`benchmark/recibos/compuerta_papel_ab.py`, A = filtro apagado, B = encendido; bajo `con_tope.py
--gb 8`, pico 2.5 GB). Por página: ruta (`recibo_directo`), texto y cajas (redondeadas a 0.01 px).

| Banco | Páginas | Ruta igual | Texto igual | Cajas iguales | Det de la compuerta A -> B |
|---|---|---|---|---|---|
| CORD aj / pr / tr / t2 | 400 | 400 | 400 | 400 | 396 -> 396 (disparos: 82 / 66 / 73 / 72 en A y en B) |
| GT 172 | 172 | 172 | 172 | 172 | 172 -> 9 |
| XFUND | 150 | 150 | 150 | 150 | 149 -> 1 |
| Omni | 50 | 50 | 50 | 50 | 42 -> 14 |
| UVDoc / SmartDoc / 13 casos | 68 | 68 | 68 | 68 | 54 -> 54 |
| Corpus real (33 docs, 673 pág.) | 673 | 673 | 673 | 673 | 485 -> 12 |

Total: 1513 páginas, ruta, texto y cajas idénticos en todas. Detecciones de la compuerta sobre las páginas que pasaban el filtro
viejo: 1298 -> 486 en el conjunto medido (-63 %); sin CORD (documentos), 902 -> 90 (-90 %): GT -95 %, XFUND -99 %, real -97.5 %. Como
el texto y la ruta son idénticos, las métricas de `benchmark/recibos` (CER, filas, F1) no cambian por construcción.

## Velocidad (A/B intercalado, máquina quieta: CPU 5-15 %, `--prioridad normal`; indicativo)

| Banco | A (s/pág) | B (s/pág) | B/A |
|---|---|---|---|
| GT 172 | 0.947 | 0.920 | 0.971 |
| XFUND | 1.061 | 1.010 | 0.952 |
| Omni | 2.217 | 1.616 | 0.729 (ruido de calentamiento: una página pesada pesa mucho en 50) |

Ahorro esperado ~0.04-0.05 s/pág (resize 12 ms + det 30 ms) en las hojas: 3-5 %. En CORD sin cambio (0.99-1.02, ruido).
Una primera corrida con tres procesos pesados en paralelo dio 1.16 en GT: ruido de carga, no se usa.

## Pruebas

`tests/test_recibo_directo.py`: 34 passed (11 nuevas: bandas y tamaños, 4:3 al mismo tamaño no es hoja, interruptor, y que el
detector no se llame en una hoja). `docs/INVENTARIO.md` regenerado; `LEGERE_COMPUERTA_PAPEL` en `docs/CONFIGURACION.md`.

## No hecho

- Un filtro para las páginas no-hoja (fotos, formularios chicos, UVDoc/SmartDoc): lo que queda es genuinamente parecido a un ticket
  a escala gruesa (la mitad de lo que pasa un cribado holgado). No hay condición gratis que lo separe sin sobreajustar a CORD.
- Banco de tickets escaneados limpios o recibos electrónicos A4 (WildReceipt no está en esta máquina): sería la prueba de que la
  regla no los daña; queda como riesgo anotado.
