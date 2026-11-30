# Desenfoque: híbrido L0 + juez OCR (`LEGERE_DESENFOQUE=juezl0`), 24-oct-2026

**Sin medir: WildReceipt/XFUND/DocLayNet pasados por el pipeline completo (solo se midió la compuerta), fotos borrosas reales
con verdad (no hay en local), enrutado H3 por forma del núcleo (probado en simulación, no adoptado), SmartDoc/CORD «antes/después» de más de 3 casos.**
Tiempos CON CARGA: solo relativos.

## Qué se hizo
- H1 (base = L0) + H2 (puntuar a 8 its) simuladas sobre una tabla por imagen (`hib_tabla.py`, `hib_reglas.py`: sin re-correr modelos), banco AJUSTE (60) y
  PRUEBA fresca nueva (semilla 99001, 36 páginas x {sac,g,disco,mov,comb,var} = 216 + 36 `lim` de control).
- Regla adoptada (`juezl0`): base L0 (núcleo de `estimar_psf`, 8 its); el ganador del juez lo reemplaza si puntúa más (margen 1.0 mejor que 1.1);
  **veto**: si el elegido puntúa a 8 its menos de 0.9x el crudo, sale el crudo (plano entre 0.8 y 0.95); sin tramos de línea (<3) sale intacta.
- Compuerta: abre también la calibrada (`es_borrosa`); en páginas de tamaño calibrado se mide en 6 parches (`calibrada_rapida`).

## PRUEBA (216, CER micro; IC95 pareado bootstrap 2000, semilla 42)
| método | sac | mov | g | disco | comb | var | global |
|---|---|---|---|---|---|---|---|
| crudo | .444 | .467 | .335 | .113 | .206 | .157 | .2871 |
| L0 | .172 | .119 | .137 | .106 | .190 | .138 | .1438 |
| juez (oct-23) | .094 | .037 | .164 | .076 | .146 | .157 | .1124 |
| **juezl0** | .094 | .036 | .091 | .041 | .071 | .132 | **.0777** |
| oráculo (crudo/L0/juez/2º) | .092 | .030 | .084 | .036 | .065 | .132 | .0730 |

juezl0 contra L0 -0.066 [-0.093,-0.043] (gana 122, pierde 39); contra juez -0.035 [-0.050,-0.021] (gana 58, pierde 20). **No pierde en ninguna
familia** contra L0 ni contra el juez (mov 0.036 frente a 0.037 y 0.119; g 0.091 frente a 0.164). Páginas que empeoran >0.05 contra crudo: 0 de
216 (L0: muchas; sin veto el híbrido dejaba 5 páginas con CER ~1, el veto las atrapa sin perder una que mejoraba). Controles: `lim` 36 sin cambio;
GT 172 limpia/media (86) + 56 blancas con ruido: 0 cambiadas tras el veto/tramos (antes del mínimo de tramos, 5 de 56 blancas salían alteradas).
Simulación de enrutado por tipo del L0 (g/disco -> L0 directo): 0.048-0.050, peor que el híbrido completo (0.044 en AJUSTE): no se adopta.

## Costo (dos costos por separado)
- **Compuerta en páginas NO borrosas** (sin OCR): `es_borrosa` completa 250-340 ms en página de ~8 MPx (0.2-0.45 s la compuerta del juez entera);
  `calibrada_rapida` 27-37 ms (~10x menos) con el mismo veredicto en el 100 % de las 260+ imágenes sintéticas (|Δmedios| 0.01); en reales, acuerdo
  192/224 (corpus real), 235/250 (XFUND), 21/24 (SmartDoc), dif. media de medios 0.015: **el prototipo rápido discrepa 10-15 % en reales**, los desacuerdos
  son sobre todo falsos «borrosa» (no hay pérdida porque el veto y el juez deciden después), pero su costo exacto en reales no está cerrado.
- **En borrosas**: juezl0 ~16 s/página contra 4.5 s de L0 y 12.8 s del juez (e2e n=24, con carga): 3.6x L0, dentro de lo aceptado (2-3x+ con ganancia significativa).

## Compuerta en datos REALES (solo conteos; corpus real 673 páginas, CORD 400, WildReceipt 1767, DocLayNet 300, XFUND 250, SmartDoc 30)
Disparos (compuerta del juez = propia y calibrada no vetan): real 17 %, CORD 44 %, WR 22 %, DLN 1 %, XFUND 0 %, SmartDoc 3 %. La calibrada sola: 19, 48, 23, 1, 0, 3 %.
Ojo: CORD/WR son fotos de recibos con impresión de puntos y fotos movidas: la compuerta dispara en ellas (en gran parte ya sin render de 1980 px:
36 % del corpus real, 15 % CORD, 10 % WR quedan «fuera de rango» por tamaño). Disparar NO es cambiar: pipeline completo (`gate_ver.py`, 241 páginas
del corpus real que disparan): 0 cambiadas tras el veto/mínimo de tramos (sin ellos, 4: 3 por tramos nulos y una tarjeta con foto que el L0 convertía
en rayas; el veto de 0.9 la devuelve intacta, mirada a la vista antes/después). CORD (100 págs, 38 abren): 0 cambiadas (recall de palabras 0.9027
igual que crudo, 0 palabras fantasma nuevas); antes del veto 4 cambiadas perdían palabras (recall 0.64 -> 0.45 en ellas). DocLayNet: 3 disparan, 0 cambian.
Páginas mirada a vista: CORD 64/83/247 (recibos borrosos de zona de nombres: no se recupera el texto borroso; el panel con L0 muestra fondo
blanqueado pero números legibles y nada inventado; 83 pierde 3 palabras con juezl0 antiguo, cerrado por el veto), real 127/162/378/549 intactas.
**Sensibilidad en fotos borrosas REALES: NO medible con verdad**: SmartDoc-QA local son 30 fotos sin etiqueta de desenfoque (la calibrada marca 1/30);
no hay subconjunto borroso con verdad en local. Pendiente.

## Veredicto
- Calidad: juezl0 gana a L0 y al juez sin perder en ninguna familia sintética y no toca los controles ni los reales medidos.
- **¿Valor recomendado de `LEGERE_DESENFOQUE` para fotos borrosas? Sí, `juezl0` sobre `juez` y `l0`, como opt-in.** No como default todavía: la sensibilidad
  real (fotos borrosas reales con verdad) y el desacuerdo 10-15 % de la compuerta rápida con la completa en reales no están cerrados, y el costo en borrosas es 3.6x L0.
  La compuerta completa (`es_borrosa`) sigue siendo la referencia; `calibrada_rapida` solo la sustituye en juezl0.

## Reproducción (raíz del repo, bajo `con_tope.py --gb 8`)
`banco_fresco.py --salida D --semilla 99001 --prefijo hp --seis`; `hib_tabla.py --banco D/banco.json --salida t.jsonl --conjunto prueba`;
`hib_reglas.py t.jsonl`; `gate_real.py --salida g.jsonl` + `gate_resumen.py g.jsonl`; `gate_ver.py --gate g.jsonl --salida V --n 0`;
`cord_comp.py --salida c.jsonl --metodos crudo,juezl0`; `correr.py ... --metodos "crudo;l0;juez;juezl0"`; `control_neg.py --metodo juezl0 ...`.
