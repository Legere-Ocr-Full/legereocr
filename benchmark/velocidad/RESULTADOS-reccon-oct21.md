# Lotes del reconocedor en paralelo dentro de UNA página (21-oct-2026)

Medido: H1 y H2 (parcial); sin medir: H3 (intra 3x3 contra 3x8) y H4 (orden de lectura en paralelo con el rec).
Todas las cifras de reloj son «con carga» (máquina compartida); valen las razones pareadas y la CPU.

## Cambio
`Perfil.rec_conc` / `LEGERE_REC_CONC` (defecto 2): los lotes del rec de una página se reparten entre el hilo que llama y
`rec_conc-1` ayudantes (`paralelo.ejecutar_con_ayuda`), misma sesión ORT. La cota de ayudantes es GLOBAL al proceso:
con varias páginas en vuelo no se sobre-suscribe. Orden y resultado idénticos.

## Medición (equilibrado 3x3, `pareado_reccon.py`, A-B-B-A en un proceso; razón contra c1 = en serie, IC95 bootstrap)
| prueba | variante | reloj | CPU | texto idéntico |
|---|---|---|---|---|
| 20 imágenes x3, página suelta | c2 | 0.791 (0.736-0.852) | 1.005 | 60/60 |
| | c3 | 0.796 (0.738-0.867) | 1.061 | 60/60 |
| | c4 | 0.765 (0.716-0.822) | 1.097 | 60/60 |
| | c3 + lote 16 | 0.812 | 1.122 | 21/60 (el lote cambia el texto) |
| | c1 + lote 16 | 1.052 | 1.028 | 21/60 |
| bancos GT 172 + XFUND 150 + 13 casos (335 págs) | c2 | 0.897 (0.863-0.935) | 1.063 (1.027-1.102) | 335/335 |
| `analizar_lote` 20 imágenes, 6 pasadas | c2 | 0.864 (0.747-0.979) | 0.958 | 6/6 |
| | c3 / c4 | 1.06 / 1.49 (IC amplísimos) | 0.93 / 0.86 | 6/6 |

Lectura: c2 gana 10-21 % con CPU ~1.0-1.06 y no empeora el lote; c3/c4 ganan algo más en página suelta pero en lote
no son seguros. H2: lote 16 cambia el texto (padding por lienzo) y no gana: descartado. El E1 con subprocesos
(`perfil_etapas.py e1`) dio ruido enorme por la carga (3x3s 8.5 s/pág, c3 4.5) y se abandonó a favor del pareado en proceso.

Veredicto: c2 por defecto; c3/c4 opt-in con `LEGERE_REC_CONC`.

## Reproducir
`python -I -X utf8 benchmark/velocidad/pareado_reccon.py LISTA.json SAL.json --variantes c1,c2,c3 --pasadas 3 [--modo lote]`
bajo `benchmark/con_tope.py --gb 8`; `LEGERE_MODELOS` apuntando a la carpeta de modelos.
