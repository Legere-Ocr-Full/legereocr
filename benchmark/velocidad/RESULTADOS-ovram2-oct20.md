# RAM de `rapido` (OpenVINO), segunda pasada - 20-oct-2026

Ideas medidas (E0/H1 `release_memory`, H2 híbrido, atribución del pico); no medido: H3 (relleno solo del último lote parcial) y velocidad con la máquina quieta.
Meta: pico <= 1.0 GB en GT sin perder velocidad. NO alcanzada en GT (mejor 1.09-1.11 GB con texto idéntico); SÍ en Omni con el híbrido (0.87 GB).
Banco y método como en `RESULTADOS-ovram-oct20.md` (20 págs, perfil `equilibrado`, bajo `con_tope.py --gb 8`, procesos intercalados). Tiempos CON CARGA (máquina al 100 %). Texto byte-idéntico (mismo sha) en todas las variantes de los dos bancos.

## Cambio de código
`LEGERE_OV_LIBERAR=run|forma[:parte,parte]` en `motores/openvino_motor.py`: llama a `CompiledModel.release_memory()`. `run`: al terminar cada inferencia si no queda otra en curso con ese modelo (contador bajo candado; `release_memory` no es seguro con inferencias activas). `forma`: al cambiar la forma de entrada. Sin fijar = comportamiento anterior. Prueba: `test_politica_liberar_modo_y_filtro`, `test_liberar_memoria_no_cambia_la_salida`.
El híbrido no necesita código: `LEGERE_OV_SOLO_ORT` casa por subcadena del nombre (`tiny_det` deja el detector en ORT).

## Resultados GT (pico = PeakWorkingSetSize; razón de tiempo vs `ref` = cap8 + V3 en ORT, IC95 bootstrap pareado)

| variante | pico (MB) | razón tiempo | texto |
|---|---|---|---|
| base de la pasada 1 (sin cap) | 3165 | - | - |
| ref = cap8 + V3 en ORT | 1686 (1960 en la pasada 1: varía con las páginas/carga) | 1 | idéntico |
| ref + `LIBERAR=run` (todos) | 1270-1285 | 1.09 [0.99, 1.20] (2 iteraciones); 0.73 y 0.95 en iteraciones sueltas: ruido | idéntico |
| `LIBERAR=run:tiny_det` (solo det) | 1294 | 1.05 [0.97, 1.13] | idéntico |
| `LIBERAR=forma` | 1663 | 1.10 [0.95, 1.27] | idéntico |
| `run` + cap2 | 1239 | 0.97 [0.85, 1.11] | idéntico |
| `run` + pool 3 | 1278 | 0.95 [0.79, 1.16] | idéntico |
| H2: det en ORT, resto OV con `run` | 1087-1114 | 1.08 [0.98, 1.18] | idéntico |
| det en ORT sin liberar | 1122 | 1.17 [1.07, 1.28] | idéntico |

Omni (20 págs, 2 iteraciones): ref 1615-1621; `run` 1593-1596 (razón 0.90 [0.78, 1.04]); híbrido 872 (razón 1.11 [0.97, 1.25]).

## Descomposición (qué queda tras `release_memory`)
- El WS en reposo ya no crece de golpe: con `run` baja de ~1.2 GB a 350 MB tras la página 1 (ref: 760 MB) y termina en ~730 MB tras 20 págs; crece ~20 MB por página (formas nuevas / capas de ORT), no se estabiliza en 20 págs.
- Pico transitorio, atribuido con muestreo a 20 ms (`ovram2_pico.py`, GT, `run`): máximo con el det OV activo 1249 MB, en reposo 1199 MB (es PP-DocLayoutV3 en ORT, que no pasa por nuestro envoltorio), rec 838, textline_ori 819, doc_ori 535. Es decir: en GT el pico lo ponen el det de OV (activaciones DURANTE la inferencia, que `release_memory` no puede evitar) y el V3 en ORT (~+500 MB sobre la base). Liberar solo recorta lo que se RETIENE entre inferencias, no lo que se NECESITA durante una.
- Omni (sin V3): el pico de 1.6 GB es el det de OV en páginas grandes; liberar no lo toca (1595); sacar el det a ORT lo baja a 872.
- Costo de liberar: no medible con carga (razones 0.73-1.09); la mediana apunta a +0-9 % por volver a reservar activaciones.

## Veredicto
- `LEGERE_OV_LIBERAR=run`: opt-in documentado (-25 % de pico GT sobre ref, texto idéntico; en Omni no ayuda). NO defecto: el límite superior del IC95 de tiempo supera 1.03. Marcado «re-medir quieto».
- Híbrido (`LEGERE_OV_SOLO_ORT=doclayout,tiny_det` + `LEGERE_OV_LIBERAR=run` + `LEGERE_OV_PROPS=CPU_RUNTIME_CACHE_CAPACITY=8`): cumple <= 1.0 GB en Omni (0.87), 1.09-1.11 GB en GT; cuesta ~+8-11 % de tiempo (IC cruza 1; con carga). Opción para quien prioriza RAM.
- Hipótesis del equipo («es retención, no necesidad»): CONFIRMADA a medias. Lo retenido entre páginas se libera (RSS en reposo -50 %), pero el pico está en lo necesario durante la inferencia del det y del V3.
- Reproducir: `ab_ovram.py` con las variables de la tabla; pico: `ovram2_pico.py`.
