# RAM del extra `rapido` (OpenVINO) - 20-oct-2026

Ideas medidas con número (caché de ejecutores, lote redondeado, pool de peticiones, NUM_STREAMS=1, layout V3 en ORT; ENABLE_CPU_PINNING solo en microbanco);
no medido: velocidad con la máquina quieta (todas las razones de tiempo son «con carga», IC95 de ±10-20 %, no concluyentes) y reshape estático por cubeta / ENABLE_MMAP (ver «No probado»).
Perfil `equilibrado` + det_v6_tiny, 3 workers x 3 hilos, OpenVINO 2026.4.

Banco: 20 páginas de GT (`benchmark/fase0/corpus/imagenes`, una de cada ~8) y 20 de OmniDocBench prueba. Cada celda es un proceso bajo
`con_tope.py --gb 8`; el texto de TODAS las variantes es byte-idéntico al de la base (mismo sha) en los dos bancos.

## 1. Desglose (GT; pico = PeakWorkingSetSize)

| etapa | RAM (MB) |
|---|---|
| python + numpy + cv2 | 35 |
| `import openvino` / `ov.Core()` | 54 / 62 |
| tras `Legere()` (modelos aún sin compilar) | 62 |
| tras compilar doc_ori, det_tiny, textline_ori, rec_latin y 1 página | 1000 |
| tras 10 páginas | 1440 |
| aparece el layout V3 (página 13, orden «auto») | 2508 (+1070) |
| tras 20 páginas / pico | 2577 / 3160 |
| ONNX Runtime, mismas 20 páginas (final / pico) | 252 / 932 |

Omni (20 págs): pico base 1940. GT sube más porque dispara la red de layout V3 (orden `auto`); Omni no.

Qué hay dentro (microbancos `ovram_modelos.py`; E1 `ovram_e1.py`):
- Pesos y compilación son baratos: el rec cuesta +30 MB al compilar; el det +10-35 MB.
- Activaciones del det: la primera petición reserva ~340 MB con entrada 1536x1536 (~190 MB con 960x736); cada petición extra solo +36 MB. Es memoria por tamaño de entrada.
- Caché de ejecutores por forma (`CPU_RUNTIME_CACHE_CAPACITY`, por defecto muy grande): ~8 MB por forma distinta de entrada. En 20 págs se ven 70 formas de rec, 16 de textline_ori, 9 de det.
- E1 (RSS por página): las páginas 10-12 no traen formas nuevas y el RSS queda plano (1440.3 / 1440.7 / 1441.1); crece con cada forma nueva aunque sea chica y el máximo del det cambia solo 8 % en 20 págs. Es H2 (caché por forma), NO H1 (búfer del máximo por petición).
- Peticiones: se crean 4 por página (los hilos de página son nuevos y mueren), no se acumulan. H1 refutada también por E3 (pool: RAM +6 %).
- El salto grande y único es PP-DocLayoutV3 en OpenVINO: +1.07 GB al primer uso (compilar 3.7 s + activaciones).

## 2. Variantes (GT 2 iteraciones intercaladas; Omni 2 iteraciones)

Razón = variante/base por página emparejada (media geométrica, IC95 bootstrap). Menor que 1 = más rápida. CON CARGA: la máquina estaba al 100 % de CPU.

| variante | pico GT (MB) | razón tiempo GT | razón CPU GT | pico Omni (MB) | razón tiempo Omni | texto |
|---|---|---|---|---|---|---|
| base | 3165 | 1 | 1 | 1942 | 1 | - |
| `CPU_RUNTIME_CACHE_CAPACITY=8` | 2699 (-15 %) | 0.88 [0.79, 1.00] | 0.90 [0.80, 1.00] | 1627 (-16 %) | 0.99 [0.90, 1.09] | idéntico |
| `LEGERE_OV_SOLO_ORT=doclayout` (V3 en ORT) | 2450 (-23 %) | 1.07 [0.95, 1.20] | 1.06 [0.97, 1.16] | no carga V3 | - | idéntico |
| cap8 + V3 en ORT | 1960 (-38 %) | 1.06 [0.96, 1.16] | 1.06 [0.97, 1.16] | 1632 | 1.10 [1.01, 1.20] | idéntico |
| cap=0 (1 iteración) | 2709 | ruido | - | - | - | idéntico |
| cap=100 (1 iteración) | 2851 | 0.96 [0.82, 1.14] | - | - | - | idéntico |
| lote del rec a potencia de 2 (1 iteración) | 3019 (-5 %) | 1.11 [1.03, 1.21] | - | - | - | idéntico |
| pool de 3 peticiones (1 iteración) | 3364 (+6 %) | 1.07 [0.97, 1.17] | - | - | - | idéntico |
| `NUM_STREAMS=1` (1 iteración) | 3155 (0 %) | ruido | - | - | - | idéntico |
| ENABLE_CPU_PINNING=NO (microbanco rec) | sin cambio | - | - | - | - | - |
| ORT (referencia) | 932 | ~1 con carga | - | - | - | idéntico |

Microbanco del rec (84 formas, 3 hilos de OV): pico 981 MB por defecto; cap=32 598; cap=8 596; cap=0 651. Repetir las formas con cap=0 recompila (más lento); con 8 y 32 el costo fue parecido y ruidoso.

## 3. Decisión

- Ningún cambio de defecto: con la máquina cargada ningún IC95 cabe en ±3 %, así que no se puede afirmar «sin pérdida». Todo queda tras variables documentadas en `docs/CONFIGURACION.md`.
- Candidato a defecto en cuanto se mida quieto: `CPU_RUNTIME_CACHE_CAPACITY=8` (-15 % de RAM en ambos bancos, texto idéntico, límite superior de la razón de tiempo 1.00 en GT). Es una línea en `SesionOpenVINO.__init__` (`self._config.setdefault(...)`).
- Mayor palanca: layout V3 fuera de OpenVINO (`LEGERE_OV_SOLO_ORT=doclayout`, -720 MB en GT); falta medir su costo de tiempo quieto (1.06, IC [0.96, 1.16]).
- Refutados: pool de peticiones, lote a potencia de 2 (-5 % RAM, más lento), `NUM_STREAMS=1`, `ENABLE_CPU_PINNING`, cap=100 (casi no baja).
- Meta 0.5-0.8 GB NO alcanzada: lo mejor es 1.96 GB en GT y 1.63 GB en Omni. El piso es el arranque (1.0 GB tras la primera página: activaciones del det a tamaño de página + caché de formas del rec y textline). Bajar más exige reducir las activaciones del det (límite de lado, que cambia el texto) o un motor de inferencia distinto.

## 4. Re-medir con la máquina quieta

1. Razón de tiempo de `cap8`, V3-en-ORT y la combinación, IC95 dentro de ±3 % (GT y Omni, 3+ iteraciones). Si cumplen, `cap8` pasa a defecto y quizá V3-en-ORT.
2. RAM absoluta del extra con 8 núcleos (tabla 10.1.1 de la comparativa) tras el cambio.
3. Tiempo de arranque en frío con las palancas de abajo.

## 5. Reproducir

```
LEGERE_REPO_DATOS=<raíz del repo con datos> LEGERE_MODELOS=<modelos> PYTHONPATH=<copia de trabajo> \
python -I benchmark/con_tope.py --gb 8 -- <python con openvino> benchmark/velocidad/ab_ovram.py --py <python con openvino> \
  --banco gt --n 20 --iteraciones 2 --dir <salida> base= cap8=LEGERE_OV_PROPS=CPU_RUNTIME_CACHE_CAPACITY=8 \
  v3ort=LEGERE_OV_SOLO_ORT=doclayout
```
Desglose: `ovram_desglose.py`; E1: `ovram_e1.py`; microbancos: `ovram_modelos.py`.

## No probado

Reshape estático por cubeta (lo que cuesta es el número de formas; los anchos del rec ya van a rejilla de 64 px y quedan 70 formas por el tamaño del lote); `ENABLE_MMAP` (no aplica: el modelo se lee de bytes ya verificados por sha256); `Core` compartido (ya es uno por proceso).
