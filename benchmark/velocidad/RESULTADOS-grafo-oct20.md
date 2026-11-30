# Cirugía del grafo ONNX — resultados (20-oct-2026)

**Sin resolver:** (a) cifra de velocidad con la máquina quieta,
(b) validar el pliegue en los rec multilingües (`ch/arabic/...`, exportan las constantes como nodos `Constant` y
el patrón no casa: hoy quedan intactos), (c) subir ORT a >= 1.30 en el venv.

Código: `legereocr/motores/grafo.py`, enganche en `motores/sesiones.py`,
`LEGERE_GRAFO=0` lo apaga (`docs/CONFIGURACION.md`). Tiempos «con carga» (otros procesos en la máquina): valen las razones.

## Descomposición (por qué ORT no lo funde)

Rec latin v5 mobile, perfil de ORT 1.26 (`ORT_ENABLE_ALL`, 8 hilos): cada capa de PP-LCNetV3 es
`Conv -> Add(sesgo) -> [Mul a, Add b] -> HardSwish -> [Mul a2, Add b2] -> Conv`, con `a,b` escalares
(«learnable affine block») y 191 `Identity` por medio. En el grafo optimizado quedaban 88 Mul, 68 Add,
28 HardSigmoid (el HardSwish se expande a HardSigmoid+Mul) y 67 Reorder: el `Add`/`Mul` escalar no tiene variante
NCHWc (`NchwcTransformer`: `Mul` solo si el otro operando es constante `[C,1,1]`; `Add` solo si ambos son NCHWc),
así que cada afín cuesta una pasada por memoria **y** un par ReorderOutput/ReorderInput. Además `ConvMulFusion` espera
la constante como 2.º operando y aquí viene como 1.º.

## Transformación (exacta en aritmética real)

1. Quitar `Identity`.
2. `Conv -> Add(cte) -> Mul(cte) -> Add(cte)` => una `Conv` (pesos y sesgo escalados): 88 pliegues.
3. `X -> Mul(a) -> Add(b) -> Conv`: `a` entra en los pesos; si la conv no rellena (1x1, 12 casos) `b` entra en el sesgo
   (`b*sum(W)`); si rellena con ceros (dw 3x3/5x5, 13 casos) plegar `b` sería inexacto en los bordes, así que queda
   `Add(b/a)` (`conv(h + b/a; a*W) = conv(a*h + b; W)` también con relleno) **expresado como `Conv` depthwise 1x1
   de peso 1** (el `Add` escalar rompía NCHWc con 2 reorders; la conv no).
4. `ReduceMean(axes=[2,3])` -> `GlobalAveragePool` (existe, **no se aplica por defecto**, ver det).

Resultado ORT 1.26: reordenamientos 22 % -> 3 %, Mul/Add/HardSigmoid de 55 % a ~45 %. Con **ORT >= 1.30**
(`TryFuseNchwcHardSwish`) el diamante HardSigmoid+Mul ya en NCHWc se funde en la Conv: 158 ms vs 418 ms
del original en la misma pasada 16x3x48x480 (1.27-1.29 no lo funden; medido).

## Equivalencia

- 1448 líneas reales (30 imágenes del corpus GT, tensores capturados del rec): máx. |dif| de probabilidad
  **2.0e-3**, **0 discordancias de argmax en 138 424 pasos** (ORT 1.26 y 1.31). ORT 1.26 vs 1.31 sobre el original: diferencia 0.
- **CER GT 172** (`correr_legere.py`, equilibrado, `legere-nivel2`, un motor fresco por corrida): con cirugía **0.04751**,
  sin ella **0.04768** (= 0.0477 del equipo). Delta -0.00017, IC95 pareado por base [-0.00065, +0.00012], no significativo;
  4 de 172 imágenes cambian de texto. Repetida (con/sin GAP en el det): idéntico.
- Modelo sintético (tests): iguales a 1e-5 con relleno 3x3 y 5x5; el caché de grafos separa `+grafo1` de lo demás.

## Velocidad (A/B intercalado por `crear_sesion`, caché caliente, 8 hilos, CON CARGA)

| caso | ORT 1.26 | ORT 1.31 |
|---|---|---|
| rec, 10 lotes reales (razón mediana / mínimo) | **0.67 / 0.70** | **0.52 / 0.61** |
| rec, lote aleatorio 16x480 | 0.51 / 0.62 | |
| det v6 tiny con GAP | 0.72-0.94 / 0.89-1.03 (ruido) | 1.16 / 1.0 (ruido) |

El det no gana de forma demostrable (su SE usa `Mul` por una compuerta dinámica, que sigue obligando a reordenar;
ORT no tiene variante NCHWc para ese `Mul`). `reducemean_a_gap` queda disponible pero **fuera del default**.
EXTENDED (sin NCHWc) con el modelo original: ~0.88 del tiempo de ALL en rec (dos corridas no intercaladas); con la cirugía ALL es mejor.

## OpenVINO (extra `[rapido]`)

Ya funde estos patrones: el original va a 67 ms (mínimo) y el plegado no lo mejora (1.09x, peor por la conv 1x1).
La cirugía se aplica **solo en la ruta ORT** (el camino OpenVINO se resuelve antes).

## Otras ideas

- HardSigmoid+Mul con segunda Conv de activación fundida (en ORT 1.26): duplica el cómputo; descartada sin medir.
- Rec v6 (tiny/small/medium) y `textline_ori`: solo hay sesgos que ORT ya funde; se dejan intactos.
- Un operador fundido (custom op) cerraría lo que falta en ORT < 1.30; fuera de alcance .

## Veredicto

**Adoptar por defecto** para el rec latin (sin pérdida medible, 0.5-0.7x del tiempo del rec con carga). Requiere el
paquete `onnx` (sin él se carga el original en silencio): proponer `onnx` como dependencia o extra. Subir ORT del
venv a >= 1.30 duplica el efecto; no lo toqué (cambia toda la numérica del repo).

## Reproducir

```
python benchmark/velocidad/ab_grafo.py rec 14      # LEGERE_MODELOS=<modelos>
python benchmark/fase0/correr_legere.py --perfil equilibrado --configs legere-nivel2 --sin-repeticiones   # con/sin LEGERE_GRAFO=0 (ENV_BASE)
python -m pytest -q tests/test_grafo.py
```
