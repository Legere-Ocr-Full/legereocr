# Los 13 casos reales: diagnóstico de c04b, c04d y c04e (20-oct-2026)

**Alcance:** diagnóstico por caso, oráculos por etapa, arreglos validados con IC95 y techo de
c04b/c04e. Resultado: **c04d y c04b** pasan con un modo opt-in nuevo (`LEGERE_BEAM=texto` con dominio); **c04e es
imposible con los modelos actuales**. Ningún arreglo general sin dominio pasa c04d sin romper otro caso.

Regla de datos: los casos son recortes reales de un usuario; aquí solo hay «pasa/falla», métricas y causas en términos
genéricos. Las lecturas y recortes viven en la carpeta gitignorada de los casos.

Los experimentos exploratorios (monkeypatch, oráculos) no se versionan; sí `benchmark/casos/banco.py` (GT 172 y XFUND).

## 1. Diagnóstico

| caso | letra | etapa donde se pierde | evidencia |
|---|---|---|---|
| c04d | clara, borrosa, ~12 px sobre fondo gris | **reconocimiento, decisión marginal** | log P(verdad) = -0.3 nats con la caja cruda del detector; la lectura confiada (media 0.99) del pipeline cambia una letra por otra de forma parecida en un solo fotograma CTC (0.89 contra 0.11) |
| c04b | negrita condensada | **reconocimiento (modelo casi acierta)** | log P(verdad) = -1.1 nats (mejor geometría); dos letras de trazo parecido empatadas en un fotograma (0.57 contra 0.41) |
| c04e | escaneo muy degradado | **reconocimiento (modelo lejos)** | log P(verdad) = -10.0 nats en el defecto y -8.2 en el mejor caso (ver §2) |

Descartados como origen (medidos en este tema): detección (las cajas son correctas; la caja cruda ya lee bien c04d),
orientación (el giro se verifica con el rec: `orientacion_verificada=False`, sin giro), preprocesado (con `LEGERE_PRE=0`
el resultado de los tres no cambia), unión y orden (una sola línea por caso).

### Qué hace distinto Paddle en c04d (ingeniería inversa)

- Paddle v5-mobile usa **el mismo modelo de reconocimiento** que el defecto de Legere (`latin_PP-OCRv5_mobile_rec`) y un
  detector móvil; sin orientación ni desdoblado. Su polígono (28x170 px, ligeramente inclinado) pasado por el rec de Legere
  **sigue fallando** (confianza 0.943), y el recorte propio de Legere (25x178) también. Cambiar solo el ancho del lienzo
  de 320 a 480 hace pasar el mismo recorte. No es un umbral ni un redimensionado: es una decisión marginal del reconocedor
  que en Paddle cae del lado bueno por diferencias numéricas del ejecutor y del lienzo. Con el mismo modelo, Paddle v5-mobile
  «pasa» c04d por el lado de la decisión en que cae, no por un procesamiento mejor; v5-server y v6 pasan con otros pesos
  (el rec v6 de Legere también lo pasa, §2).
- Sensibilidad medida de Legere a la geometría de la línea (misma imagen, 17 variantes de caja por caso):
  c04d acierta en 12 de 17 (falla si la caja se ciñe a 0.6-0.8 de la altura o se ensancha 10-20 %); c04b y c04e no acierta
  en ninguna.

## 2. Oráculos por etapa

| oráculo | c04b | c04d | c04e |
|---|---|---|---|
| 10 geometrías de caja (alto 0.8-1.25x, ampliación 2x) con `rec_latin` | falla | pasa | falla |
| mejor log P(verdad) en esas 10 geometrías, `rec_latin` | -1.1 | -0.0 | -10.0 |
| ídem, `rec_v6_medium` | -0.5 | -0.0 | -8.2 |
| ídem, `rec_v6_small` | -2.4 | -0.0 | -8.8 |
| ídem, `rec_zh_server` / `rec_v5_server` | -2.0 | -0.8 | -12.5 |
| ídem, `rec_v6_tiny` / `rec_zh` | -1.8 / -6.7 | -0.9 / -0.4 | -17.6 / -14.2 |
| lectura directa con cada reconocedor del catálogo, escalas 1x/2x/3x | 0 de 21 | 8 de 21 (los 3 v6 pasan en casi todas las escalas; los demás no) | 0 de 21 |
| 13 casos con `rec_v6_small` o `rec_v6_medium` | 11/13 (fallan c04b, c04e) | | |

Techo de c04e: 7 reconocedores x 10 geometrías dan como mejor caso -8.2 nats (probabilidad ~3e-4). **Con lo que hay no
se alcanza ni con oráculo por caso.** Las letras están fundidas por el escaneo; solo un léxico de dominio a distancia
de edición 3 podría adivinarlo (no implementado: 3 de 12 letras corregidas por un léxico es una apuesta con falsos
positivos en cualquier otro texto) o un reconocedor reentrenado con escaneos degradados.
Techo de c04b: el modelo lo tiene a ~1 nat; un reconocedor v6 más grande lo acerca (-0.5) pero lee otra letra de más.

## 3. Arreglos probados (todos con los 13 casos; los que avanzan, con GT 172 y XFUND)

| idea | 13 casos | veredicto |
|---|---|---|
| margen del ajuste vertical 0.05-1.0 (defecto 0.15) | 0.05: pasa c04d pero falla c01c; >= 0.3: falla c02a; 10/13 a 8/13 | **refutado**: c04d se gana a costa de otro caso; es ruido de geometría, no una calibración |
| sin ajuste vertical y sin preprocesado | 9/13 (c04d pasa; fallan c01c, c02a) | **refutado** |
| `LEGERE_PARTIR_REGLAS=0` / `LEGERE_AJUSTE_VERTICAL=0` / `LEGERE_PRE=0` por separado | 6/13, 8/13, 10/13 | los dos primeros siguen siendo necesarios; el tercero no cambia nada |
| relectura con 4 vistas (borde repetido +15 %, recorte -8 %, ancho 0.94 y 1.06) de las líneas con un carácter ambiguo y reevaluación CTC de los candidatos (suma de log P entre vistas o voto) | 8/13 (ambos) | **refutado**: no corrige c04d (todas las vistas heredan la caja ceñida) y rompe dos casos de cifras |
| otros reconocedores del catálogo | `rec_v6_small`/`medium` 11/13; `tiny`, `v5_server` 9/13 | `rec_v6_small` ya es una opción del catálogo (empata el CER, benchmark/catalogo); no se vuelve defecto sin mejora significativa |
| **beam con LM del dominio en líneas sin cifras** (`LEGERE_BEAM=texto`, con `dominio=`) | **12/13** (pasan c04b y c04d) | **opt-in** (§4) |
| beam `siempre` con dominio, sin guarda | 9/13 (rompe 3 casos de cifras) | refutado, como ya estaba |

## 4. `LEGERE_BEAM=texto` (opt-in)

Con `dominio=` o `lm_ruta=`, el beam re-decodifica **toda línea cuya lectura greedy no trae dígitos** (los errores
confiados de letras no los coge el modo `dudosas`, que mira solo la confianza) y **descarta** el resultado si introduce
un dígito o si cambia más de 2 letras (sustituciones puntuales, misma longitud). Sin LM ni dominio no hace nada.

Primera versión (sin la guarda de sustitución puntual): el LM de dominio reescribe palabras en texto general y XFUND
empeora con significancia (CER libre 0.0672 a 0.1047, F1 laxo 0.922 a 0.892). La guarda lo resuelve.

| banco | referencia | `dominio` + `beam=texto` | dif (IC95 pareado) |
|---|---|---|---|
| 13 casos | 10/13 | **12/13** | +c04b, +c04d |
| GT 172, CER micro | 0.0477 (sin dominio), 0.0475 (dominio por defecto) | 0.0473 | -0.0002 [-0.0004, -0.0001] contra sin dominio; contra dominio por defecto -0.0000 [-0.0003, +0.0004] n.s. |
| GT 172 por nivel (dif contra sin dominio) | limpia 0.0260, leve 0.0271, media 0.0264, fuerte 0.1112 | 0.0260, 0.0268, 0.0259, 0.1106 | todas <= 0, media y fuerte significativas |
| XFUND CER libre | 0.0673 (sin dominio y con dominio 0.0672) | 0.0673 | n.s. |
| XFUND F1 laxo | 0.9220 | 0.9213 | -0.0007 [0.0001, 0.0013] (significativo, minúsculo) |

**Veredicto: opt-in, no defecto.** Pasa la regla de no pérdida en GT 172 y 13 casos y es neutro en CER de XFUND, pero
XFUND F1 baja 0.0007 con significancia y la ganancia solo se ve en dos casos de dominio (no hay corpus legal con verdad
fina donde medirla más). Recomendado para quien ya use `dominio="es-legal"` con documentos legales. Costo: una
decodificación beam por línea sin cifras (no medido con carga; el modo `siempre` ya se había medido caro). Variable en
`docs/CONFIGURACION.md` (`LEGERE_BEAM`, valor `texto`).

## 5. Reproducir

```
# 13 casos (desde la raíz del repo, con los casos en benchmark/validacion/casos13/)   # no publicado
python benchmark/validacion/casos13/probar.py   # no publicado
LEGERE_BEAM=texto python benchmark/validacion/casos13/probar.py --dominio es-legal   # no publicado
# GT 172 y XFUND (LEGERE_DATOS_RAIZ, LEGERE_XFUND_TRABAJO, LEGERE_MODELOS; bajo benchmark/con_tope.py --gb 8)
python benchmark/casos/banco.py correr gt SAL.json --kw '{"dominio":"es-legal","beam":"texto"}'
python benchmark/casos/banco.py correr xfund SAL.json --kw '{"dominio":"es-legal","beam":"texto"}'
python benchmark/casos/banco.py comparar gt A.json B.json
```

Tests: `tests/test_decodificacion.py` (modo `texto`: sin cifras, guarda de dígitos y de sustitución puntual).
Suite rápida: 2160 passed, 15 skipped; 2 pruebas de plazo de tiempo (VLM y TIFF) fallaron por la carga de la máquina y
pasan solas (no tocan este cambio).
