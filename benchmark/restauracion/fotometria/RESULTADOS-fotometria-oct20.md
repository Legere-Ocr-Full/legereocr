# Fotometría extrema: banco duro, oráculo y rescate por confianza (20-oct-2026)

**Alcance:** (1) banco duro y curva por intensidad, (2) oráculo, (3) rescate por confianza total (implementado, `LEGERE_FOTOMETRIA_RESCATE`), (4a) validación fuera de muestra.
(4b) vigilancia hecha (ver «Vigilancia»). Sin cerrar: detección sin reducir la página (xe, j8, e180+; `LEGERE_DET_LADO` mayor no probado).

Todo el banco es sintético (páginas `gt_033`..`gt_038` del GT de fase 0 degradadas); semillas 50000+.

## 1. Banco duro (`fotometria/banco_duro.py`)

31 condiciones x 6 páginas = 186 imágenes. Cada familia sube por escalones hasta el límite donde una persona con niveles todavía rescata:

| familia | escalones |
|---|---|
| contraste (rango papel-tinta en niveles) | r24, r14, r8, r5, r3 |
| viñeteo radial (profundidad) | v50, v70, v85, v93 |
| subexposición (ganancia) | s25, s14, s8 (papel 19 niveles) |
| sobreexposición con recorte (tinta 70, papel 250) | e140, e160, e180, e190 |
| papel de color | amarillo, azul, rojo, `kiso` (verde con tinta naranja de igual luminosidad: el gris ve ~10 niveles) |
| desenfoque (sigma 2.0/2.5/3.0) con rango 40 | d20, d25, d30 |
| JPEG fuerte (q 15/8/4) con rango 60 | j15, j8, j4 |
| combinaciones | xa (r18 + viñeteo 70), xb (sub 20 % + gradiente), xc (r10 + manchas 50 %), xd (amarillo tenue + viñeteo), xe (desenfoque 2.2 + r14 + JPEG 30) |

Primer hallazgo: el defecto de Legere pierde con Paddle en este banco (CER micro, 186 imágenes): **Legere 0.1887, Paddle 0.1074** (delta Paddle-Legere -0.0812 IC95 [-0.1159, -0.0493]). Lo del A.5 (0.0063 vs 0.0251) valía para el banco fácil de 132.

Curva por intensidad (186 imágenes, CER micro):

| cond | Legere defecto | Paddle | | cond | Legere defecto | Paddle |
|---|---|---|---|---|---|---|
| r24 | 0.0038 | 0.0044 | | e140 | 0.0116 | 0.0064 |
| r14 | 0.0045 | 0.0073 | | e160 | 0.0319 | 0.0250 |
| **r8** | **0.496** | 0.0213 | | e180 | 0.1315 | 0.1409 |
| **r5** | **1.000** | 0.389 | | e190 | 0.2706 | 0.2863 |
| r3 | 1.000 | 1.000 | | kam/kaz/krj | 0.0028 | 0.0028-0.0030 |
| v50..v93 | 0.0028-0.0030 | 0.0030 | | **kiso** | **0.208** | 0.0095 |
| s25 / s14 / s8 | 0.0033 / 0.0053 / 0.0103 | 0.0038 / 0.0055 / 0.0098 | | d20 / d25 / **d30** | 0.0048 / 0.0064 / 0.0327 | 0.0058 / 0.0080 / 0.0109 |
| j15 / **j8** / j4 | 0.0164 / 0.161 / 1.49 | 0.0098 / 0.0985 / 0.845 | | xa / xb / **xc** / xd / **xe** | 0.011 / 0.005 / 0.413 / 0.003 / 0.508 | 0.009 / 0.006 / 0.081 / 0.004 / 0.324 |

Donde Legere se cae primero: rango papel-tinta <= 8 (la bandera `tinta_tenue` y el piso `_RANGO_MIN=6` de `pre/niveles.py` lo dejan sin tratar), papel de color isoluminante (el gris pierde la tinta y el aplanado la empeora), sombra + tinta muy tenue (xc: el aplanado borra la tinta), desenfoque fuerte (d30) y JPEG muy fuerte. Viñeteo, subexposición y papel de color normal están resueltos.

## 2. Oráculo (`fotometria/oraculo.py`, `recetas_duras.py`, `resumen_oraculo.py`)

36 recetas (niveles por zona, aplanado, estirado global, gamma 0.5/0.7/1.4/2, CLAHE 2/4/8, curva S, logaritmo, afilado, NLM, tophat, Sauvola, umbral adaptativo, canal de máximo contraste, PCA de color, ampliar 1.5x, y combinaciones), cada una leída SIN `pre` sobre 3 páginas x 31 condiciones = 93 imágenes (3 441 lecturas). CER micro:

| método (93 imágenes, páginas 033-035) | CER |
|---|---|
| Legere defecto (con `pre`) | 0.1985 |
| Paddle | 0.1250 |
| mejor receta fija sin `pre` (`pca_niv`) | 0.0878 |
| **oráculo** (mejor receta por imagen, elegida con la verdad) | **0.0683** |
| selección por confianza total (`sumconf`) entre las 36 | 0.0710 |

Tres lecciones: (a) hay mucho por ganar con lo que ya existe (0.1985 a 0.0683, el 66 %); (b) elegir por confianza total (largo x confianza) llega a 0.0710, casi el oráculo (confirma el hallazgo del 18-oct); (c) el aplanado + niveles gana en 34 de 93 imágenes, pero ninguna receta única sirve: el defecto falla por MAL DISPARO (no aplica niveles cuando el rango es 4-14 ni cuando hay sombra con tinta tenue) y por aplanar donde no debe.

Subconjunto avaro (`subconjunto.py`, selección por confianza total): k=1 `pca_niv` 0.0878; k=2 +`niv_g07` 0.0772; k=3 +`niv_cl2` 0.0742; k=4 +`apl_cl4` 0.0723; k=5 +`glob_g07` 0.0716 (oráculo del subconjunto 0.0708); k=10 0.0702. Con 5 recetas queda al 4 % del oráculo de 36.

## 3. Rescate por confianza (`legereocr/pre/rescate.py`, `api.py` paso 8a)

Idea: la página de fotometría extrema se lee con 5 recetas candidatas (`niv`, `niv_g07`, `niv_cl2`, `apl_cl4`, `glob_g07`, todas sobre el componente principal de color y con el estirado global como respaldo cuando el rango es menor que el piso de niveles) y gana la de mayor confianza total, **incluida la lectura que ya se tenía**. Se dispara si el rango papel-tinta < 100, o está subexpuesta, o tinta tenue, o sombra fuerte, o la primera lectura sale floja (`prop_conf_baja` > 0.35, el umbral del nivel 2). Una lectura de rescate solo vale con confianza total >= 25 y tras 2 lecturas sin llegar se abandona (páginas vacías).

Falsos positivos medidos (`paginas_vacias.py`, 7 páginas sin texto con ruido, sombra, mancha, oscuras): la primera versión leía 20 caracteres de basura en un papel con ruido; con el mínimo de 25 todas leen 0 caracteres con rescate y sin él. Costo en una página vacía: +2 lecturas (~3 s con la máquina cargada).

Progreso del defecto, páginas 033-035 (93 imágenes, mismo banco del oráculo):

| versión | CER micro | delta vs defecto (IC95 pareado) |
|---|---|---|
| defecto | 0.1985 | |
| a) disparo por contraste < 60 / oscura / tenue | 0.1280 | -0.0705 [-0.1333, -0.0129] |
| b) + lectura floja (`prop_conf_baja` > 0.35) | 0.1078 | -0.0907 [-0.1474, -0.0431] |
| c) + mínimo 25, salida temprana, contraste < 100 | 0.1076 | -0.0909 [-0.1477, -0.0433] |
| Paddle | 0.1250 | -0.0735 [-0.1211, -0.0334] |
| oráculo de 36 / selección | 0.0683 / 0.0710 | |

**Fuera de muestra** (páginas 036-038, 93 imágenes NO usadas para elegir recetas ni umbrales): defecto 0.1805, rescate **0.0997**, Paddle 0.0928; delta rescate-defecto **-0.0808 IC95 [-0.1356, -0.0364]**.
Con el disparo por sombra (`iluminacion_desigual`), familias de sombra/viñeteo/color (v50-v93, xa-xd, kam, krj; 60 imágenes de las 6 páginas): 0.0450 a 0.0132 (-0.0318 [-0.0671, -0.0071]); xc 0.413 a 0.099; v* y xd sin cambio.

Lo que queda: r3 (0.19 vs oráculo 0.19: sin tinta casi), xe y j4/j8 (desenfoque o JPEG destruyen el trazo; ni el oráculo baja de 0.50/0.70/0.16), e180/e190 (información recortada: oráculo 0.136/0.343), y los casos donde Paddle gana aún (e140/e160, d30, j8, xe) por no reducir la página al detectar.

## Costo

El rescate agrega hasta 5 lecturas completas SOLO a las páginas que dispara. En el corpus real (238 páginas escaneadas, solo conteos): contraste < 100 en 31 (13 %, casi todas en blanco o casi: contraste < 10 en 23), sombra fuerte en 12, 15 con alguna de las cuatro banderas clásicas. Con las páginas vacías abandonando a las 2 lecturas, el costo se mide solo en el banco duro (con la máquina cargada no hay cronometraje fiable; en XFUND y SmartDoc el rescate no se dispara o no cambia nada). En el banco duro, `s/img` pasó de 4.6 a 17-26 s con la carga actual (las imágenes disparadas hacen 6 pasadas).

## Vigilancia (rescate encendido frente a apagado)

Margen `GANANCIA_MIN=1.05`: una receta reemplaza la lectura previa solo si la supera en 5 % de confianza total (así una página limpia con sombra sale intacta).

| banco | off | on | delta |
|---|---|---|---|
| GT 172 limpia / leve / media | 0.0319 / 0.0328 / 0.0323 | idéntico | 0 |
| GT 172 fuerte | 0.1189 | 0.0968 | |
| GT 172 TODO | 0.0540 | 0.0484 | -0.0055 [-0.0121, -0.0008] |
| 30 fotos SmartDoc (reales) | 0.0549 | 0.0546 | -0.0003 [-0.0010, +0.0000] |
| XFUND 250 | texto idéntico en 250 de 250 | | 0 |
| 13 casos | 3 con error, los mismos | los mismos 3 | 0 |
| banco duro pág. 033-035, con margen y sombra | rescate sin margen (c) 0.1076 | 0.1186 | +0.0109 [-0.0118, +0.0462] (no significativo; c no tenía disparo por sombra) |

Suite `pytest -m "not slow"`: 2152 passed, 16 skipped. La imagen limpia sale intacta (limpia, leve y media idénticas).

## Reproducir

```
.venv\Scripts\python.exe -X utf8 benchmark\restauracion\fotometria\banco_duro.py --salida <dir>          # LEGERE_CORPUS_GT = corpus del repo principal si es un copia de trabajo
medir_banco.py --banco <dir>\banco.json --salida defecto.jsonl [--env LEGERE_FOTOMETRIA_RESCATE=0]
medir_paddle_banco.py   (venv de Paddle)       oraculo.py --banco ... --paginas gt_033,gt_034,gt_035
resumen_oraculo.py oraculo.jsonl      subconjunto.py oraculo.jsonl --k 10      puntuar.py --banco b.json a=...jsonl b=...jsonl
paginas_vacias.py --salida <dir>      contar_banderas_reales.py --raiz corpus real A --salida r.json
```
Todas las corridas pesadas con `benchmark/con_tope.py --gb 8` del repo principal.
