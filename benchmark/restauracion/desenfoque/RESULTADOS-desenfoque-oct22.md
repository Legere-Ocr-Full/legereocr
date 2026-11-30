# Desenfoque (foco y movimiento): deconvolución pensada para texto (22-oct-2026)

**Alcance:** H0-H4 más orden de pasos, parada de Morozov y compuerta `es_borrosa`. Integración opt-in
(`LEGERE_DESENFOQUE=1`, `legereocr/pre/desenfoque.py`). Sin medir: contraste con `tv_jpsf` (deconv_calco) en este banco; UVDoc (no se midió);
letras que cambian de clase, huecos y uniones nuevas (solo se midió CER).

Rama `desenfoque`. Todo sintético salvo SmartDoc-QA (30 fotos reales, banco público). Páginas `gt_029..gt_043` del GT de fase 0.
**AJUSTE** = gt_029..035 (7 páginas x 14 condiciones = 98), **PRUEBA** = gt_036..043 (8 x 14 = 112), semillas 70000+ y 91000+ (nuevas).
Modelo del banco: el de `fotometria/banco_duro.py` (papel 235, tinta 195, x0.6, ruido 2, JPEG 85). Condiciones: gaussiano d20..d40
(sigma 2.0 a 4.0 en página completa), movimiento m<largo>_<ángulo> (5 a 25 px finales), disco f20/f30, por zonas z10_35/z35_10
(sigma de 1.0 a 3.5 de arriba a abajo) y combinadas q30 (d30 + poca luz x0.25) y w30 (d30 + sombra 55 %).
CER micro, IC95 bootstrap pareado por imagen (2000x, semilla 42). Tiempos "con carga" (8 procesos en el servidor).

## H0: el cuello en d30 NO es la resolución del detector (AJUSTE; d30 d35 d40 f30 z35_10; n=35)

| método | CER |
|---|---|
| Legere por defecto | 0.1010 |
| detector+reconocedor directos, lado 1754 / 2560 | 0.2399 / 0.2380 (sin pre ni post; el lado mayor no cambia) |
| `LEGERE_DET_DPI=300` (detector a más resolución) | 0.0936 (delta -0.0074 [-0.0289, +0.0191], n.s.) |
| ORÁCULO de cajas (cajas de la página limpia, texto leído de la borrosa) | 0.0529 (delta -0.0481 [-0.0803, -0.0191]) |
| techo: limpia | 0.0007 |

En este banco no se reduce la página al detectar (ya viene a 1530x1980). Subir el lado del detector no sirve. El desenfoque cuesta la mitad
en cajas (el oráculo de cajas recupera 0.048) y la otra mitad en el reconocedor. **Veredicto: es el desenfoque, no la resolución.** Sobre
páginas de 300 dpi originales (donde sí se reduce al detectar) no se probó.

## H1: techo de la deconvolución con la PSF VERDADERA

Proxy (PSNR contra la limpia, recorte de 640 px, 1 página): RL 30 it +2.8 dB, RL-TV +2.7, Wiener K=0.03 +1.9, L0 (mu 0.002, lam 0.01) +3.3 en d30/d40;
en movimiento L0 +2.2 (m15_0) y +2.4 (m25_30). Un lam o mu altos (mu 0.008 o más) EMPEORAN la foto.
CER (AJUSTE, 3 páginas, n=42, PSF verdadera, salida recortada a [tinta, papel]):

| método | CER | delta vs defecto |
|---|---|---|
| Legere por defecto | 0.1953 | |
| Wiener K=0.03 | 0.0633 | -0.1321 [-0.2123, -0.0633] |
| **L0 de texto (Pan 2014)** | **0.0179** | **-0.1774 [-0.2731, -0.0879]** |

PRUEBA (n=112, PSF verdadera, L0): 0.0391 contra 0.2364 del defecto, delta -0.1974 [-0.2595, -0.1412]. **La línea vive.** Richardson-Lucy con TV
(la variante `v2@den=deconv` de trazos: 15 it, lam 0.02) con PSF CIEGA da 0.1621 en PRUEBA (delta -0.0743 [-0.1057, -0.0465]): mejora, pero la mitad que L0.

## H2: PSF ciega propia del texto (`psf_ciega.py`)

* **Perfil del borde (ESF) por derivadas a dos escalas** (varianza de la PSF por dirección): refutado. Sesgo de +-30 % en gaussianas y no distingue
  movimiento (covarianza estimada 1.1 a 3 contra 20 a 40 real).
* **Búsqueda de PSF por criterio de restauración** (tonos intermedios, L1/L2 del gradiente): acierta el sigma, pero tarda 45 s por página y confunde
  movimiento con gaussiano: abandonado.
* **Caída del espectro de potencia respecto del texto limpio** (banda 0.11-0.14 ciclos/px): sigma estimado 1.12/1.41/1.71/2.03/2.32 contra 1.2/1.5/1.8/2.1/2.4 de verdad.
  Calibrado SOLO con las páginas de AJUSTE; 8 recortes de 256 px de máxima tinta, 0.3 s; se aplana el fondo antes (depende de la iluminación).
* **Movimiento por cepstrum** (pico negativo del anillo 3-40 px) más **anisotropía de potencia** (cuña perpendicular menos paralela, umbral 0.68; los
  isótropos dan < 0.6): largo (sesgo +1.6 px corregido) y ángulo. En PRUEBA separa movimiento de foco salvo m15_0 (1 de 8).
* Conjunto (AJUSTE, n=98, L0 ciego): 0.0350 contra 0.2303 (delta -0.1953 [-0.2599, -0.1404]).

PRUEBA (n=112), CIEGO contra VERDADERO: L0 con PSF ciega **0.0506**, L0 con PSF verdadera 0.0391, defecto 0.2364, Paddle 0.2013.
delta ciego-defecto -0.1858 [-0.2453, -0.1309]. Por condición (PRUEBA; defecto / ciego / verdadero / Paddle): d30 .033/.014/.012/.013;
d35 .127/.028/.027/.016; d40 .329/.061/.077/.045; m10_45 .543/.013/.015/.115; m15_0 .977/.277/.119/.866; m25_30 .999/.187/.199/.981; f30 .028/.023/.011/.012.
Paddle gana poco en gaussianas fuertes (d35, d40) y es inútil con movimiento; Legere con deconvolución lo gana por un orden de magnitud.
Pierde: m5_0 (movimiento corto estimado como gaussiano) 0.018 a 0.033; d20/f20 sin cambio. Techo (limpia) 0.0007.

## H3: PSF por zona (franjas horizontales): sin ganancia

PRUEBA, n=32 (z10_35, z35_10, d30, f30): 4 franjas con mezcla en los solapes 0.0131; una PSF global 0.0140; defecto 0.0208 (franjas-defecto
-0.0078 [-0.0151, -0.0024]; franjas-global del orden de -0.001, n.s.). Una sola PSF cubre el gradiente de este banco; no justifica la complejidad.
En foto real queda sin medir.

## H4: compuerta por diagnóstico (`nitidez.py`, `roc.py`, `roc_escala.py`)

Medidas: ancho de borde 10-90 %, fracción de tonos intermedios junto a los bordes (**medios**), razón de oscuridad trazo fino/grueso, fracción de
esqueleto "pleno" (>= 85 % de la tinta), varianza a lo largo del esqueleto, halo. Negativos (7 clases): limpia, letra de 5-8 px (x0.4), 150 dpi (x0.5),
negrita (erosión), fina (dilatación), térmica de recibo (rango 65, ruido 4, desenfoque 0.6) y tinta pálida (rango 30). Positivos: d25-d40, f30, m10_45, m15_0, m25_30.
AUC (AJUSTE / PRUEBA): medios 1.000 / 1.000; varianza del esqueleto 1.000 / 1.000; pleno 1.000 / 1.000 (invertido); ancho de borde 1.000 / 0.995;
razón fino/grueso 0.97 / 0.95 (invertida; con su umbral solo 59 % de sensibilidad, falla en movimiento); halo 0.81 / 0.86.
`medios` > 0.476 (umbral = máximo de los negativos en AJUSTE): sensibilidad 1.000 en PRUEBA y **falsos positivos 0 de 8 en cada una de las 7 clases de nítidas**.
La razón fino/grueso (idea del usuario) sí separa foco de tinta pálida (0.91 contra 0.6) pero `medios` basta y es más barata.
Escala: el umbral vale a la escala de calibración (lado largo 1980 px). Una página de 300 dpi se reduce a 1980 antes de medir; una menor NUNCA se amplía (ampliar
suaviza y daba 25-29 % de falsos positivos en la clase "letra de 5-8 px"; sin ampliar, 0 %).
Real: en 30 fotos SmartDoc-QA 1 sale borrosa (la desenfocada de verdad: ancho de borde 5.5 contra 2.5-3.5) y 29 nítidas. Matriz de puntos: sin banco, no medida.

`es_borrosa(img) -> (bool, puntaje, diag)` en `legereocr/pre/desenfoque.py`: sin modelos, 0.34 s en una página de 3.9 Mpx con carga, no modifica `img`
(quien la use deja la página nítida bit a bit igual).

**Parada de Morozov** (`deconv.l0_morozov`, AJUSTE n=98): el residuo de retroproyección del L0 queda en 3.2 a 3.6 veces el ruido (Immerkaer) en TODAS las
imágenes, con cualquier lam: el prior L0 nunca llega al nivel del ruido, así que el criterio elige siempre el lam más bajo y **queda corto 93 de 93**; CER 0.1814 contra 0.0350
con los parámetros fijos: **refutado** como parada del L0. Sobre-corrección en las 93 aplicadas: halos mayores que antes 0; razón fino/grueso > 1 (los finos superan a los
gruesos) 0; la razón mejora en 61 (0.63 a 0.74 de mediana). No se pasa nunca; en parte se queda corto (tonos intermedios restantes 0.48, en el umbral). Más fuerza empeora el CER: el punto fijo es el mejor medido.

## Orden: deconvolución antes o después de las recetas (AJUSTE; 7 páginas x {q30, w30, q00, w00} = 28)

| orden | q30 (desenf.+poca luz) | w30 (desenf.+sombra) | q00 (poca luz, nítida) | w00 (sombra, nítida) | TODO |
|---|---|---|---|---|---|
| defecto (recetas del pipeline, sin deconvolución) | 0.2897 | 0.0639 | 0.0049 | 0.0016 | 0.0900 |
| A: deconvolución sobre la imagen cruda y luego recetas | 0.3236 | 0.5853 | 0.0049 | 0.0016 | 0.2288 |
| B: recetas y luego deconvolución | 0.2697 | 0.1667 | 0.0046 | 0.0011 | 0.1105 |
| C: aplanar el fondo (razón) y luego deconvolución | 0.6209 | **0.0245** | 0.0087 | 0.0020 | 0.1640 |
| **E: poca luz -> B; si no -> C** | 0.2697 | 0.0245 | 0.0046 | 0.0016 | **0.0751** (delta -0.0149 [-0.0313, -0.0028]) |

La hipótesis "primero, sobre intensidad lineal" se cumple CON sombra: aplanar por razón y luego deconvolucionar da 0.0245 contra 0.0639 del defecto; la deconvolución sobre la
imagen cruda con sombra la destroza (0.585) porque papel y tinta dejan de ser dos niveles. NO se cumple con poca luz: el aplanado multiplica el ruido y la deconvolución lo
amplifica (C 0.62); ahí gana "recetas primero" (B 0.2697, no significativo frente al defecto). La versión integrada hace C, y con papel < 100 de brillo (poca luz) no toca la
página (quedan las recetas del pipeline). La composición B no está en el pipeline integrado.

## Integración (opt-in `LEGERE_DESENFOQUE=1`)

`pre/desenfoque.py` más un gancho al comienzo de `pre.recetas.corregir` (antes de la perspectiva de foto y del reescalado). Piezas separadas y reutilizables:
`medir_borrosidad`, `es_borrosa`, `estimar_psf(gris, escala) -> (kernel | None, info)` (PSF para el calco: float32, suma 1, en px de la imagen original, `info.tipo` gauss/mov/nitida)
y `deconvolucionar(gris, kernel)`. Compuertas: borrosa por `medios`; papel >= 100; 0.4 <= escala <= 1.1; letra <= 45 px a escala de calibración; <= 16 Mpx.

| medición | defecto | con `LEGERE_DESENFOQUE=1` |
|---|---|---|
| GT 172 (4 variantes x 43), CER | 0.0539 | 0.0539 (delta 0.0000 [0, 0]: ninguna página tocada) |
| SmartDoc-QA, 30 fotos reales | 0.0572 | 0.0553 (delta -0.0019 [-0.0069, 0.0000]; cambia 1 de 30, la desenfocada) |
| PRUEBA sintética (112) | 0.2364 | 0.0641 (delta -0.1723 [-0.2300, -0.1209]); versión externa 0.0506 |
| AJUSTE (98) | 0.2303 | 0.0496 |

La versión integrada pierde frente a la externa en movimiento (m15_0 0.350 contra 0.277; m25_30 0.331 contra 0.187): diferencia sin explicar (el pipeline vuelve a aplicar sus recetas
sobre la imagen restaurada; camino LAB; compuertas). Costo (con carga, no publicable): compuerta 0.3 s en toda página; en las borrosas, estimación 0.4 s más L0 de 1.4 a 6.6 s.
Un primer intento con las compuertas por rango y por altura de letra dañó el GT (CER 0.549: umbral no normalizado a páginas de 300 dpi): corregido antes de dejarlo y verificado (GT idéntico).
UVDoc no se midió. Suite rápida: ver el commit.

## Límites

* La PRUEBA se miró varias veces para la versión integrada (3 pasadas, por correcciones de compuerta documentadas arriba). El L0 ciego externo (0.0506) se miró una sola vez.
* El banco usa el mismo generador para ajustar y probar (páginas distintas); el único real es SmartDoc (1 foto borrosa).
* No se midieron letras que cambian de clase, huecos (e/c, a/o) ni uniones o cortes nuevos: solo CER. No se comparó con `tv_jpsf`. Matriz de puntos y zonas en foto real sin medir.

## Reproducir

```
python -I benchmark/restauracion/desenfoque/generar.py --salida D/ajuste --particion ajuste      # y prueba (LEGERE_CORPUS_GT)
python -I benchmark/restauracion/desenfoque/medir.py --banco D/prueba/banco.json --salida m.jsonl --metodo ninguno|cg_l0_0.002_0.01_c_b1.6|vp_l0_0.002_0.01_c|ordE
        [--modo min --cajas limpia --lado N]    # H0
python -I benchmark/restauracion/fotometria/puntuar.py --banco D/prueba/banco.json ref=a.jsonl cand=b.jsonl
python -I benchmark/restauracion/desenfoque/roc.py --particion ajuste --salida roc.json     # roc_resumen.py, roc_escala.py
LEGERE_DESENFOQUE=1 legere ocr RUTA
```
Todo bajo `benchmark/con_tope.py --gb 8`.
