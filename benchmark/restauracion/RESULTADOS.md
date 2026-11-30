# Restauración de imagen antes del OCR: ¿techo? (18-oct-2026)

Corpus fase 0 (43 bases con GT x 4 estratos = 172 imágenes), perfil `auto`, nivel 2 activo (default real), `legere-nivel2`.
Reproduce la referencia: limpia 0.0261, leve 0.0271, media 0.0264, **fuerte 0.1112**. Todo con `medir.py` (este directorio);
los resultados con texto de bases reales quedan en `resultados/` (gitignorado). Tiempos: máquina compartida, solo ordenes de magnitud.

## 1. Diagnóstico del error en «fuerte»

- Operaciones de edición del estrato fuerte: 4921 borrados, 1648 inserciones, 1340 sustituciones: **es texto perdido, no mal leído**.
- Concentración: 5 páginas de 43 explican el 57 % del exceso sobre la limpia; la mediana por página es 0.044 (p75 0.164, máx 0.588).
- **Causa**: regenerando cada «fuerte» con su semilla (`degradar_por_tipo.py`, augraphy 8.2.6, venv aparte) se sabe qué efectos dispararon.
  Las 25 páginas con `Folding` tienen CER 0.170 y aportan 5823 de las 6056 operaciones de exceso (96 %); las 18 sin Folding tienen
  0.036 (limpia de las mismas: 0.028). Con `Folding` las líneas salen torcidas por tramos (cambio de pendiente al cruzar el pliegue):
  el detector las halla (caja ancha) pero el reconocedor lee basura (conf 0.4-0.5, dudosas).
- **CER por tipo de daño, efecto AISLADO (p=1, params del nivel fuerte) sobre las 43 bases; cota = OCR de la limpia 0.0261**

| tipo | CER | exceso vs limpia |
|---|---|---|
| pliegue (Folding, deformación geométrica local) | 0.2058 | +0.1797 |
| desenfoque (gauss sigma 2.2 a 300 dpi) | 0.0334 | +0.0073 |
| tinta corrida | 0.0295 | +0.0035 |
| fotocopia sucia (BadPhotoCopy) | 0.0289 | +0.0029 |
| baja resolución (x0.34, ~100 dpi) | 0.0286 | +0.0026 |
| gradiente de luz, textura/ruido, líneas de tinta, JPEG q58-75 y q12, sombra, ruido gaussiano 28, giro +-3, brillo | 0.0248-0.0260 | <= 0.000 |

**Cota superior de cualquier restauración fotométrica**: todos los tipos salvo el pliegue suman <= +0.015 de exceso (el reescalado
ya cubre la baja resolución; el preprocesado actual ya absorbe sombra, gradiente, ruido y giro). Sin `pre` el fuerte sube de 0.111 a
0.217 (delta +0.106, IC95 [+0.053, +0.155]): las recetas clásicas actuales valen mucho. El techo del estrato está en la
**geometría local**, no en la fotometría. Caveat: el `Folding` de augraphy es agresivo (cambios de pendiente por tramos) y menos
frecuente en escaneos reales; sin corpus real con pliegues no se sabe qué fracción del error real es esto (pendiente).

## 2. Candidatos (CER del estrato fuerte, IC95 = bootstrap pareado por documento, 1000x, semilla 42)

| candidato | CER fuerte | delta vs base [IC95] | s/pág (OCR+restaurar, orden de magnitud) | MB | licencia (código + pesos) |
|---|---|---|---|---|---|
| base (receta clásica actual) | 0.1112 | - | 2.3 | 0 | propia |
| (a) clásicas por tipo | sin cabeza: el exceso fuera del pliegue es <= 0.015 | - | - | 0 | - |
| (b) DocRes `appearance` (Restormer, 768 px, CPU) | 0.1215 | +0.0104 [-0.006, +0.032] n.s. | ~40-90 de restauración | 58 | MIT (repo); pesos de espejo HF en safetensors (el original está en OneDrive), MIT según su tarjeta |
| (b) NAFNet deblur (opencv/deblurring_nafnet, ONNX) | no medido: descargado y escaneado; entrenado en GoPro (movimiento) y el único daño de enfoque aporta <= 0.007 | - | - | 92 | MIT + Apache-2.0 (BasicSR) |
| (b) DocRes `dewarp` | falla: sin la máscara MBD (227 MB, no usada) da desplazamientos absurdos (salida negra); además está hecho para alabeo suave, no para pliegues | - | - | 58+227 | MIT |
| (c) superresolución | no medida: la baja resolución aporta <= 0.0026 de exceso con el reescalado actual (techo, no hay qué ganar) | - | - | - | - |
| (d') alabeo local clásico (pendiente de línea por rejilla 7 % x 10 %, desplazamiento vertical integrado) | 0.2087 | +0.0975 [+0.062, +0.140] **peor** | +3.8 | 0 | propia |
| nivel 2 apagado (LEGERE_NIVEL2=0) | 0.1112 | +0.0001 | - | - | - |

Lectura: la restauración aprendida de apariencia no baja el CER (aclara el papel, que ya no es el problema) y cuesta 20-40x el
OCR; el alabeo clásico estimando pendientes en rejilla gruesa empeora (no resuelve los quiebres dentro de una línea y mueve
líneas sanas), y además altera la página limpia en ese caso (falló la regla «limpia INTACTA» con el umbral usado).
(d) varias hipótesis por dudosa: no se implementó. La re-lectura actual (`_reocr_dudosas`) solo amplía; una hipótesis
fotométrica no ayuda con líneas quebradas, y la geométrica (enderezar la línea por tramos) requiere estimar la línea por
polilínea, no por caja: es el siguiente experimento real.

## 3. Adopción

**Nada cambia por defecto**: ningún candidato baja el CER del fuerte con significancia. El código del producto no se tocó
(la imagen limpia sigue saliendo intacta; los cambios de este trabajo son solo de `benchmark/restauracion/`).
El techo del estrato fuerte NO está en restauración de imagen sino en geometría de línea (pliegues): ver pendientes.

## Pliegues (18-oct-2026)

Conjuntos: `fuerte25` (las 25 páginas «fuerte» con `Folding`; 16 de ellas reproducen bit a bit con su semilla, el resto usa el
archivo del corpus) y `pliegue43` (el efecto aislado, p=1, sobre las 43 bases). CER micro, IC95 pareado por documento
(`comparar_pliegues.py`). s/pág: máquina compartida, orden de magnitud.

| método | fuerte25 CER (delta [IC95]) | pliegue43 CER (delta [IC95]) | s/pág |
|---|---|---|---|
| base | 0.1699 | 0.2058 | 2.7 / 4.3 |
| (a) UVDoc de página entera, SIN compuerta | 0.1032 (-0.067 [-0.116, -0.025]) | 0.1035 (-0.102 [-0.141, -0.068]) | 7.5 / 7.8 |
| (b1) re-OCR de dudosas con polígono no recto | 0.1550 (-0.015, no sig.) | 0.1769 (-0.029 [-0.050, -0.013]) | 10.0 / 6.1 |
| (b2) re-OCR de TODA línea no recta, gana por +0.08 de confianza | 0.1474 (-0.023, no sig.) | 0.1640 (-0.042 [-0.066, -0.022]) | 7.8 / 5.7 |
| **(a') UVDoc compuertado por polígono (`LEGERE_PLIEGUES=1`)** | **0.1133 (-0.057 [-0.111, -0.013])** | 0.1546 (-0.051 [-0.087, -0.025]) | 5.0 / 5.7 |

- **Señal:** `motores/lineas_curvas.py`, desvío máximo de la línea central del polígono del mapa de DBNet respecto a su recta,
  en alturas de línea. Página limpia: máximo 0.13 (3 páginas probadas); páginas con pliegue: 0.6-1.4. Umbral 0.35.
- **(a) es la palanca:** UVDoc planchó el pliegue (la causa del 96 % del exceso). (b) rectifica por línea y gana poco: la mayoría
  de las líneas quebradas no son «dudosas» (confianza ~0.8), y el recorte por la normal deja los glifos cizallados.
  (c) Paddle (`crop_image_regions.py:525-580`) hace lo mismo que (b) (homografía a trozos) y solo en modo `poly`, no por defecto.
- **Compuerta (a'):** en las 172 imágenes del corpus limpia/leve/media quedan IDÉNTICAS (0.0261/0.0271/0.0264, 0 disparos) y fuerte
  baja 0.1112 -> 0.0794 (-0.032 [-0.065, -0.008]). Criterio de aceptación `gana_despliegue`: sube la confianza media y conserva
  >= 90 % de las líneas buenas (el criterio del nivel 2, «más líneas buenas», rechaza el despliegue porque al enderezar se funden
  líneas partidas: 19 -> 18 líneas con confianza 0.86 -> 0.99).
- **Costo:** un pase del detector por página para medir la señal (sube la media de las 172 de 2.26 a 3.73 s/pág con UVDoc en las
  fuerte; máquina compartida).
- **Pliegues REALES** (`contar_pliegues_reales.py`, `corpus real A`, solo cifras): 284 páginas (238 sin capa de texto), 15 600
  líneas; **27 líneas no rectas (0.17 %)**; páginas con >= 1 línea: 22; con >= 3 (el disparador): **1**; con >= 5: 0. El `Folding` de
  augraphy (acordeón de cambios de pendiente) prácticamente no existe en el corpus real.
- **Decisión:** NO default (prevalencia real ~0.4 % de páginas frente a un pase de detector en todas). Queda como OPCIÓN
  `LEGERE_PLIEGUES=1` (campos `pliegue_intentado`/`pliegue_gano` en el diagnóstico); un `Transformacion` no modela el despliegue
  (como en fotos, PDF buscable usa la imagen corregida). (b) queda en `lineas_curvas.releer_curvas` sin cablear (descartado).
  La compuerta del 18-oct no se re-corre: el default no cambia (verificado: limpia/leve/media idénticas con la opción encendida).

## Fotometría extrema (18-oct-2026)

Pregunta: ¿qué pasa con fotos «donde casi no se distingue nada» (papel lavado, zonas oscuras, poca luz), lo que el usuario rescata a mano
subiendo negro/contraste/sombras/blancos y repitiendo? La conclusión «fotometría en el techo» (sección 1) se midió con daños suaves.

**Banco** (`fotometria/banco.py`, determinista): 6 páginas sintéticas con verdad (gt_029-034) x 22 condiciones = 132 imágenes, con
desenfoque 1.3 px, ~180 dpi, ruido de sensor y JPEG q70. Papel 240 y tinta T (c225 = T 225 ... c30), página oscura (osc), gradiente de
luz 30-70 % (g), manchas de sombra 30-70 % (m), poca luz con ganancia 50/30/18 % y ruido creciente (ll), combinaciones (x1 contraste 150 +
gradiente, x2 contraste 110 + manchas, x3 poca luz + gradiente, x4 lavada + manchas). Más SmartDoc-QA (30 fotos reales de celular con
verdad). Kligler/Jung/RDD: no hay enlace de descarga directo (Drive/Baidu) y son recortes de 512 px: no se obtuvieron.
**Corpus real** (238 páginas escaneadas de 284, solo conteos): lavada 3, oscura 1, sombra > 30 12, bajo_contraste 4, alguna de las
cuatro 15 (6 %); sombra moderada (> 15) 36; ninguna foto. Es un caso raro: el candidato solo paga si es barato y no toca el resto.

### Hallazgos del banco
1. El `pre` actual ya resuelve casi todo (sin `pre`: 0.0568; con `pre`: 0.0211; Paddle, que no restaura: 0.0251). Se rompe en tres sitios.
2. **Acantilado de la tinta tenue**: con rango papel-tinta < 15 niveles (`UMBRAL_SIN_TINTA`) el diagnóstico dice «sin tinta» y no hace nada;
   páginas con rango 14 dan CER 0.85-0.92 (c225: 0.319 con `pre`, 0.76 sin él; Paddle 0.019 porque su detector sí ve el trazo).
3. **Lavada + sombra** (x4): el `pre` actual EMPEORA (0.037 frente a 0.007 sin `pre`): CLAHE + aplanado sobre papel 250 / tinta 205.
4. Poca luz extrema (ll18, papel 43 y ruido 14): 0.075 con `pre`, 0.43 sin él, Paddle 0.50.

### CER por condición (micro, 6 páginas por celda; `pre` = receta actual; `def` = niveles por zona, defecto nuevo)
| cond | sin pre | pre | **def** | modo 3 | Retinex MSR | estirar/línea (todas) | variantes/línea | Paddle |
|---|---|---|---|---|---|---|---|---|
| c225 (rango 15) | 0.759 | 0.319 | **0.019** | 0.019 | 0.037 | 0.313 | 0.319 | 0.019 |
| c205 | 0.003 | 0.003 | 0.002 | 0.002 | 0.002 | 0.003 | 0.003 | 0.003 |
| c180-c30 (7 niveles, media) | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | 0.001 | 0.001 | 0.001 |
| osc (página oscura) | 0.001 | 0.001 | 0.000 | 0.000 | 0.001 | 0.001 | 0.001 | 0.002 |
| gradiente 30/50/70 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 |
| manchas 30/50/70 | 0.004 | 0.002 | 0.002 | 0.000 | 0.000 | 0.002 | 0.002 | 0.001 |
| poca luz 50 / 30 | 0.001 / 0.009 | 0.001 / 0.006 | 0.000 / 0.005 | 0.000 / 0.005 | 0.001 / 0.005 | 0.001 / 0.007 | 0.001 / 0.006 | 0.002 / 0.005 |
| poca luz 18 (ll18) | 0.428 | 0.075 | 0.081 | 0.081 | 0.074 | 0.080 | 0.075 | 0.495 |
| x1 / x2 / x3 / x4 | .006/.006/.009/.007 | .001/.005/.007/.037 | .001/.005/.005/.013 | .001/.001/.005/.002 | .002/.000/.007/.010 | igual a pre | igual a pre | .002/.002/.009/.003 |
| **TODO (132)** | 0.0568 | 0.0211 | **0.0063** | 0.0054 | 0.0065 | 0.0210 | 0.0211 | 0.0251 |

Delta contra `pre` (IC95 bootstrap pareado por imagen): `def` -0.0148 [-0.0355, -0.0006]; modo 3 -0.0157 [-0.0364, -0.0014]; Retinex
-0.0146 [-0.0345, -0.0009]; estirar/línea -0.0001 [-0.0006, +0.0004]; variantes/línea 0.0000. Casi todo el delta es c225 y x4; sin ellos
las diferencias son centésimas de punto. DocRes (2 páginas x 13 condiciones, 26 imágenes): `pre` 0.0100, `deshadow` 0.0042 [-0.0155, 0.0000],
`appearance` 0.0078 n.s., niveles 0.0050; cuesta ~60-110 s/imagen frente a ~0.5 s.
**SmartDoc-QA** (30 fotos reales, CER): sin `pre` 0.2547, `pre` 0.0549, `def` 0.0540 [-0.0029, +0.0001] n.s., modo 3 0.0497 [-0.0121, -0.0011],
Retinex 0.0963 (+0.041, PEOR: aclara sombras reales y rompe), estirar/línea +0.0001, variantes/línea -0.0001, Paddle 0.625.

### Costo y compuerta
- `niveles_por_zona`: ~0.2 s de mapas + ~0.4 s de estiramiento a 8 MP (máquina cargada); solo en páginas con bandera (6 % del corpus real).
- **Compuerta del 18-oct con el defecto nuevo**: GT fase 0 (172 imágenes) IDÉNTICO imagen por imagen (0 textos distintos: limpia 0.0261,
  leve 0.0271, media 0.0264, fuerte 0.1112); XFUND, las 19 de 150 imágenes con bandera, 19/19 textos idénticos; 13 casos 10/13.
- El modo 3 (niveles EN LUGAR del aplanado) se descartó como defecto: sobre las páginas con sombra (`iluminacion_desigual`) del GT cambia
  50 textos, 29 peores y 15 mejores (fuerte 0.1112 -> 0.1159 n.s., limpia 0.0261 -> 0.0265). Por eso el defecto no se dispara con la sombra
  sola, que sigue con el aplanado.

### Adopción
- **Adoptado** (defecto, bandera obligatoria, `LEGERE_NIVELES_ZONA=0` apaga): `pre/niveles.py::niveles_por_zona` (papel en celdas de 32 px, razón
  tinta/papel en celdas de 96 px, estira `(I-T)/(P-T)`) en lugar de CLAHE y gamma cuando hay oscura, lavada, bajo_contraste o la bandera
  nueva `tinta_tenue` (rango < 15 pero rango suavizado >= 6: separa tinta tenue de una página en blanco con ruido, que da 1-3 y hasta 5 con sigma 10).
- **Opción, sin efecto medido (RETIRADA el 18-oct, ver «Fotometría 2»)**: `LEGERE_REC_ESTIRAR=bajo|todas` (estirado por línea antes del reconocedor) y `LEGERE_REC_VARIANTES=1`
  (4 variantes por línea dudosa, margen 0.05, piso 0.35): el reconocedor ya lee bien lo que alcanza a detectar; lo que se perdía era la detección
  (la página entera sin estirar), no la lectura. Retinex y DocRes: solo referencia (Retinex rompe SmartDoc; DocRes cuesta 100x).
- Pendiente: poca luz extrema (ll18, 0.075) sigue lejos de 0.01; la detección sobre ruido de sensor fuerte es la palanca, no la fotometría.

Reproducir: `fotometria/banco.py`, `armar_smartdoc.py`, `medir_banco.py --env K=V|--transform retinex`, `medir_paddle_banco.py` (venv Paddle),
`restaurar_banco.py` (no publicado; venv torch), `puntuar.py`, `contar_banderas_reales.py`.

## Fotometría 2: techo, iteración, búsqueda guiada, ablación (18-oct-2026)

**Techo** (mismas páginas sin daño, 6 páginas): CER 0.0002 tanto con la página limpia original como con el control `c30` (mismo
desenfoque, ruido y JPEG, sin daño fotométrico). La distancia de cada método se mide a 0.0002. Condiciones nuevas del banco
(`banco.py --conds extras`): `zo` zonas oscuras parciales, `neg` casi negra (papel ~24), `quem` quemada (x1.7, la tinta recorta),
`flash` reflejo de flash, `x5`/`x6` tinta tenue + sombra. En `quem` y `flash` parte de la tinta queda en 255: información perdida;
el techo alcanzable es el oráculo (quem 0.33-0.81 según página, flash 0.015-0.20), no 0.0002.

### Iteración (k pasadas, cada una sobre la salida anterior; 4 páginas x 16 condiciones, sin `pre`; CER micro)
| cond | pre (defecto antes) | niv k1 | niv k3 | niv k5 | aniv k1 | aniv k3 | tono k1 | tono k3 |
|---|---|---|---|---|---|---|---|---|
| c225 | 0.0220 | 0.0240 | 0.0238 | 0.0233 | 0.0267 | 0.0230 | 0.0507 | 0.0566 |
| ll18 | 0.0896 | 0.0896 | 0.0886 | 0.0928 | 0.0884 | 0.1033 | 0.537 | 0.827 |
| ll30 | 0.0054 | 0.0071 | 0.0049 | 0.0059 | 0.0049 | 0.0044 | 0.0326 | 0.2265 |
| x2 | 0.0061 | 0.0005 | 0.0000 | 0.0000 | 0.0005 | 0.0002 | 0.0328 | 0.1019 |
| x3 | 0.0064 | 0.0076 | 0.0066 | 0.0069 | 0.0069 | 0.0069 | 0.0810 | 0.2270 |
| x4 | 0.0147 | 0.0029 | 0.0024 | 0.0022 | 0.0029 | 0.0024 | 0.0779 | 0.2236 |
| m70 / zo | .0069 / .0054 | 0 / .0015 | 0 / 0 | 0 / .0002 | 0 / .0002 | 0 / 0 | .036 / .052 | .099 / .097 |
| neg | 0.0073 | 0.0064 | 0.0066 | 0.0073 | 0.0064 | 0.0083 | 0.0220 | 0.0252 |
| quem / flash | .606 / .129 | .606 / .115 | .597 / .147 | .607 / .147 | .606 / .114 | .597 / .111 | .681 / .153 | .690 / .156 |
| **TODO** | 0.0546 | 0.0530 | 0.0527 | 0.0537 | 0.0521 | 0.0529 | 0.1076 | 0.1698 |

- La **primera pasada hace casi todo**; k>=2 cambia la imagen < 2 % (cambio medio 0.30, 0.019, 0.007, 0.004) y el CER no baja de forma
  distinguible (TODO 0.0530 -> 0.0527 con k=3; con ruido, ll18, empeora). El tope que siente el usuario a mano es el de la pasada 1.
- **Curva de tono iterada: refutada** (se satura: TODO 0.108 con k=1, 0.237 con k=5).
- **Criterio de parada:** por confianza media de la página FALLA (parada = 0.0913 en `niv`): la confianza media baja de k=0 a k=1 porque la
  página sin tratar lee pocos caracteres con confianza alta. Por convergencia de la imagen (cambio < 0.004) para en k=3, sin ganancia sobre
  parar en k=1. Se descarta iterar.
- Denoise tras niveles (`nivd8/14`, medias no locales si el estiramiento amplifica x3): ll18 0.0896 -> 0.0899/0.0764, ll30 0.0071 -> 0.0042/0.0071,
  c205 0.000 -> 0.0022/0.0044: sin ganancia consistente; descartado.

### Búsqueda guiada por el lector (greedy, 11 operaciones, profundidad 3; 14 condiciones x 4 páginas = 56 imágenes)
- **¿La confianza sirve de guía?** Spearman por imagen entre puntaje y CER de TODAS las lecturas de esa imagen (negativo = sirve):
  confianza media -0.51 (págs. 029-030) y -0.41 (031-032); confianza total (largo x conf) -0.77 y -0.70; nº de caracteres -0.76 y -0.71.
  La media ENGAÑA: elige la página sin tratar (poco texto, mucha confianza) en `quem`, `ll18`, `neg`, `x2`; el greedy por media da TODO 0.0702 y
  la selección por media a un nivel 0.1864 en 031-032 (el original: 0.2313). La confianza TOTAL no engaña: a un nivel elige 0.0305 (029-030) y
  0.0887 (031-032) frente al oráculo 0.0278 y 0.0854.
- **Resultado:** greedy por confianza total, 031-032 (fuera de muestra): TODO 0.0892 frente a `pre` anterior 0.1046 y oráculo 0.0854; las
  ganancias reales vienen de `niv`/`aniv` y ninguna cadena de 2-3 operaciones supera de forma distinguible la mejor de una sola.
  Cuesta 17-29 lecturas por página (105-127 s con la máquina cargada) frente a 1: **descartada** como defecto y como rescate.
- Lo que sí sirve: **confianza total como criterio de elección** entre intentos (el nivel 2 elige hoy por líneas buenas/confianza media).

### Los dos casos débiles
- **Lavada con manchas (x4, x6): causa = `aplanar_fondo`.** Ablación con `LEGERE_PRE=0` (6 págs): sin tocar 0.0071; aplanar solo **0.0259**; aplanar +
  CLAHE 0.0278; aplanar + afilar 0.0316; niveles solo 0.0024; aplanar + niveles 0.0027; receta completa 0.0131. En x6 (tinta 170/240): ident 0.0061,
  aplanar 0.0234, receta 0.0359, niveles 0.0012. El aplanado quita la sombra pero conserva la razón tinta/papel (0.82): deja ~26 niveles de
  contraste (tinta 222 / papel 249 medidos) y el detector no los ve; CLAHE y afilado no lo arreglan; dar holgura al recorte de 255 tampoco
  (`aplh` 0.0189). Solo estirar después (niveles) lo recupera. Las páginas 3-6 de x4 solo traían `iluminacion_desigual` (sin `lavada`), por eso
  la receta nunca llamaba a niveles.
- **Fix adoptado** (`pre/niveles.py::niveles_tras_aplanado`, `recetas.corregir`; `LEGERE_NIVELES_ZONA=0` lo apaga): tras aplanar, niveles por zona
  SOLO si la tinta mediana sigue > 100 (GT con sombra: máx 82; XFUND: máx 44; corpus real: máx 97). Con `pre` completo: x4 0.0131 -> 0.0025,
  x2 0.0047 -> 0.0003, x6 0.0359 -> 0.0020, x1 0.0008 -> 0.0010 (1 texto), m70 igual; familia sombra (60 imgs) -0.0015 IC95 [-0.0031, -0.0003].
  Costo: 0 en páginas sanas (devuelve la misma imagen); ~0.3 s de mapas a 8 MP si hay aplanado. Compuerta: GT 172/172 textos idénticos; 0 de 238
  páginas del corpus real y 0 de 250 de XFUND disparan (`contar_tras_aplanado.py` (no publicado); idénticas por construcción; los 13 casos son corpus real). Suite de
  `pre`: 21 passed.
- **Poca luz extrema (ll18, 0.08-0.13):** `apl`, `niv`, `apl+niv` y la receta dan 0.080-0.086, todas igual; `apl+nlm` baja una página
  0.023 -> 0.013 pero el denoise no es consistente (arriba). El límite es el ruido de sensor sobre la detección, no la fotometría; sin cierre.
  `neg` 0.0073 -> 0.0064 con niveles; `zo`/`m70`: niveles solo (sin aplanar) llega a 0.000-0.0015 frente a 0.005-0.007 (es el modo 3 del 18-oct,
  descartado como defecto por el GT con sombra real).

### Por qué Paddle lee la tinta tenue en crudo (c225, rango 15; CER sin `pre`)
tiny 0.759, mobile 0.607, server 0.880, v6 medium **0.053**, tiny sin reducir (lado 2560) 0.443, mobile sin reducir 0.155, Paddle 0.019. Mapa del
detector en gt_031 c225: 2 cajas (limpia: 17) a 960 px; 6 con tiny y 20 con mobile a 1600. Los umbrales (`thresh` 0.2-0.3, `box_thresh` 0.3-0.6)
NO cambian el conteo; la normalización ImageNet es la de Paddle; `lineas_confiables` no descarta nada (0.1547 con y sin). Causa: el detector
pierde el trazo tenue al reducir la página (`legereocr/motores/deteccion.py:103-115` y lado 960 de `legereocr/perfiles.py`; Paddle no reduce:
`paddlex/inference/models/text_detection/predictor.py:58-59,84`, límite `min`/64 y tope 4000) y det_v6_tiny/mobile/server lo ven peor que medium.
Subir el lado da robustez parcial a más tiempo (mobile 2560: 4.4 s frente a 2.6) y deja 0.155; no se adopta: la bandera `tinta_tenue` ya da 0.019
y la compuerta no se midió con otro lado.

### Adopción y retiros
- **Adoptado:** `niveles_tras_aplanado`. **Descartado (sin dejar código en la librería):** iteración, curva de tono, denoise tras niveles, búsqueda guiada.
- **Retiradas del código el 18-oct:** `LEGERE_REC_ESTIRAR` y `LEGERE_REC_VARIANTES` (antes en `api.py` y `pre/niveles.py`): delta -0.0001 [-0.0006, +0.0004] y 0.0000,
  sin efecto en banco ni SmartDoc; retirarlos corresponde a quien tenga `api.py` (hay cambios ajenos sin commitear allí).
Reproducir: `fotometria/ablacion.py` (no publicado), `iterar.py` (con `cadenas.py`), `busqueda.py`, `resumen_iter.py`, `resumen_busqueda.py`, `contar_tras_aplanado.py` (no publicados).
