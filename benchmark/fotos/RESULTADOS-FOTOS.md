# Fotos de celular: preprocesado medido (oct 2026)

## Banco y protocolo

- **UVDoc benchmark** (Magne et al., ETH Zurich, <https://igl.ethz.ch/projects/uvdoc/UVDoc_benchmark.zip>,
  HTTPS, 775 129 594 B, sha256 `8bf91a3e0d9bfa3655a8bcb38b74c1a8c02a9f1ba5ce34cfc51e5ae0660067ac`). 50 renders
  pseudo-fotorrealistas (perspectiva, curvatura, fondo de mesa/pared, iluminacion) de paginas de revista/libro
  con su textura plana. No se commitea. **Son fotos sinteticas, no de celular reales**, y la
  pagina de la web del benchmark no declara licencia de los datos (el codigo del repo es MIT): solo uso local.
- **UVDoc ONNX** oficial: `PaddlePaddle/UVDoc_onnx`, commit `3bcf535371727d11e783101f79a504c68848aae3`, Apache-2.0,
  31 684 150 B, sha256 `54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6`. Entrada RGB/255 NCHW a resolucion completa; la salida es la pagina recortada y rectificada a la
  misma resolucion (la rejilla se muestrea sobre la imagen completa).
- **No entro DocUNet ni DIR300**: DocUNet solo se sirve por HTTP (sin HTTPS, regla de la carpeta local de datos) y DIR300 esta en
  Google Drive (sin URL directa verificable). MS-SSIM/LD tampoco: exigen una referencia alineada que el
  protocolo de texto no necesita.
- **Metrica:** CER (Levenshtein de caracteres / largo de la referencia) del texto de Legere sobre la foto frente al
  texto de Legere sobre el plano de referencia (`medir.py`). Perfil `maximo`, `LEGERE_ARENA=0`.
  Particiones deterministas: ajuste = muestras 0-24, prueba = 25-49. Las cifras absolutas son altas porque muchas
  paginas son de tipografia muy chica o con graficos grandes; lo que cuenta es la diferencia entre variantes.

## Resultados (CER, menor es mejor)

| Variante | Prueba (25) | Ajuste (25) |
|---|---|---|
| Linea base (sin cambios) | 0.2262 | 0.2346 |
| **Completo: deteccion + UVDoc + sombras** | **0.1695** | **0.1666** |
| UVDoc sin sombras (`LEGERE_FOTO_SOMBRAS=0`) | 0.2085 | - |
| Homografia clasica por cuadrilatero (`PERSPECTIVA=1`, sin UVDoc) | 0.4204 | - |
| Solo sombras sobre la foto entera | 0.2744 | - |

WER prueba: 0.3195 -> 0.2292. En prueba mejoran 14 fotos y empeoran 9. Sobre las 50: 0.2304 -> 0.1680.

Decisiones que salen de la tabla:
- **(d) UVDoc**: la pieza que gana (perspectiva y curvatura en una sola pasada, 0.2 s por pagina).
- **(e) Sombras**: aportan 0.039 de CER, pero SOLO sobre la pagina ya recortada. Sobre la foto entera el fondo de
  mesa domina el flat-field y empeora. Por eso se aplican solo tras la correccion geometrica.
- **(c) Homografia clasica: refutada** (CER 0.42, IoU medio del cuadrilatero 0.66 contra la mascara real; GrabCut
  no segmenta bien paginas claras sobre fondos claros). Queda como opt-in `LEGERE_FOTO_PERSPECTIVA=1`, solo sin UVDoc.
- **(b) EXIF**: ya se respetaba (`IGNORE_ORIENTATION` + rotacion manual); tests nuevos para 3/6/8.
  `tiene_exif_camara` existe pero `diagnosticar(exif_camara=...)` espera que `api.py` se lo pase (ver abajo).
  HEIC: extra opcional con `pillow-heif` (no instalado aqui: NO probado con el modulo real).

## Compuerta

- **Escaneo limpio intacto**: `tests/test_foto.py::test_escaneo_limpio_sale_intacto` (bit a bit).
  En el corpus fase 0 (172 paginas): 0 marcadas en limpia/leve/media; **10 de 43 en `fuerte`** (marco oscuro por
  la degradacion; el anillo de brillo medio es indistinguible de una mesa). En esas 10, UVDoc **mejora**: CER
  0.1551 -> 0.1207 (`LEGERE_FOTO=0` frente a defecto; empeoran 002 y 021, mejoran 006, 013, 028, 010...).
  Es decir, el CER por estrato **no es identico**: `fuerte` baja, el resto no cambia. La compuerta central debe
  re-medir con su metrica oficial (aqui se midio sobre texto de lineas, no layout).
- **13 casos**: 9/13 en `maximo`, igual que la referencia. **cell-F1 tablas**: 0.9939 (12 detectadas), igual.
- **Costo en escaneos**: compuerta por submuestreo, +4-6 ms por pagina en carga alta (de ~50 ms de
  `diagnosticar`; el OCR es de segundos). Costo en fotos: UVDoc ~0.2 s + diagnostico + sombras (segundos
  medidos con la máquina cargada, poco fiables).
- Tests: `tests/test_foto.py` 11 passed; `tests/test_pre.py` verde.

## Limites conocidos

- Deteccion por anillo de brillo medio: una foto sobre mesa blanca o con la pagina llenando el cuadro no se detecta
  (y sale intacta, como un escaneo). Un escaneo muy degradado con marco oscuro se trata como foto.
- La geometria cambia al corregir: el `Transformacion` solo modela deskew, asi que PDF buscable sobre una foto
  corregida usa la imagen corregida, no el original. `diagnostico["foto_correccion"]` lista los pasos.
- Banco sintetico; falta una prueba con fotos de celular reales (DocUNet por HTTPS o corpus propio).

## Cara a cara con Paddle (18-oct-2026)

PaddleOCR 3.7 (`engine=onnxruntime`, PP-OCRv6 medium det+rec, venv `venv_paddle37_ort`) con su preprocesador por defecto
(doc_ori + UVDoc, `OCR.yaml:12-13` los enciende siempre) y con ambos apagados; Legere perfil `auto`, `defecto` = camino de
fotos tal como sale y `nada` = `LEGERE_FOTO=0`. Mismas imágenes: UVDoc benchmark prueba (25), SmartDoc-QA (30, GT oficial) y
los primeros 30 tickets de CORD-v2 test (GT anotado). Arneses: `armar_banco.py`, `medir_legere_banco.py`,
`medir_paddle_fotos.py`, `puntuar_fotos.py`. CER medio por imagen; IC95 = bootstrap de imágenes (2000x, semilla 42).

| banco (n) | Legere nada | **Legere defecto** | Paddle sin preproc | Paddle doc_ori+UVDoc | delta Legere - Paddle UVDoc [IC95] |
|---|---|---|---|---|---|
| UVDoc benchmark (25) | 0.151 | **0.081** | 0.359 | 0.321 | -0.240 [-0.365, -0.131] |
| SmartDoc-QA (30) | 0.209 | **0.167** | 0.699 | 0.251 | -0.084 [-0.159, -0.018] |
| CORD tickets (30) | 0.157 | **0.137** | 0.192 | 0.229 | -0.093 [-0.160, -0.028] |

s/pág medio (máquina compartida, Paddle medido con dos cadenas de corridas solapadas: solo orden de magnitud):
Legere 8.2 / 5.6 / 1.0 frente a Paddle con UVDoc 15.5 / 30.0 / 3.6 y Paddle sin preproc 6.2 / 11.3 / 2.1.

Sesgo declarado: en UVDoc benchmark la verdad es la lectura de Legere sobre la textura plana. Contra la propia plana de cada
motor (Paddle sobre la plana), Paddle UVDoc queda en 0.131 y Paddle sin preproc en 0.264 frente a 0.081 de Legere: el orden no cambia.
Sobre CORD (fotos reales) UVDoc EMPEORA a Paddle (0.192 -> 0.229) porque lo aplica a todo; Legere solo corrige cuando detecta foto.

**Qué hace distinto PaddleX (código leído) y qué se porta:**
- Resolución de entrada: UVDoc a resolución COMPLETA, sin reescalar (`image_unwarping/predictor.py:66-67,86`), igual que
  `pre/foto.py:desabombar`. Nada que portar (y es la causa de sus ~100 s/pág en CPU sin ORT).
- Post del mapa: `DocTrPostProcess.doctr` solo escala x255, voltea canales y hace `astype(uint8)` SIN redondear ni acotar
  (`image_unwarping/processors.py:84-90`); Legere ya acota y redondea (`foto.py:258`). Nada que portar.
- Activación: SIEMPRE (doc_ori y UVDoc encendidos por defecto en `OCR.yaml:12-13`, `pipelines/ocr/pipeline.py:231-236`); Legere
  la compuerta por detección de foto (escaneo limpio intacto). La orientación de documento ya la cubre `motores/orientacion.py`.
- Texto curvo: solo con `det_box_type="poly"` (`pipelines/ocr/pipeline.py:112,122`), recorte por polígono con homografía a trozos
  si IoU(polígono, rect mínimo) < 0.7 (`components/common/crop_image_regions.py:525-580`); por defecto es "quad". Ver
  `benchmark/restauracion/RESULTADOS.md` §Pliegues.

**Conclusión:** Legere gana en los tres bancos con IC95 que excluye 0 frente a Paddle con su preprocesador, a una fracción del
tiempo. No hay nada de Paddle que portar. La paridad con Paddle pasa de parcial a medida.
