# Benchmarks externos: OmniDocBench y olmOCR-bench

Mide Legere con los evaluadores OFICIALES de dos benchmarks públicos, para tener posición frente a MinerU-Pipeline
y los VLM. Estado al **29-oct-2026: corridas completas
terminadas** sobre el árbol integrado; el CDM de OmniDocBench se midió el 31-oct en el contenedor `cdm/` (ver más abajo). Las cifras de muestras antiguas se
conservan abajo como historia y no deben mezclarse con las completas.

## Archivos

| Archivo | Para qué |
|---|---|
| `entornos.py` | Clona los evaluadores oficiales (commits fijados) y crea sus venv en `<tmp>` (fuera del `.venv` del repo) |
| `descargar.py` | Baja los datasets por HTTPS desde Hugging Face a `datos/` (gitignorada); muestra estratificada determinista |
| `adaptador.py` | Legere -> Markdown por página (API pública: `Legere.analizar(..., tablas=True)` + `salidas.markdown.markdown_pagina`) |
| `correr.py` | Un comando por benchmark: predice, ejecuta el evaluador oficial y resume |
| `bench_olmocr_win.py` | Lanzador del arnés de olmOCR en Windows (normaliza `os.path.relpath` a `/`; el arnés oficial asume POSIX) |

## Versiones y licencias

| | OmniDocBench | olmOCR-bench |
|---|---|---|
| Dataset | `opendatalab/OmniDocBench` @ `aa1ee96d` (v1.6 full: 1651 págs, `OmniDocBench.json`; el README del repo ya habla de v1.7 pero el dataset publicado y el código `main` son v1.6) | `allenai/olmOCR-bench` @ `54a96a6f` (1403 PDF de 1 página, 7010 pruebas, 357 MB) |
| Licencia | Código Apache-2.0. Datos: "solo investigación, no comercial" (copyright statement del README). **No se redistribuyen**: quedan en `datos/` gitignorada | **ODC-BY-1.0** (etiqueta del dataset en HF); uso de investigación/educación según las guías de AI2 |
| Evaluador | `opendatalab/OmniDocBench` @ `f133a71e` (`omnidocbench-eval` 1.6.0), Python 3.10 | `allenai/olmocr` @ `f7cfe4c2`, `olmocr.bench.benchmark`, Python 3.12 + playwright/chromium (pruebas de matemáticas con KaTeX) |
| Entorno | `<venv-omnidoc>` | `<venv-olmocr>` |

Ambos evaluadores corren nativos en Windows. Excepción: **CDM** (fórmulas de OmniDocBench) exige TeX Live +
ImageMagick 7 + Ghostscript en Linux: se corre en el contenedor Docker dentro de una distro de WSL con la imagen propia `legere-cdm:v1`
(`benchmark/externos/cdm/`: Dockerfile, `correr_cdm.py`, compuertas y trampas; construida desde `python:3.10-slim-trixie`).
`correr.py` sin `--cdm` da `overall_con_CDM_0` (cota con CDM=0); el Overall oficial sale de `cdm/correr_cdm.py`.

## Método

- Perfil `maximo`, `LEGERE_ARENA=0`, una página a la vez, `tablas=True` (nivel 3: layout + SLANet + consenso).
- **OmniDocBench:** una imagen PNG/JPG por página -> `<imagen>.md`; tablas como HTML (`Tabla.html()`, conserva spans) en
  lugar de pipes. Métricas oficiales: texto (Edit_dist, `ALL_page_avg`), orden de lectura (Edit_dist), tablas (TEDS y
  TEDS-estructura), fórmulas (Edit_dist). `match_method: quick_match`, igual que el leaderboard.
- **olmOCR-bench:** un `.md` por PDF (`<pdf>_pg1_repeat1.md`), tablas en pipes. Puntuación = promedio de los puntajes por
  jsonl, con IC 95 % bootstrap. Dos variantes: `base` (PDF tal cual: los PDF con capa de texto, p. ej. arXiv, usan el texto
  nativo) y `--rasterizar` (200 dpi, OCR puro, lo comparable con los VLM, que solo ven la imagen).
- Ajustes del adaptador (no tocan la librería): se deshace el escape `&lt; &gt; \[` del Markdown seguro de Legere
  (un benchmark compara texto, no lo renderiza); `--sin-vallas` quita las vallas ``` de bloques monoespaciados.
- Validación del arnés de olmOCR: un candidato "oráculo" armado con los textos y fórmulas esperados dio 100 % en
  present/absent/math/baseline (comprueba que KaTeX/playwright y el arnés funcionan; order y table daban 0 % por construcción).

## Comandos (reproducir las corridas completas)

Todo bajo el tope duro de 8 GB. `--max-nuevas` permite reanudar por tandas sin perder las predicciones ya escritas;
`--rehacer` las descarta.

```powershell
.venv\Scripts\python.exe benchmark\externos\entornos.py                      # una vez (git + red)
$env:LEGERE_ARENA = "0"
.venv\Scripts\python.exe -I benchmark\con_tope.py --gb 8 -- .venv\Scripts\python.exe -I -X utf8 benchmark\externos\correr.py omnidocbench --completo --max-nuevas 100
.venv\Scripts\python.exe -I benchmark\con_tope.py --gb 8 -- .venv\Scripts\python.exe -I -X utf8 benchmark\externos\correr.py omnidocbench --completo --idioma english --max-nuevas 100
.venv\Scripts\python.exe -I benchmark\con_tope.py --gb 8 -- .venv\Scripts\python.exe -I -X utf8 benchmark\externos\correr.py olmocr --completo --rasterizar --variante raster --max-nuevas 100
.venv\Scripts\python.exe -I benchmark\con_tope.py --gb 8 -- .venv\Scripts\python.exe -I -X utf8 benchmark\externos\correr.py olmocr --completo --max-nuevas 100
```

Repetir el comando deseado con `--max-nuevas 0` (o sin la opción) hasta agotar el banco y ejecutar la evaluación final.
Muestras: `correr.py omnidocbench --muestra 30`, `correr.py olmocr --muestra 28`. Salidas:
`datos/omnidocbench/resultados/<etiqueta>/resumen.json` y `datos/olmocr_bench/resultados/`.

## Cifras COMPLETAS (29-oct-2026)

OmniDocBench v1.6, evaluador oficial 1.6.0, **1651 páginas**, todos los idiomas, variante `completo_base`:

| Text Edit ↓ | Orden Edit ↓ | Table TEDS ↑ | TEDS-estructura ↑ | Fórmula Edit ↓ | s/página |
|---:|---:|---:|---:|---:|---:|
| **0.10755655** | **0.19916532** | **73.70** | **85.41** | **0.77639173** | 3.4 |

Resultado: `datos/omnidocbench/resultados/completo_base/resumen.json`. Estas cifras son del evaluador nativo en Windows; el CDM y
el Overall oficial (31-oct) están en la sección siguiente. `overall_con_CDM_0=54.32` era solo una cota auxiliar.

### CDM y Overall oficial (31-oct-2026, contenedor `legere-cdm:v1`)

OmniDocBench v1.6, 1651 páginas, perfil `maximo`, evaluador 1.6.0 en Linux. Overall = ((1 - Text Edit)·100 + TEDS + CDM) / 3.
Compuertas del entorno: CDM con la verdad = 1.0000 (64 fórmulas), con predicción vacía = 0.0000, con basura = 0.042. Text Edit/TEDS
sin CDM en el contenedor = 0.10709 / 73.72 contra 0.10756 / 73.70 en Windows: 30 páginas difieren porque en Windows
`safe_latex_to_text` del evaluador falla en silencio (multiprocessing `spawn`) y deja `$\square$` sin convertir; no son versiones
de dependencias (idénticas). **Las cifras del contenedor son las del evaluador correcto.**

| Variante | Text Edit ↓ | TEDS ↑ | CDM ↑ | Overall |
|---|---:|---:|---:|---:|
| `completo_base` (defecto, sin fórmulas) | 0.10709 | 73.72 | 32.53 | **65.18** |
| `completo_formulas` (`LEGERE_FORMULAS=1`, Pix2Text-MFR) | 0.10666 | 73.72 | 65.74 | **76.26** |
| Marker (leaderboard) | 0.157 | 65.77 | 85.24 | 78.44 |
| MinerU-Pipeline (leaderboard) | 0.055 | 81.88 | 83.07 | 86.47 |
| Mistral OCR / olmOCR / GPT-5.2 (leaderboard) | 0.097 / 0.139 / 0.114 | 76.78 / 83.00 / 82.95 | 89.91 / 88.10 / 88.21 | 85.66 / 85.74 / 86.59 |

Fórmula Edit: 0.7764 (base) y 0.3554 (con módulo); orden de lectura 0.1991 y 0.1772; el módulo cuesta 3.47 s/pág medio en
la corrida completa (2 h con carga). El CDM de la base no es bajo (0.325): el CDM compara glifos renderizados y el texto
plano de las fórmulas ya acierta en parte. Con el módulo el Overall sube 11.1 puntos, pero queda 2.2 por debajo de Marker (78.44) y
10.2 por debajo de MinerU-Pipeline (86.47): el hueco son TEDS (-8) y CDM (-17).

Variantes de 55 páginas (40 con fórmulas en bloque + 15 de control; el Overall no se calcula: no tienen tablas), CDM de fórmulas:

| Variante | Fórmula Edit ↓ | CDM ↑ | Text Edit ↓ |
|---|---:|---:|---:|
| f1 base | 0.9154 | 0.1469 | 0.2310 |
| f1 con fórmulas | 0.4472 | 0.5657 | 0.1952 |
| f1 con fórmulas, confianza >= 0.9 | 0.4545 | 0.5650 | 0.2003 |
| f2 base | 0.9189 | 0.1430 | 0.2285 |
| f2 con fórmulas | 0.3997 | 0.6119 | 0.1848 |
| f2 con fórmulas, confianza >= 0.9 | 0.4039 | 0.6077 | 0.1879 |

El umbral de confianza 0.9 no gana en CDM. Comando: `cdm/correr_cdm.py --pred <carpeta en pred/> [--gt gt_x.json] --etiqueta <nueva>`.

olmOCR-bench, **1403 PDF y 8413 pruebas por variante**:

| Variante | Overall | absent | baseline | math | order | present | table |
|---|---:|---:|---:|---:|---:|---:|---:|
| base (texto nativo cuando existe) | **45.0 % ± 1.0 %** | 32.0 | 99.9 | 0.1 | 57.8 | 53.8 | 64.2 |
| rasterizada (OCR puro) | **46.7 % ± 0.9 %** | 30.1 | 100.0 | 0.0 | 63.5 | 56.2 | 69.1 |

Resultados: `datos/olmocr_bench/resultados/completo_base.txt` y `completo_raster.txt`, con sus JSON. El rasterizado tiene
IC95 [45.8, 47.6]. Las pruebas de matemáticas siguen casi o totalmente en cero porque este camino no emite LaTeX.

**Precaución de auditoría:** `paginas_con_error` en los resúmenes externos solo representa la última invocación: el
contador no persistía entre tandas. No debe citarse como cero errores OCR globales de OmniDocBench u olmOCR-bench.

## Cifras de la MUESTRA histórica (no son el benchmark completo; pocas páginas, ruido alto)

OmniDocBench: 30 págs en inglés, estratificadas por tipo de documento (semilla fija), código de ago-oct 2026, sin CDM. 11-14 s/pág.

| Variante | Text Edit ↓ | Orden lectura Edit ↓ | Table TEDS ↑ | TEDS-estructura ↑ | Fórmulas Edit ↓ |
|---|---|---|---|---|---|
| base | 0.391 | 0.428 | 72.7 | 82.3 | 0.944 |
| `--sin-vallas` | 0.386 | 0.396 | 72.7 | 82.3 | 0.944 |

Text Edit por tipo (sin-vallas): PPT 0.18 · académico 0.28 · libro 0.25 · libro de texto a color 0.37 · examen 0.35 ·
revista 0.37 · **periódico 0.90**. Lecturas: (1) los periódicos multicolumna dominan el error (columnas mezcladas); (2) las
fórmulas no se leen (esperado: PP-OCR no hace LaTeX); (3) las vallas monoespaciadas casi no mueven el texto, algo el orden;
(4) **la muestra corrió con el rec latino: el 46 % de OmniDocBench (765 págs chino simplificado, 116 mixtas) no se leyó**.
Aunque desde el 20-oct existen rec `ch` e idioma automático, aquella muestra no los midió en este banco; la corrida completa
del 29-oct sí incluyó todos los idiomas. La limitación histórica era que el Overall completo no era comparable con el
leaderboard salvo en el subconjunto `--idioma english` (755 págs).

olmOCR-bench: 28 PDF (4 por split), 7 jsonl, 190 pruebas incl. 28 de baseline.

| Variante | Overall | arxiv_math | old_scans_math | table | old_scans | headers_footers | multi_column | long_tiny_text | baseline |
|---|---|---|---|---|---|---|---|---|---|
| base (texto nativo) | 35.9 ± 5.5 | 0.0 | 0.0 | 78.3 | 13.0 | 22.2 | 55.6 | 18.2 | 100 |
| `--rasterizar` (OCR puro) | 38.2 ± 5.4 | 0.0 | 0.0 | 91.3 | 13.0 | 33.3 | 22.2 | 45.5 | 100 |

(4 PDF por split no dan significancia por split; sirve para validar el flujo, no para clasificar.) Las dos pruebas de
matemáticas dan 0 % por construcción (Legere no emite LaTeX): son 2 de 7 jsonl, así que **el techo de Legere en el Overall
oficial es ~71-75 %** (5 de 7 jsonl, o 6 de 8 si el baseline cuenta como entrada, como en el arnés) salvo que se añada lectura de fórmulas.

## Cifras publicadas de referencia (fuente: READMEs oficiales, leídas el 17-oct-2026)

OmniDocBench v1.6_full, `opendatalab/OmniDocBench` (README, leaderboard end-to-end; Overall = ((1 - TextEdit)·100 + TEDS + CDM) / 3;
todos los idiomas):

| Modelo | Overall | Text Edit ↓ | CDM ↑ | TEDS ↑ | Orden lectura ↓ |
|---|---|---|---|---|---|
| PaddleOCR-VL-1.6 | 96.34 | 0.0326 | 97.53 | 94.76 | 0.128 |
| MinerU2.5-Pro | 95.75 | 0.036 | 97.45 | 93.42 | 0.120 |
| PaddleOCR-VL | 94.18 | 0.040 | 95.91 | 90.65 | 0.135 |
| MinerU-2.5 | 93.04 | 0.045 | 95.77 | 87.88 | 0.130 |
| Gemini 3 Pro | 92.91 | 0.064 | 95.99 | 89.15 | 0.165 |
| dots.ocr | 90.77 | 0.048 | 89.95 | 87.18 | 0.138 |
| GPT-5.2 | 86.59 | 0.114 | 88.21 | 82.95 | 0.193 |
| **MinerU-Pipeline** (pipeline clásico) | **86.47** | 0.055 | 83.07 | 81.88 | 0.153 |
| olmOCR | 85.74 | 0.139 | 88.10 | 83.00 | 0.216 |
| Mistral OCR | 85.66 | 0.097 | 89.91 | 76.78 | 0.171 |
| Marker | 78.44 | 0.157 | 85.24 | 65.77 | 0.243 |

PP-StructureV3 no figura en el leaderboard v1.6 del README (solo en la lista de modelos evaluados, sin cifras). Las cifras
se transcribieron del README con lectura automática: verificar contra la fuente antes de citarlas fuera del repo.

olmOCR-bench, `allenai/olmocr` README (nota del 21-oct-2025; columnas ArXiv · Old scans math · Tables · Old scans · Headers/footers ·
Multi column · Long tiny text · Base · **Overall**):

| Modelo | ArXiv | OSmath | Tables | OldScans | H&F | MultiCol | LongTiny | Base | Overall |
|---|---|---|---|---|---|---|---|---|---|
| Chandra OCR 0.1.0 | 82.2 | 80.3 | 88.0 | 50.4 | 90.8 | 81.2 | 92.3 | 99.9 | 83.1 |
| Infinity-Parser 7B | 84.4 | 83.8 | 85.0 | 47.9 | 88.7 | 84.2 | 86.4 | 99.8 | 82.5 |
| olmOCR v0.4.0 | 83.0 | 82.3 | 84.9 | 47.7 | 96.1 | 83.7 | 81.9 | 99.7 | 82.4 |
| PaddleOCR-VL | 85.7 | 71.0 | 84.1 | 37.8 | 97.0 | 79.9 | 85.7 | 98.5 | 80.0 |
| Marker 1.10.1 | 83.8 | 66.8 | 72.9 | 33.5 | 86.6 | 80.0 | 85.7 | 99.3 | 76.1 |
| DeepSeek-OCR | 77.2 | 73.6 | 80.2 | 33.3 | 96.1 | 66.4 | 79.4 | 99.8 | 75.7 |
| MinerU 2.5.4 | 76.6 | 54.6 | 84.9 | 33.7 | 96.6 | 78.2 | 83.5 | 93.7 | 75.2 |
| Mistral OCR API | 77.2 | 67.5 | 60.6 | 29.3 | 93.6 | 71.3 | 77.1 | 99.4 | 72.0 |
| Nanonets-OCR2-3B | 75.4 | 46.1 | 86.8 | 40.9 | 32.1 | 81.9 | 93.0 | 99.6 | 69.5 |

## Límites y notas

- **CDM de OmniDocBench:** requiere la pila Linux descrita arriba (medido en el contenedor `cdm/`, ver arriba). Sin CDM no hay Overall oficial.
- **Lectura de fórmulas:** las pruebas matemáticas de olmOCR-bench quedan casi o totalmente en cero y la fórmula Edit de
  OmniDocBench en 0.77639; es una mejora futura, no un resultado cerrado.
- **Reconocimiento chino:** la corrida completa ya incluyó todos los idiomas con el reconocedor e idioma automático
  vigentes. La advertencia sobre el rec latino pertenece únicamente a la muestra histórica.
- **Comparabilidad:** estas cifras completas no sustituyen las muestras históricas cara a cara con Paddle, porque el
  árbol, la variante y la configuración son distintos. Para una comparación directa hay que correr Paddle con el mismo
  banco y protocolo.
- **Diagnóstico por tipo:** el resultado completo de OmniDocBench conserva Text Edit por idioma y fuente en su JSON;
  úsese para nuevas mediciones en vez de generalizar la muestra de 30 páginas.
