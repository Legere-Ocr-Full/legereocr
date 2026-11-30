# CDM de OmniDocBench en el Docker aislado de WSL

El CDM (fórmulas) del evaluador oficial exige TeX Live, ImageMagick 7 y Ghostscript en Linux. Esta carpeta lo corre en el
contenedor Docker dentro de una distro de WSL.

| Archivo | Para qué |
|---|---|
| `Dockerfile` | Imagen propia `legere-cdm:v1`: `python:3.10-slim-trixie` (oficial) + TeX Live 2025 de Debian (latex-base/recommended/extra, science, fonts-recommended, CJK con `c70gkai.fd`), ImageMagick 7.1.1, Ghostscript 10.05 y `omnidocbench-eval` 1.6.0 en el commit `f133a71e` (clonado de `opendatalab/OmniDocBench`) |
| `entrada.py` | Corre dentro del contenedor: copia el evaluador, escribe la configuración y ejecuta `pdf_validation.py` |
| `correr_cdm.py` | Lanzador desde Windows (monta datos de solo lectura y deja las salidas en `datos/omnidocbench/resultados/<etiqueta>/`) |

Trampas resueltas: la `policy.xml` de ImageMagick 7 de Debian bloquea PDF/PS (el Dockerfile añade la regla de lectura/escritura al
final); `c70gkai.fd` viene en `latex-cjk-chinese-arphic-gkai00mp` (no existe `...-gkai`); el binario `magick` solo existe en IM 7.

## Construir y correr

```powershell
# una vez (el wsl.exe de System32 falla: usar SIEMPRE el de Program Files\WSL)
& "$env:ProgramFiles\WSL\wsl.exe" -d Ubuntu -- bash -c "cd /mnt/c/<ruta del repo>/benchmark/externos/cdm && docker build -t legere-cdm:v1 ."

$env:LEGERE_REPO_PRINCIPAL = "<ruta del repo con datos/>"      # donde vive benchmark\externos\datos (gitignorada)
.venv\Scripts\python.exe -I -X utf8 benchmark\externos\cdm\correr_cdm.py --pred completo_base --etiqueta completo_base_cdm
# variantes con otro ground truth:  --pred f1_formulas --gt gt_f1.json
# sin CDM (solo Edit/TEDS):          --sin-cdm        solo fórmulas: --solo-formulas
```

El contenedor corre con `--memory 12g`. Una etiqueta existente no se sobrescribe. Las predicciones (`pred/<pred>`) salen de
`correr.py omnidocbench ...` (con `LEGERE_FORMULAS=1` para la variante con fórmulas).

## Compuertas del entorno (30-oct-2026)

| Compuerta | Resultado |
|---|---|
| CDM con la verdad como predicción (64 fórmulas, 10 páginas) | **1.0000** |
| CDM con predicción vacía | **0.0000** |
| CDM con basura (misma fórmula inventada) | 0.0418 |
| Text Edit / TEDS de `completo_base` sin CDM, contenedor vs Windows | 0.10709 / 73.718 contra 0.10756 / 73.701: **no coinciden a 4 decimales** (ver abajo) |

Causa de la diferencia: 30 páginas de texto puntúan distinto. En Windows `safe_latex_to_text` del evaluador falla en silencio
(`can only join a started process`, multiprocessing con `spawn`) y devuelve el texto sin convertir (`$\square$`); en Linux convierte
(`□`). Las versiones de dependencias son las mismas. Las cifras del contenedor son las que corresponden al evaluador; las del
29-oct en Windows quedan 0.0005 pesimistas en Text Edit y 0.017 en TEDS.
