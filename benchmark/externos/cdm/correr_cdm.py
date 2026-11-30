r"""CDM (y el resto de métricas) de OmniDocBench desde Windows, con el evaluador oficial dentro del contenedor
``legere-cdm:v1`` (Docker aislado de una distro de WSL). Ver ``LEEME.md`` de esta carpeta y de ``benchmark/externos``.

    .venv\Scripts\python.exe -I -X utf8 benchmark\externos\cdm\correr_cdm.py --pred completo_base --etiqueta completo_base_cdm

Las predicciones (``datos/omnidocbench/pred/<pred>``) y el ground truth (``gt_<pred>.json`` o ``--gt``) se montan de solo
lectura; las salidas van a ``datos/omnidocbench/resultados/<etiqueta>/`` (una etiqueta nueva: no se sobrescribe).
La imagen se construye con ``docker build -t legere-cdm:v1 benchmark/externos/cdm`` (dentro de WSL).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or AQUI.parents[2])
DATOS = RAIZ / "benchmark" / "externos" / "datos" / "omnidocbench"
IMAGEN = "legere-cdm:v1"


def wsl_exe() -> str:
    """El wsl.exe de la instalación de WSL; el de System32 falla con el error del componente de kernel."""
    return str(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "WSL" / "wsl.exe")


def a_wsl(p: Path) -> str:
    p = Path(p).resolve()
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


def comando(pred: str, gt: str, salida: Path, cdm: bool, workers: int, solo_formulas: bool, memoria: str,
            nombre: str) -> list[str]:
    cmd = [wsl_exe(), "-d", "Ubuntu", "--", "docker", "run", "--rm", "--name", nombre,
           "--memory", memoria, "--memory-swap", memoria,
           "-v", f"{a_wsl(DATOS)}:/datos:ro", "-v", f"{a_wsl(salida)}:/salida",
           "-v", f"{a_wsl(AQUI / 'entrada.py')}:/entrada.py:ro",
           IMAGEN, "python", "/entrada.py", "--pred", f"pred/{pred}", "--gt", gt, "--cdm-workers", str(workers)]
    if cdm:
        cmd.append("--cdm")
    if solo_formulas:
        cmd.append("--solo-formulas")
    return cmd


def resumir(salida: Path, pred: str, etiqueta: str, cdm: bool) -> dict:
    m = json.loads((salida / f"{pred}_quick_match_metric_result.json").read_text(encoding="utf8"))
    fx = m["display_formula"]["all"]
    r = {"benchmark": "OmniDocBench (dataset v1.6, evaluador 1.6.0, contenedor legere-cdm:v1)", "etiqueta": etiqueta,
         "formula_edit": fx["Edit_dist"]["ALL_page_avg"],
         "formula_CDM": (fx.get("CDM") or {}).get("all") if cdm else None}
    if "text_block" in m:
        r.update(texto_edit=m["text_block"]["all"]["Edit_dist"]["ALL_page_avg"],
                 tabla_TEDS=m["table"]["all"]["TEDS"]["all"],
                 tabla_TEDS_estructura=m["table"]["all"]["TEDS_structure_only"]["all"],
                 orden_lectura_edit=m["reading_order"]["all"]["Edit_dist"]["ALL_page_avg"])
        cd = r["formula_CDM"]
        if cdm and cd is not None:
            cd = cd * (100 if cd <= 1 else 1)
            teds = r["tabla_TEDS"] * (100 if r["tabla_TEDS"] <= 1 else 1)
            r["overall"] = round(((1 - r["texto_edit"]) * 100 + teds + cd) / 3, 2)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred", required=True, help="carpeta en datos/omnidocbench/pred/")
    ap.add_argument("--gt", help="ground truth en datos/omnidocbench/ (por defecto gt_<pred>.json)")
    ap.add_argument("--etiqueta", help="carpeta de salida en resultados/ (por defecto <pred>_cdm)")
    ap.add_argument("--sin-cdm", action="store_true", help="solo Edit/TEDS (compuerta del entorno)")
    ap.add_argument("--solo-formulas", action="store_true", help="solo display_formula (compuertas con la verdad)")
    ap.add_argument("--workers", type=int, default=8, help="procesos de CDM")
    ap.add_argument("--memoria", default="12g")
    a = ap.parse_args(argv)
    etiqueta = a.etiqueta or f"{a.pred}_cdm"
    salida = DATOS / "resultados" / etiqueta
    if salida.exists() and any(salida.iterdir()):
        sys.exit(f"{salida.name} ya existe: usa otra --etiqueta (no se sobrescribe)")
    salida.mkdir(parents=True, exist_ok=True)
    gt = a.gt or f"gt_{a.pred}.json"
    cmd = comando(a.pred, gt, salida, not a.sin_cdm, a.workers, a.solo_formulas, a.memoria, f"cdm_{etiqueta}")
    print(" ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    if rc:
        sys.exit(f"el contenedor terminó con código {rc}")
    r = resumir(salida, a.pred, etiqueta, not a.sin_cdm)
    (salida / "resumen.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(r, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
