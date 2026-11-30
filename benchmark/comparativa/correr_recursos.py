"""Matriz de recursos Legere vs PaddleOCR 3.7 con la misma vara (Windows). Cada celda = UN proceso medido con
medir_proceso.py (afinidad fija, Job Object). Las celdas se INTERCALAN por ronda (A,B,C,..,A,B,C,..) para que la
carga ajena de la maquina reparta su efecto; el informe usa la mediana de las rondas.

  python benchmark/comparativa/correr_recursos.py --modo estable|frio|rendimiento --rondas 3 --salida X.json
         [--solo NOMBRE ...] [--hilos 8 --afinidad 0x5555] [--imgs 20]

Modos:
  estable      20 imagenes (muestra de velocidad), con calentamiento; s/pag (mediana de la corrida), CPU-s/pag,
               RAM pico del proceso (incluye carga de modelos).
  frio         UNA imagen, sin calentamiento: tiempo de pared desde el lanzamiento hasta la primera pagina lista
               (imports + carga de modelos + 1a inferencia en frio) y RAM pico.
  rendimiento  N procesos a la vez sobre un fondo comun de nucleos (--afinidad), hilos = nucleos/N cada uno;
               paginas por minuto = paginas / (ultimo fin - primer inicio) de las paginas medidas.

Las rutas de interpretes/venvs son las de la máquina de referencia (ver CELDAS); ajustarlas para reproducir en otra maquina.
"""
import tempfile
import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
AQUI = Path(__file__).resolve().parent


def _py_de(var, desc):
    """Intérprete de una celda; si falta la variable, solo falla la celda que lo use (no el import)."""
    v = os.environ.get(var)
    return Path(v) if v else Path(f"<falta {var}: {desc}>")


PY_LEGERE = Path(os.environ.get("LEGERE_PY") or RAIZ / ".venv" / "Scripts" / "python.exe")  # sin OpenVINO
PY_OV = _py_de("COMPARATIVA_PY_OV", "python del venv con el extra rapido (OpenVINO)")               # con extra rapido (OpenVINO)
PY_PADDLE = _py_de("COMPARATIVA_PY_PADDLE", "python del venv de Paddle con onnxruntime")  # paddlepaddle 3.3.1 + paddleocr 3.7.0 + onnxruntime
PY_PADDLE_STD = _py_de("COMPARATIVA_PY_PADDLE_STD", "python del venv de Paddle sin onnxruntime")  # idem sin onnxruntime (camino nativo de Paddle)
PY_RAPIDOCR = _py_de("COMPARATIVA_PY_RAPIDOCR", "python del venv de RapidOCR (con el mismo onnxruntime que Legere)")
PY_DOCLING = _py_de("COMPARATIVA_PY_DOCLING", "python del venv de Docling")
PY_SURYA = _py_de("COMPARATIVA_PY_SURYA", "python del venv de Surya")
PY_TESSERACT = _py_de("COMPARATIVA_PY_TESSERACT", "cualquier python (solo lanza el binario de Tesseract; TESSERACT_CMD)")
PAQUETE = Path(os.environ.get("LEGERE_PAQUETE", str(RAIZ)))   # copia congelada del repo
MODELOS = Path(os.environ.get("LEGERE_MODELOS_DIR") or RAIZ / "modelos")
LANZADOR = AQUI / "medir_proceso.py"
RUNNER_LEGERE = PAQUETE / "benchmark" / "publico" / "correr_legere_trabajo.py"
RUNNER_RIVAL = AQUI / "correr_rival.py"
RUNNER_PADDLE = RAIZ / "benchmark" / "fase0" / "correr_paddle.py"
TMP = Path(os.environ.get("COMPARATIVA_TMP", str(Path(tempfile.gettempdir()) / "comparativa")))
PADDLE_LADO = ""  # "1600:max" = Paddle con el lado del detector acotado (--paddle-lado)
TOPE_RAM_MB = 8192  # tope duro por celda (medir_proceso.py)

# nombre -> (motor, interprete, perfil/config, via)
CELDAS = {
    "legere-equilibrado-ort": ("legere", PY_LEGERE, "equilibrado", "ort"),
    "legere-maximo-ort": ("legere", PY_LEGERE, "maximo", "ort"),
    "legere-equilibrado-ov": ("legere", PY_OV, "equilibrado", "openvino"),
    "legere-maximo-ov": ("legere", PY_OV, "maximo", "openvino"),
    # mismo perfil con el detector fijado a det_v6_tiny (LEGERE_DET_MODELO, via --det-modelo del runner)
    "legere-equilibrado-tiny": ("legere", PY_LEGERE, "equilibrado", "ort", "det_v6_tiny"),
    "legere-maximo-tiny": ("legere", PY_LEGERE, "maximo", "ort", "det_v6_tiny"),
    "legere-equilibrado-tiny-ov": ("legere", PY_OV, "equilibrado", "openvino", "det_v6_tiny"),
    "legere-maximo-tiny-ov": ("legere", PY_OV, "maximo", "openvino", "det_v6_tiny"),
    "paddle-v5mobile-ort": ("paddle", PY_PADDLE, "mejor", "onnxruntime"),
    "paddle-v5server-ort": ("paddle", PY_PADDLE, "servidor", "onnxruntime"),
    "paddle-v6-ort": ("paddle", PY_PADDLE, "v6sinuv", "onnxruntime"),
    "paddle-v6-nativo": ("paddle", PY_PADDLE_STD, "v6sinuv", "nativo"),
    # Rivales (oct 22): correr_rival.py; 4o campo = via "rival". Variables: RIVALES_MODELOS, TESSERACT_CMD (WSL: un hilo
    # fijo con OMP_THREAD_LIMIT=1 dentro del comando; sus tiempos NO son comparables), DOCLING_ARTIFACTS_PATH.
    "rapidocr-defecto": ("rival", PY_RAPIDOCR, "rapidocr-defecto", "rival"),
    "rapidocr-v6-medium-1600": ("rival", PY_RAPIDOCR, "rapidocr-v6-medium-1600", "rival"),
    "rapidocr-v5-mobile": ("rival", PY_RAPIDOCR, "rapidocr-v5-mobile", "rival"),
    "rapidocr-v6-medium": ("rival", PY_RAPIDOCR, "rapidocr-v6-medium", "rival"),
    "rapidocr-v5-server": ("rival", PY_RAPIDOCR, "rapidocr-v5-server", "rival"),
    "docling": ("rival", PY_DOCLING, "docling", "rival"),
    "docling-mejor": ("rival", PY_DOCLING, "docling-mejor", "rival"),
    "surya": ("rival", PY_SURYA, "surya", "rival"),
    "tesseract": ("rival", PY_TESSERACT, "tesseract", "rival"),
}


def comando(nombre: str, trabajo: Path, salida: Path, hilos: int, calentar: bool):
    motor, py, cfg, via, *extra = CELDAS[nombre]
    if not py.exists():
        sys.exit(f"No existe el intérprete de la celda {nombre}: {py}")
    det_modelo = extra[0] if extra else ""
    env = dict(os.environ)
    if motor == "legere":
        for k in [k for k in env if k.startswith("LEGERE_")]:
            del env[k]
        env["LEGERE_MODELOS_DIR"] = str(MODELOS)
        for par in filter(None, os.environ.get("COMPARATIVA_ENV", "").split(";")):  # interruptores: "K=V;K2=V2"
            k, _, v = par.partition("=")
            env[k.strip()] = v.strip()
        cmd = [str(py), "-I", "-X", "utf8", str(RUNNER_LEGERE), str(trabajo), str(salida), "--perfil", cfg,
               "--motor", via, "--hilos", str(hilos), "--paquete", str(PAQUETE)]
        if det_modelo:
            cmd += ["--det-modelo", det_modelo]
        if not calentar:
            cmd.append("--sin-calentar")
        if os.environ.get("COMPARATIVA_SPINNING"):   # fija LEGERE_SPINNING en la celda de Legere
            cmd += ["--spinning", os.environ["COMPARATIVA_SPINNING"]]
    elif motor == "rival":
        env["RIVALES_HILOS"] = str(hilos)
        env["PYTHONUTF8"] = "1"
        cmd = [str(py), "-I", str(RUNNER_RIVAL), cfg, str(trabajo), str(salida)]
        if not calentar:
            cmd.append("--sin-calentar")
    else:
        env.update({"PP_TRABAJO": str(trabajo), "PP_SALIDA_DIR": str(salida.parent),
                    "PP_SUFIJO": "_" + salida.stem, "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True"})
        for k in ("PP_ENGINE", "PP_MKLDNN", "PP_HILOS", "PP_ORT_HILOS", "PP_SIN_CALENTAR"):
            env.pop(k, None)
        if via == "onnxruntime":
            env["PP_ENGINE"] = "onnxruntime"
            env["PP_ORT_HILOS"] = str(hilos)
        else:
            env["PP_HILOS"] = str(hilos)
        if not calentar:
            env["PP_SIN_CALENTAR"] = "1"
        env.pop("PP_DET_LADO", None)
        if PADDLE_LADO:
            env["PP_DET_LADO"] = PADDLE_LADO
        cmd = [str(py), "-X", "utf8", str(RUNNER_PADDLE), "--config", cfg]
        # correr_paddle escribe resultados_paddle_<config><sufijo>.jsonl en PP_SALIDA_DIR
        salida = salida.parent / f"resultados_paddle_{cfg}_{salida.stem}.jsonl"
    return cmd, env, salida


def leer(jsonl: Path) -> list[dict]:
    regs = []
    if jsonl.exists():
        for ln in jsonl.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(ln)
                if "error" not in r and "inicio_ts" in r:
                    regs.append(r)
            except json.JSONDecodeError:
                pass
    return regs


def celda(nombre, trabajos: list[Path], etiqueta, mascara, hilos, calentar) -> dict:
    """Lanza len(trabajos) procesos simultaneos (uno por trabajo) y devuelve cifras agregadas."""
    procs, salidas, jsons = [], [], []
    (TMP / "raw").mkdir(parents=True, exist_ok=True)
    for i, tr in enumerate(trabajos):
        sal = TMP / "raw" / f"{etiqueta}_{i}.jsonl"
        for f in sal.parent.glob(f"*{etiqueta}_{i}*"):
            f.unlink()
        cmd, env, real = comando(nombre, tr, sal, hilos, calentar)
        meta = TMP / "raw" / f"{etiqueta}_{i}.meta.json"
        full = [str(PY_PADDLE), str(LANZADOR), "--afinidad", mascara, "--salida", str(meta),
                "--etiqueta", etiqueta, "--tope-ram-mb", str(TOPE_RAM_MB), "--", *cmd]
        procs.append(subprocess.Popen(full, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        salidas.append(real)
        jsons.append(meta)
    rcs = [p.wait() for p in procs]
    metas = [json.loads(m.read_text(encoding="utf-8")) for m in jsons if m.exists()]
    regs = [r for s in salidas for r in leer(s)]
    out = {"celda": nombre, "n_procesos": len(trabajos), "rcs": rcs, "n_paginas": len(regs),
           "pared_proceso_s": [m["pared_s"] for m in metas], "cpu_proceso_s": [m["cpu_s"] for m in metas],
           "ram_pico_ws_mb": [m["ram_pico_ws_mb"] for m in metas],
           "commit_pico_mb": [m["commit_pico_mb"] for m in metas],
           "abortado_por_tope_ram": any(m.get("abortado_por_tope_ram") for m in metas)}
    if regs:
        t = [r["tiempo_ms"] / 1000 for r in regs]
        out["s_pag_mediana"] = round(statistics.median(t), 3)
        out["s_pag_media"] = round(statistics.fmean(t), 3)
        out["cpu_s_pag_mediana"] = round(statistics.median([r["cpu_ms"] / 1000 for r in regs]), 3)
        ventana = max(r["fin_ts"] for r in regs) - min(r["inicio_ts"] for r in regs)
        out["paginas_por_min"] = round(60 * len(regs) / ventana, 2) if ventana > 0 else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["estable", "frio", "rendimiento"], required=True)
    ap.add_argument("--rondas", type=int, default=3)
    ap.add_argument("--solo", nargs="*", default=None)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--afinidad", default="0x5555",
                    help="mascara hex; 0x5555 = 8 nucleos fisicos (CPUs logicas pares)")
    ap.add_argument("--imgs", type=int, default=20)
    ap.add_argument("--procesos", type=int, nargs="*", default=[1, 3, 6], help="modo rendimiento")
    ap.add_argument("--imgs-lentas", type=int, default=0, help="si >0, celdas 'nativo' usan solo estas imagenes")
    ap.add_argument("--paddle-lado", default="", help="p. ej. 1600:max (text_det_limit_side_len:type de Paddle)")
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    global PADDLE_LADO
    PADDLE_LADO = a.paddle_lado
    nombres = a.solo or list(CELDAS)
    prep = AQUI / "preparar_muestra.py"
    resultados = []

    def trabajo(n_imgs: int, reparto=0, de=1, nombre="m", paso=9) -> Path:
        p = TMP / f"trab_{nombre}_{n_imgs}_{reparto}de{de}.json"
        if p.exists() and os.environ.get("COMPARATIVA_REUSAR"):
            return p
        subprocess.run([sys.executable, "-I", str(prep), str(p), "--paso", str(paso), "--max", str(n_imgs),
                        "--reparto", str(reparto), "--de", str(de)], check=True, stdout=subprocess.DEVNULL)
        return p

    claves = ("celda", "ronda", "s_pag_mediana", "cpu_s_pag_mediana", "pared_proceso_s", "ram_pico_ws_mb",
              "paginas_por_min")
    for ronda in range(1, a.rondas + 1):
        for nombre in nombres:
            n = a.imgs_lentas if (a.imgs_lentas and CELDAS[nombre][3] == "nativo") else a.imgs
            if a.modo == "estable":
                r = celda(nombre, [trabajo(n)], f"{a.modo}_{nombre}_r{ronda}", a.afinidad, a.hilos, True)
                resultados.append({**r, "modo": a.modo, "ronda": ronda, "hilos": a.hilos, "afinidad": a.afinidad})
            elif a.modo == "frio":
                r = celda(nombre, [trabajo(1)], f"{a.modo}_{nombre}_r{ronda}", a.afinidad, a.hilos, False)
                resultados.append({**r, "modo": a.modo, "ronda": ronda, "hilos": a.hilos, "afinidad": a.afinidad})
            else:
                total_hilos = bin(int(a.afinidad, 16)).count("1")
                for np_ in a.procesos:
                    h = max(1, total_hilos // np_)
                    trs = [trabajo(6 * np_, k, np_, f"rend{np_}", paso=2) for k in range(np_)]  # 6 paginas por proceso
                    r = celda(nombre, trs, f"{a.modo}_{nombre}_n{np_}_r{ronda}", a.afinidad, h, True)
                    resultados.append({**r, "modo": a.modo, "ronda": ronda, "hilos_por_proceso": h,
                                       "afinidad": a.afinidad})
                    print(json.dumps({k: resultados[-1].get(k) for k in claves}), flush=True)
                a.salida.write_text(json.dumps(resultados, indent=1), encoding="utf-8")
                continue
            print(json.dumps({k: resultados[-1].get(k) for k in claves}), flush=True)
            a.salida.write_text(json.dumps(resultados, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
