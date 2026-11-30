"""Corre el evaluador OFICIAL de OmniDocBench sin compartir carpetas con otras corridas.

El evaluador escribe en ``<src>/result/``. Si dos corridas usan la misma ``src`` (o la misma carpeta de
predicciones), una borra o lee lo de la otra y las cifras salen mezcladas. Aquí cada corrida:
  - copia el evaluador (unos 25 MB) a una carpeta temporal propia, junto con su ground truth y su config;
  - lee SOLO el archivo de métricas que lleva el nombre de SU carpeta de predicciones;
  - borra la copia al terminar.
El TEDS tiene un tope de 120 s por par de tablas que, con la máquina cargada, puntúa 0 en silencio: las configs
deben llevar ``timeout_sec: 0`` en ``table`` y, si aun así hubo agotamientos, ``m["__teds_timeouts__"]`` los cuenta.
La carpeta de predicciones debe ser única por corrida: ``carpeta_pred_unica``.
"""
from __future__ import annotations

import sys
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

def _entornos() -> Path:
    """Carpeta con los venvs de los motores externos; se exige al usarla, no al importar (las pruebas importan este módulo)."""
    v = os.environ.get("LEGERE_EXT_ENTORNOS")
    if not v:
        sys.exit("Falta la variable de entorno LEGERE_EXT_ENTORNOS (carpeta con los venvs de los motores externos).")
    return Path(v)


def fuente_evaluador() -> Path:
    return Path(os.environ.get("LEGERE_OMNI_SRC") or _entornos() / "omnieval_src")


def python_evaluador() -> Path:
    return Path(os.environ.get("LEGERE_OMNIEVAL_PY") or _entornos() / "venv_omnidoc" / "Scripts" / "python.exe")


def carpeta_pred_unica(base: Path, etiqueta: str) -> Path:
    """``<base>/<etiqueta>_<pid>``: dos corridas simultáneas nunca comparten predicciones."""
    return Path(base) / f"{etiqueta}_{os.getpid()}"


def nombre_metricas(carpeta_pred: Path, metodo: str = "quick_match") -> str:
    return f"{Path(carpeta_pred).name}_{metodo}_metric_result.json"


def elegir_metricas(res_dir: Path, carpeta_pred: Path) -> Path:
    """El archivo de métricas EXACTO de esta corrida (nunca el primero que case con un comodín)."""
    p = Path(res_dir) / nombre_metricas(carpeta_pred)
    if not p.exists():
        raise FileNotFoundError(f"el evaluador no dejó {p.name} en {res_dir}")
    return p


def _activar_cache_paginas(src: Path, carpeta_pred: Path):
    """Añade reanudación al recolector oficial, sin cambiar el emparejamiento de ninguna página."""
    ruta = src / "src" / "dataset" / "end2end_dataset.py"
    if not ruta.exists():
        return
    marca = "    def _collect_page_matches(self, gt_samples, pred_folder):\n"
    cache = carpeta_pred.parent / f"_{carpeta_pred.name}_cache_paginas"
    metodo = f'''    def _collect_page_matches(self, gt_samples, pred_folder):
        # Reanudación externa: mismo _match_single_page oficial, resultados persistentes por contenido.
        import hashlib
        import pickle
        from pathlib import Path
        cache_dir = Path({str(cache)!r})
        cache_dir.mkdir(parents=True, exist_ok=True)
        page_results = [None] * len(gt_samples)
        pendientes = []
        for index, sample in enumerate(gt_samples):
            img_name = os.path.basename(sample["page_info"]["image_path"])
            pred_path = self._resolve_prediction_path(pred_folder, img_name)
            contenido = Path(pred_path).read_bytes() if pred_path else b""
            clave = hashlib.sha256(json.dumps(sample, sort_keys=True).encode("utf8") + b"\\0" + contenido).hexdigest()
            ficha = cache_dir / f"{{index:04d}}_{{clave}}.pkl"
            if ficha.exists():
                try:
                    page_results[index] = pickle.loads(ficha.read_bytes())
                    continue
                except Exception:
                    pass
            pendientes.append((index, sample, ficha))
        print(f"Reanudación Omni: {{len(gt_samples) - len(pendientes)}} en caché, {{len(pendientes)}} pendientes", flush=True)
        hechas = 0
        with ThreadPoolExecutor(max_workers=self.match_workers) as executor:
            futuros = {{executor.submit(self._match_single_page, index, sample, pred_folder): (index, ficha)
                       for index, sample, ficha in pendientes}}
            for future in as_completed(futuros):
                index, ficha = futuros[future]
                resultado = future.result()
                page_results[index] = resultado
                temporal = ficha.with_suffix(".tmp")
                temporal.write_bytes(pickle.dumps(resultado))
                temporal.replace(ficha)
                hechas += 1
                if hechas % 50 == 0 or hechas == len(pendientes):
                    print(f"Reanudación Omni: {{hechas}}/{{len(pendientes)}} nuevas", flush=True)
        return page_results

'''
    texto = ruta.read_text(encoding="utf8")
    if marca not in texto:
        raise RuntimeError("el evaluador oficial cambió _collect_page_matches; no se activa la reanudación")
    ruta.write_text(texto.replace(marca, metodo, 1), encoding="utf8")


def correr(config: str, carpeta_pred: Path, gt_paginas: list | None = None, *, destino: Path | None = None,
           mostrar_salida: bool = False, ejecutor=None, extras: tuple[str, ...] = (),
           fuente: Path | None = None, python: Path | None = None) -> dict:
    """Evalúa ``carpeta_pred`` en una copia propia del evaluador y devuelve el JSON de métricas.

    ``config`` es el YAML con los marcadores ``{GT}`` (ruta del ground truth recortado, si se da ``gt_paginas``)
    y ``{PRED}`` (la carpeta de predicciones). ``destino``: si se da, ahí se copia todo ``result/``.
    ``ejecutor(cmd, cwd, env)``: para pruebas; por defecto ``subprocess.run``.
    ``extras``: sufijos de otros archivos de ``result/`` (p. ej. ``table_per_table_TEDS.json``), leídos con el
    mismo prefijo exacto y devueltos en ``m["__extras__"][sufijo]``.
    """
    carpeta_pred = Path(carpeta_pred)
    tmp = Path(tempfile.mkdtemp(prefix="omnieval_"))
    try:
        src = tmp / "omnieval_src"
        shutil.copytree(fuente or fuente_evaluador(), src, ignore=shutil.ignore_patterns("result", "logs", "__pycache__"))
        _activar_cache_paginas(src, carpeta_pred)
        gt_f = tmp / "gt.json"
        if gt_paginas is not None:
            gt_f.write_text(json.dumps(gt_paginas, ensure_ascii=False), encoding="utf8")
        cfg_f = tmp / "config.yaml"
        cfg_f.write_text(config.replace("{GT}", gt_f.as_posix()).replace("{PRED}", carpeta_pred.as_posix()),
                         encoding="utf8")
        cmd = [str(python or python_evaluador()), "pdf_validation.py", "--config", str(cfg_f)]
        env = {**os.environ, "PYTHONUTF8": "1"}
        if ejecutor is not None:
            ejecutor(cmd, src, env)
        else:
            subprocess.run(cmd, cwd=src, env=env, check=True, stdout=None if mostrar_salida else subprocess.DEVNULL)
        res = src / "result"
        m = json.loads(elegir_metricas(res, carpeta_pred).read_text(encoding="utf8"))
        tiempos = src / "logs" / "timeout_inputs"
        m["__teds_timeouts__"] = len(list(tiempos.glob("teds_timeout*"))) if tiempos.exists() else 0
        if extras:
            m["__extras__"] = {s: json.loads((res / f"{carpeta_pred.name}_quick_match_{s}").read_text(encoding="utf8"))
                               for s in extras}
        if destino is not None:
            destino = Path(destino)
            if destino.exists():
                shutil.rmtree(destino)
            shutil.copytree(res, destino)
        return m
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
