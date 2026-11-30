"""Análisis ESTÁTICO (AST) de un paquete instalado: patrones de riesgo para entrada no confiable.

Cuenta y ubica, sin ejecutar nada del paquete:

- deserialización insegura: ``pickle.load(s)``, ``paddle.load``, ``torch.load``, ``joblib.load``,
  ``np.load(..., allow_pickle=True)``, ``marshal.loads``, ``dill``/``cloudpickle``;
- ``yaml.load`` sin ``SafeLoader``/``CSafeLoader`` (y ``yaml.unsafe_load``, ``Loader=yaml.Loader``);
- ``eval`` / ``exec`` / ``compile``;
- procesos: ``subprocess.*``, ``os.system``, ``os.popen``;
- red: ``requests.*``, ``urllib.request.*``, ``httpx.*``, ``aiohttp``, ``urlretrieve``,
  ``hf_hub_download``/``snapshot_download``; y uso de ``hashlib`` (¿hay verificación?);
- variables de entorno que el paquete lee (para buscar límites configurables).

Uso: ``python -I estatico.py RAIZ_PAQUETE [RAIZ_PAQUETE ...] --json salida.json``.
Las rutas del informe son relativas a cada raíz.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

DESERIALIZA = {"pickle.load", "pickle.loads", "paddle.load", "torch.load", "joblib.load",
               "marshal.loads", "dill.load", "dill.loads", "cloudpickle.load", "cloudpickle.loads",
               "_pickle.load", "pickle.Unpickler", "paddle.jit.load", "paddle.static.load"}
PROCESOS = {"os.system", "os.popen", "subprocess.run", "subprocess.Popen", "subprocess.call",
            "subprocess.check_call", "subprocess.check_output", "subprocess.getoutput"}
RED = re.compile(r"^(requests|httpx|aiohttp|urllib\.request|urllib3|http\.client)\.|"
                 r"(urlretrieve|urlopen|hf_hub_download|snapshot_download|model_file_download)$")


def _nombre(nodo: ast.AST) -> str:
    if isinstance(nodo, ast.Name):
        return nodo.id
    if isinstance(nodo, ast.Attribute):
        base = _nombre(nodo.value)
        return f"{base}.{nodo.attr}" if base else nodo.attr
    if isinstance(nodo, ast.Call):
        return _nombre(nodo.func)
    return ""


class Visitante(ast.NodeVisitor):
    def __init__(self, ruta: str, alias: dict[str, str]):
        self.ruta, self.alias, self.hallazgos = ruta, alias, []

    def _resolver(self, nombre: str) -> str:
        cabeza, _, cola = nombre.partition(".")
        cabeza = self.alias.get(cabeza, cabeza)
        return f"{cabeza}.{cola}" if cola else cabeza

    def _anotar(self, clase: str, nodo: ast.AST, detalle: str) -> None:
        self.hallazgos.append({"clase": clase, "lugar": f"{self.ruta}:{nodo.lineno}", "detalle": detalle})

    def visit_Call(self, nodo: ast.Call) -> None:
        nombre = self._resolver(_nombre(nodo.func))
        kws = {k.arg: k.value for k in nodo.keywords if k.arg}
        if nombre in DESERIALIZA:
            self._anotar("deserializacion", nodo, nombre)
        elif nombre.endswith("np.load") or nombre == "numpy.load":
            v = kws.get("allow_pickle")
            if isinstance(v, ast.Constant) and v.value is True:
                self._anotar("deserializacion", nodo, "numpy.load(allow_pickle=True)")
        elif nombre in ("yaml.load", "yaml.load_all", "yaml.unsafe_load", "yaml.full_load"):
            cargador = kws.get("Loader") or (nodo.args[1] if len(nodo.args) > 1 else None)
            texto = _nombre(cargador) if cargador is not None else ""
            if nombre == "yaml.unsafe_load" or "Safe" not in texto:
                self._anotar("yaml_inseguro", nodo, f"{nombre}(Loader={texto or 'ninguno'})")
        elif nombre in ("eval", "exec", "compile", "builtins.eval", "builtins.exec"):
            self._anotar("eval_exec", nodo, nombre)
        elif nombre in PROCESOS:
            shell = kws.get("shell")
            extra = " shell=True" if isinstance(shell, ast.Constant) and shell.value is True else ""
            self._anotar("procesos", nodo, nombre + extra)
        elif RED.search(nombre):
            self._anotar("red", nodo, nombre)
        elif nombre.startswith("hashlib."):
            self._anotar("hash", nodo, nombre)
        elif nombre in ("os.environ.get", "os.getenv"):
            if nodo.args and isinstance(nodo.args[0], ast.Constant):
                self._anotar("entorno", nodo, str(nodo.args[0].value))
        self.generic_visit(nodo)

    def visit_Subscript(self, nodo: ast.Subscript) -> None:
        if _nombre(nodo.value) == "os.environ" and isinstance(nodo.slice, ast.Constant):
            self._anotar("entorno", nodo, str(nodo.slice.value))
        self.generic_visit(nodo)


def _alias(arbol: ast.AST) -> dict[str, str]:
    salida = {}
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Import):
            for a in nodo.names:
                salida[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(nodo, ast.ImportFrom) and nodo.module:
            for a in nodo.names:
                salida[a.asname or a.name] = f"{nodo.module}.{a.name}"
    return salida


def analizar(raiz: Path) -> tuple[list[dict], int]:
    hallazgos, archivos = [], 0
    for ruta in sorted(raiz.rglob("*.py")):
        archivos += 1
        try:
            arbol = ast.parse(ruta.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        v = Visitante(f"{raiz.name}/{ruta.relative_to(raiz).as_posix()}", _alias(arbol))
        v.visit(arbol)
        hallazgos.extend(v.hallazgos)
    return hallazgos, archivos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raices", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    total = {}
    for raiz in a.raices:
        hallazgos, archivos = analizar(raiz)
        conteo = Counter(h["clase"] for h in hallazgos)
        detalle = defaultdict(Counter)
        for h in hallazgos:
            detalle[h["clase"]][h["detalle"]] += 1
        total[raiz.name] = {"archivos": archivos, "conteo": dict(conteo), "hallazgos": hallazgos}
        print(f"{raiz.name}: {archivos} archivos .py; " + ", ".join(f"{k}={v}" for k, v in sorted(conteo.items())))
        for clase in ("deserializacion", "yaml_inseguro", "eval_exec", "procesos", "red"):
            if detalle[clase]:
                print(f"  {clase}: " + "; ".join(f"{d}×{n}" for d, n in detalle[clase].most_common(8)))
    if a.json:
        a.json.write_text(json.dumps(total, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
