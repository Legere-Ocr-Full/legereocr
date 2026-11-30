r"""Corre ``benchmark/validacion/casos13/probar.py`` del repo con el código de OTRA raíz (worktree), comprobando cuál se usa.
  python -I verif_casos13.py <raiz código> <perfil> [-- ids...]     (LEGERE_FOTOMETRIA_RESCATE en el entorno)
"""
import os
import runpy
import sys
from pathlib import Path

codigo = Path(sys.argv[1]).resolve()
perfil = sys.argv[2]
RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(codigo))
import legereocr  # noqa: E402

assert Path(legereocr.__file__).resolve().is_relative_to(codigo), legereocr.__file__
print("codigo:", "worktree" if codigo != RAIZ else "principal", "| rescate env:", os.environ.get("LEGERE_FOTOMETRIA_RESCATE", "(defecto)"), flush=True)
sys.argv = ["probar.py", "--perfil", perfil] + sys.argv[3:]
runpy.run_path(str(RAIZ / "benchmark" / "validacion" / "casos13" / "probar.py"), run_name="__main__")
