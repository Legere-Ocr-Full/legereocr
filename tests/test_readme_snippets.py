"""Smoke de los snippets de «Uso» (README.es.md) y «Quick start» (README.md): se ejecutan LITERALMENTE.

Si un snippet del README deja de funcionar, esta prueba falla (no se parcha aquí:
se arregla el código o el README). Los archivos de entrada que los snippets
nombran (``documento.pdf``, ``escaneo.pdf``, ``escaneo.jpg``, ``mi_modelo.bin`` y sus pares en inglés)
se crean sintéticos en un directorio temporal. Necesita modelos: marcada ``slow``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

RAIZ = Path(__file__).resolve().parent.parent
LECTURAS = {"es": (RAIZ / "README.es.md", "Uso"), "en": (RAIZ / "README.md", "Quick start")}


def _seccion_uso(idioma: str) -> str:
    ruta, titulo = LECTURAS[idioma]
    texto = ruta.read_text(encoding="utf-8")
    m = re.search(rf"^## {titulo}\s*$(.*?)^## ", texto, re.S | re.M)
    assert m, f"{ruta.name} ya no tiene la sección «## {titulo}»"
    return m.group(1)


def _bloques(lenguaje: str, idioma: str) -> list[str]:
    return re.findall(rf"```{lenguaje}\n(.*?)```", _seccion_uso(idioma), re.S)


def _comandos_cli(idioma: str) -> list[str]:
    """Líneas ``legere ...`` de los bloques powershell, sin comentarios."""
    comandos = []
    for bloque in _bloques("powershell", idioma):
        for linea in bloque.splitlines():
            if not linea.startswith("legere "):
                continue            # continuaciones (`#   ...`) y vacías
            comandos.append(re.split(r"\s+#(?:\s|$)", linea)[0].rstrip())
    return comandos


CASOS_CLI = [(i, c) for i in ("es", "en") if LECTURAS[i][0].exists() for c in _comandos_cli(i)]


@pytest.fixture(scope="module")
def entradas(tmp_path_factory) -> Path:
    from PIL import Image, ImageDraw

    d = tmp_path_factory.mktemp("readme")
    pdf = RAIZ / "ejemplos" / "registro_tabla_escaneado.pdf"
    for nombre in ("documento.pdf", "escaneo.pdf", "document.pdf", "scan.pdf"):
        shutil.copy(pdf, d / nombre)
    img = Image.new("RGB", (1240, 400), "white")
    ImageDraw.Draw(img).text((60, 60), "CONTRATO 202600000926", fill="black")
    for nombre in ("escaneo.jpg", "foto.jpg", "scan.jpg", "photo.jpg"):
        img.save(d / nombre)
    # el snippet de LM propio solo construye el motor: ``lm_ruta`` debe existir (A06), no cargarse
    for nombre in ("mi_modelo.bin", "my_model.bin"):
        (d / nombre).write_bytes(b"")
    # ``leer_grafico("barras.png")``: tres barras sobre un eje; ``legere reinsertar ... trad.json`` (y ``trans.json`` en el README en inglés): sin traducciones.
    graf = Image.new("RGB", (640, 400), "white")
    dib = ImageDraw.Draw(graf)
    dib.line([(60, 340), (600, 340)], fill="black", width=2)
    dib.line([(60, 40), (60, 340)], fill="black", width=2)
    for i, alto in enumerate((120, 220, 160)):
        dib.rectangle([110 + i * 160, 340 - alto, 190 + i * 160, 339], fill=(40, 90, 200))
    graf.save(d / "barras.png")
    graf.save(d / "bars.png")
    for nombre in ("trad.json", "trans.json"):
        (d / nombre).write_text("{}", encoding="utf-8")
    # Los snippets no pasan ``modelos_dir`` y el entorno de la suite no fija LEGERE_MODELOS:
    # una unión ``./modelos`` en el cwd les da los modelos sin copiarlos, como al usuario.
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(d / "modelos"),
                        str(RAIZ / "modelos")], check=True, capture_output=True)
    else:
        (d / "modelos").symlink_to(RAIZ / "modelos")
    return d


def _legere_exe() -> list[str]:
    exe = Path(sys.executable).parent / "legere.exe"
    return [str(exe)] if exe.exists() else [sys.executable, "-m", "legereocr.cli"]


@pytest.mark.parametrize("idioma", ["es", "en"])
def test_readme_tiene_snippets(idioma):
    assert len(_bloques("python", idioma)) == 3
    assert len(_comandos_cli(idioma)) >= 8


@pytest.mark.parametrize("idioma,indice", [(i, n) for i in ("es", "en") for n in range(3)])
def test_snippet_python_del_readme(entradas, idioma, indice):
    bloques = _bloques("python", idioma)
    assert indice < len(bloques), "el README tiene menos bloques python que los esperados"
    # Los bloques 2..n del README continúan al primero (ya importó ``Legere``).
    prelude = "" if indice == 0 else "from legereocr import Legere\n"
    r = subprocess.run([sys.executable, "-c", prelude + bloques[indice]], cwd=entradas,
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=600)
    assert r.returncode == 0, f"snippet python #{indice} ({idioma}) falla:\n{r.stderr[-1500:]}"


@pytest.mark.parametrize("idioma,comando", CASOS_CLI)
def test_comando_cli_del_readme(entradas, idioma, comando):
    import shlex
    partes = shlex.split(comando, posix=True)
    assert partes[0] == "legere"
    r = subprocess.run(_legere_exe() + partes[1:], cwd=entradas,
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=900)
    assert r.returncode == 0, f"`{comando}` falla:\n{r.stderr[-1500:]}"
