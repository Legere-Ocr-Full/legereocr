"""``import legereocr`` no debe cargar dependencias pesadas que solo algunos caminos usan."""

import subprocess
import sys


def _modulos_cargados(codigo: str) -> set[str]:
    salida = subprocess.run(
        [sys.executable, "-I", "-c",
         "import sys\n" + codigo + "\nprint(' '.join(sorted(sys.modules)))"],
        capture_output=True, text=True, check=True, timeout=120).stdout
    return set(salida.split())


def test_import_no_carga_pdfium_ni_pyctcdecode_ni_onnxruntime():
    cargados = _modulos_cargados("import legereocr")
    for pesado in ("pypdfium2", "pyctcdecode", "kenlm", "onnxruntime", "cpuinfo", "openvino"):
        assert pesado not in cargados, f"{pesado} se importa al cargar legereocr"


def test_pdfium_se_carga_al_abrir_un_pdf(tmp_path):
    import pypdfium2 as pdfium

    pdf = tmp_path / "vacio.pdf"
    doc = pdfium.PdfDocument.new()
    doc.new_page(200, 200)
    doc.save(str(pdf))
    cargados = _modulos_cargados(
        "from legereocr.ingesta import iterar_paginas\n"
        f"p = list(iterar_paginas(r'{pdf}'))\nassert len(p) == 1")
    assert "pypdfium2" in cargados


def test_pyctcdecode_disponible_lo_importa_bajo_demanda():
    cargados = _modulos_cargados(
        "from legereocr.motores.decodificacion import pyctcdecode_disponible\n"
        "assert 'pyctcdecode' not in sys.modules\npyctcdecode_disponible()")
    assert "legereocr.motores.decodificacion" in cargados
